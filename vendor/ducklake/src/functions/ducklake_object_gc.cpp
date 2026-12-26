#include "storage/ducklake_object_manager.hpp"
#include "storage/ducklake_catalog.hpp"
#include "storage/ducklake_transaction.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "functions/ducklake_table_functions.hpp"
#include "storage/ducklake_object_storage.hpp"
#include "duckdb/common/file_system.hpp"
#include "storage/ducklake_transaction_manager.hpp"
#include "duckdb/common/sql_identifier.hpp"

namespace duckdb {
namespace ducklake_objects {
namespace {
// Only acknowledge a failed local unlink when absence is confirmed.
// FileExists also returns false for directories and some permission failures.
static bool ConfirmMissing(FileSystem &fs, const string &path) {
	if (FileSystem::IsRemoteFile(path)) {
		return false;
	}
	try {
		return !fs.OpenFile(path, FileFlags::FILE_FLAGS_READ | FileFlags::FILE_FLAGS_NULL_IF_NOT_EXISTS);
	} catch (const std::exception &) {
		return false;
	}
}

struct ObjectGCData : MetadataBindData {
	explicit ObjectGCData(DuckLakeCatalog &lake) : catalog(lake) {
	}
	DuckLakeCatalog &catalog;
};
unique_ptr<FunctionData> BindObjectGC(ClientContext &ctx, TableFunctionBindInput &input, vector<LogicalType> &types,
                                      vector<Identifier> &names) {
	auto &catalog = DuckLakeBaseMetadataFunction::GetCatalog(ctx, input);
	catalog.VerifyWritable();
	for (auto name : {"released_refs", "claimed", "deferred", "deleted"}) {
		names.emplace_back(name);
		types.push_back(LogicalType::BIGINT);
	}
	return make_uniq<ObjectGCData>(catalog);
}
// Separate attachments have independent transaction registries.
static void CheckSingleAttachment(DuckLakeCatalog &lake) {
	auto attached =
	    lake.GetDatabase().GetObjectCache().Get<DuckLakeAttachedCatalogs>(DuckLakeAttachedCatalogs::ObjectType());
	if (!attached) {
		throw InvalidInputException("Cannot verify managed lake attachment");
	}
	lock_guard<mutex> guard(attached->lock);
	for (auto &entry : attached->catalogs) {
		auto &other = entry.get();
		if (&other != &lake && other.MetadataDatabaseName() == lake.MetadataDatabaseName()) {
			throw InvalidInputException("Managed GC requires a single attachment of the metadata database");
		}
	}
}

void CollectObjects(ClientContext &ctx, TableFunctionInput &input, DataChunk &output) {
	auto &state = input.global_state->Cast<DuckLakeRunOnceState>();
	if (state.executed) {
		return;
	}
	state.executed = true;
	auto &lake = input.bind_data->Cast<ObjectGCData>().catalog;
	auto &tx = DuckLakeTransaction::Get(ctx, lake);
	if (!ctx.transaction.IsAutoCommit() || lake.OnBranch() || lake.IsEncrypted() ||
	    lake.MetadataCatalogType() != "duckdb" || tx.GetMetadataManager().IsRemote()) {
		throw InvalidInputException("Online GC requires autocommit and a local write-indexed main catalog");
	}
	CheckSingleAttachment(lake);
	auto &manager = tx.manager.Cast<DuckLakeTransactionManager>();
	std::unique_lock<mutex> collector(manager.object_gc_lock, std::try_to_lock);
	if (!collector.owns_lock()) {
		throw TransactionException("Managed object GC already running");
	}
	Connection con(*ctx.db);
	if (!con.TableInfo(lake.MetadataDatabaseName(), lake.MetadataSchemaName(), Identifier("ducklake_object_live"))) {
		throw InvalidInputException("Missing write-time index");
	}
	auto prefix = SQLQuotedIdentifier::ToString(lake.MetadataDatabaseName()) + "." +
	              SQLQuotedIdentifier::ToString(lake.MetadataSchemaName()) + ".";
	auto run = [&](const string &sql) {
		auto result = con.Query(StringUtil::Replace(sql, "@.", prefix));
		if (result->HasError()) {
			result->ThrowError();
		}
		return result;
	};
	con.BeginTransaction();
	// Literal key filters let the local DuckDB ART reader bound the scan before the join.
	// A page is 128 rows. Probe at most eight pages per statement.
	auto keys = [&](const string &query) {
		vector<string> values;
		auto result = run(query);
		while (auto chunk = result->Fetch()) {
			for (idx_t row = 0; row < chunk->size(); row++) {
				values.push_back(chunk->GetValue(0, row).ToSQLString());
			}
		}
		return values;
	};
	auto list = [](const vector<string> &values) {
		return "(" + StringUtil::Join(values, ",") + ")";
	};
	int64_t released = 0;
	int64_t claimed = 0;
	run("CREATE TEMP TABLE victims AS SELECT fid,next_page FROM @.ducklake_object_retired LIMIT 64");
	auto ids = keys("SELECT fid FROM victims");
	if (!ids.empty()) {
		ids.push_back("(-2)::BIGINT");
		run("DELETE FROM victims WHERE fid IN (SELECT data_file_id FROM @.ducklake_data_file WHERE data_file_id IN " +
		    list(ids) + ")");
		auto victims = run("SELECT fid,next_page FROM victims");
		if (victims->RowCount()) {
			auto pages = 64 / victims->RowCount();
			vector<string> probes;
			while (auto chunk = victims->Fetch()) {
				for (idx_t row = 0; row < chunk->size(); row++) {
					auto fid = chunk->GetValue(0, row).GetValue<int64_t>();
					auto start = chunk->GetValue(1, row).GetValue<idx_t>();
					for (idx_t i = 0; i < pages; i++) {
						probes.push_back(Value::HUGEINT(hugeint_t(fid, start + i)).ToString() + "::HUGEINT");
					}
				}
			}
			run("CREATE TEMP TABLE delta(fid BIGINT,version UUID,n BIGINT)");
			for (idx_t offset = 0; offset < probes.size(); offset += 8) {
				vector<string> part(probes.begin() + offset,
				                    probes.begin() + MinValue<idx_t>(offset + 8, probes.size()));
				// Keep contiguous values as point probes. DuckDB rewrites a dense IN
				// list to a range scan. Negative keys cannot encode a managed file.
				part.push_back("(-2)::HUGEINT");
				auto filter = " WHERE page_key IN " + list(part);
				run("INSERT INTO delta SELECT fid,version,n FROM @.ducklake_object_refs" + filter);
				run("DELETE FROM @.ducklake_object_refs" + filter);
			}
			released = run("SELECT count(*) FROM delta")->Fetch()->GetValue(0, 0).GetValue<int64_t>();
			if (released) {
				run("CREATE TEMP TABLE changes AS SELECT version,sum(n)::BIGINT AS n FROM delta GROUP BY version");
				auto versions = keys("SELECT version FROM changes");
				for (idx_t offset = 0; offset < versions.size(); offset += 1024) {
					vector<string> part(versions.begin() + offset,
					                    versions.begin() + MinValue<idx_t>(offset + 1024, versions.size()));
					auto filter = list(part);
					auto updated = run("UPDATE @.ducklake_object_live AS l SET n=l.n-d.n FROM changes d WHERE "
					                   "l.version=d.version AND l.version IN " +
					                   filter + " RETURNING version,n");
					if (updated->RowCount() != part.size()) {
						throw InvalidInputException("Managed reference count missing during GC");
					}
					vector<string> zero;
					while (auto chunk = updated->Fetch()) {
						for (idx_t row = 0; row < chunk->size(); row++) {
							if (chunk->GetValue(1, row).GetValue<int64_t>() == 0) {
								zero.push_back("(" + chunk->GetValue(0, row).ToSQLString() + ")");
							}
						}
					}
					if (!zero.empty()) {
						run("INSERT INTO @.ducklake_object_ready VALUES " + StringUtil::Join(zero, ","));
					}
				}
			}
			// A full last page needs one more probe. A short page proves exhaustion.
			auto full = keys("SELECT fid FROM delta GROUP BY fid HAVING count(*)=" + to_string(pages * 128));
			if (!full.empty()) {
				full.push_back("(-2)::BIGINT");
				run("UPDATE @.ducklake_object_retired SET next_page=next_page+" + to_string(pages) + " WHERE fid IN " +
				    list(full));
				run("DELETE FROM victims WHERE fid IN " + list(full));
			}
			auto done = keys("SELECT fid FROM victims");
			if (!done.empty()) {
				done.push_back("(-2)::BIGINT");
				run("DELETE FROM @.ducklake_object_retired WHERE fid IN " + list(done));
			}
		}
	}
	auto candidates = keys("SELECT version FROM @.ducklake_object_ready LIMIT 1000");
	if (!candidates.empty()) {
		auto filter = " WHERE version IN " + list(candidates);
		auto locked = run("UPDATE @.ducklake_object_live SET n=0" + filter + " AND n=0 RETURNING version");
		if (locked->RowCount() != candidates.size()) {
			throw InvalidInputException("Invalid GC candidate count");
		}
		claimed = NumericCast<int64_t>(candidates.size());
		run("INSERT INTO @.ducklake_object_trash SELECT version FROM @.ducklake_object_ready" + filter);
		for (auto table : {"live", "ready", "version"}) {
			run("DELETE FROM @.ducklake_object_" + string(table) + filter);
		}
	}
	con.Commit();
	CheckSingleAttachment(lake);
	auto pending = run("SELECT version FROM @.ducklake_object_trash LIMIT 1000");
	auto &fs = FileSystem::GetFileSystem(ctx);
	vector<string> removed;
	int64_t deferred = 0;
	auto readers = manager.ReaderEpochs(tx);
	auto &fences = manager.object_fences;
	while (auto chunk = pending->Fetch()) {
		for (idx_t row = 0; row < chunk->size(); row++) {
			auto version = chunk->GetValue(0, row).ToString();
			auto path = ObjectPath(fs, tx, version);
			auto fence = fences.emplace(version, readers.second).first->second;
			if (readers.first <= fence) {
				deferred++;
				continue;
			}
			if (DiscardObject(fs, path) || ConfirmMissing(fs, path)) {
				removed.push_back(chunk->GetValue(0, row).ToSQLString());
				fences.erase(version);
			} else
				deferred++;
		}
	}
	if (!removed.empty()) {
		run("DELETE FROM @.ducklake_object_trash WHERE version IN (" + StringUtil::Join(removed, ",") + ")");
	}
	output.SetCardinality(1);
	output.SetValue(0, 0, Value::BIGINT(released));
	output.SetValue(1, 0, Value::BIGINT(claimed));
	output.SetValue(2, 0, Value::BIGINT(deferred));
	output.SetValue(3, 0, Value::BIGINT(NumericCast<int64_t>(removed.size())));
}
} // namespace
void RegisterGC(ExtensionLoader &loader) {
	loader.RegisterFunction(TableFunction("ducklake_object_gc", {LogicalType::VARCHAR}, CollectObjects, BindObjectGC,
	                                      DuckLakeRunOnceState::Init));
}
} // namespace ducklake_objects

} // namespace duckdb
