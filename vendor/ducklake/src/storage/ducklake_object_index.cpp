#include "storage/ducklake_object_manager.hpp"
#include "storage/ducklake_catalog.hpp"
#include "storage/ducklake_transaction.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/main/appender.hpp"

namespace duckdb {
void DuckLakeObjectManager::BindFile(const string &path, idx_t id) {
	auto found = outputs.find(path);
	if (found != outputs.end()) {
		found->second.id = id;
	}
}
void DuckLakeObjectManager::ResetBindings() {
	for (auto &file : outputs) {
		file.second.id = optional_idx();
	}
	retired.clear();
}

static bool ObjectTable(DuckLakeTransaction &tx, const string &name) {
	auto &catalog = tx.GetCatalog();
	if (catalog.MetadataCatalogType() != "duckdb" || tx.GetMetadataManager().IsRemote()) {
		return false;
	}
	return tx.GetConnection().TableInfo(catalog.MetadataDatabaseName(), catalog.MetadataSchemaName(),
	                                    Identifier(name)) != nullptr;
}
bool DuckLakeObjectManager::Indexed(DuckLakeTransaction &tx) {
	return ObjectTable(tx, "ducklake_object_live");
}
void DuckLakeObjectManager::WriteIndex(DuckLakeTransaction &tx, idx_t snapshot) {
	if (outputs.empty() && retired.empty() && !HasChanges()) {
		return;
	}
	auto run = [&](string sql) {
		auto result = tx.GetMetadataManager().Execute(sql);
		if (result->HasError()) {
			result->ThrowError();
		}
	};
	auto &catalog = tx.GetCatalog();
	if (!Indexed(tx)) {
		if (!HasChanges() && outputs.empty()) {
			return;
		}
		if (!HasChanges() || ObjectTable(tx, "ducklake_object_version")) {
			throw InvalidInputException("Missing write-time index or unknown managed FILE");
		}
		run(R"(
 INSERT INTO {METADATA_CATALOG}.ducklake_metadata(key,value) VALUES ('managed_file_layout','file_ref');
 CREATE TABLE {METADATA_CATALOG}.ducklake_object_version(object_id UUID NOT NULL,version UUID PRIMARY KEY, format VARCHAR,size_bytes BIGINT NOT NULL,sha256 VARCHAR NOT NULL,begin_snapshot BIGINT NOT NULL);
 CREATE TABLE {METADATA_CATALOG}.ducklake_object_live(version UUID PRIMARY KEY,n BIGINT CHECK(n>=0));
 CREATE TABLE {METADATA_CATALOG}.ducklake_object_refs(fid BIGINT,version UUID,n BIGINT,page_key HUGEINT NOT NULL,PRIMARY KEY(fid,version));
 CREATE INDEX ducklake_object_by_page ON {METADATA_CATALOG}.ducklake_object_refs(page_key);
 CREATE TABLE {METADATA_CATALOG}.ducklake_object_retired(fid BIGINT PRIMARY KEY,next_page BIGINT DEFAULT 0);
 CREATE TABLE {METADATA_CATALOG}.ducklake_object_ready(version UUID PRIMARY KEY);
 CREATE TABLE {METADATA_CATALOG}.ducklake_object_trash(version UUID PRIMARY KEY);
 )");
	}
	auto &con = tx.GetConnection();
	if (!retired.empty()) {
		run("CREATE TEMP TABLE mo_retire(fid BIGINT)");
		Appender app(con, "temp", "main", "mo_retire");
		for (auto id : retired) {
			app.AppendRow(NumericCast<int64_t>(id));
		}
		app.Close();
		run("INSERT OR IGNORE INTO {METADATA_CATALOG}.ducklake_object_retired(fid) SELECT * FROM mo_retire; DROP TABLE "
		    "mo_retire;");
	}
	if (outputs.empty() && !HasChanges()) {
		return;
	}
	if (catalog.MetadataCatalogType() != "duckdb" || catalog.OnBranch() || catalog.IsEncrypted()) {
		throw InvalidInputException("Unsupported managed object catalog");
	}
	if (HasChanges()) {
		run("CREATE TEMP TABLE mo_new AS SELECT * FROM {METADATA_CATALOG}.ducklake_object_version LIMIT 0");
		Appender app(con, "temp", "main", "mo_new");
		VisitObjects([&](const Object &o) {
			app.AppendRow(Value::UUID(o.id), Value::UUID(o.version), Value(o.format), NumericCast<int64_t>(o.size),
			              Value(o.checksum), NumericCast<int64_t>(snapshot));
		});
		app.Close();
		run(R"(INSERT INTO {METADATA_CATALOG}.ducklake_object_version SELECT * FROM mo_new;
 INSERT INTO {METADATA_CATALOG}.ducklake_object_live SELECT version,0 FROM mo_new;
 INSERT INTO {METADATA_CATALOG}.ducklake_object_ready SELECT version FROM mo_new;
 DROP TABLE mo_new;)");
	}
	if (outputs.empty()) {
		return;
	}
	run("CREATE TEMP TABLE mo_raw(fid BIGINT,version UUID,n BIGINT)");
	Appender app(con, "temp", "main", "mo_raw");
	for (auto &file : outputs) {
		if (!file.second.id.IsValid()) {
			continue;
		}
		for (auto &chunk : file.second.counts->Chunks()) {
			DataChunk input;
			input.InitializeEmpty({LogicalType::BIGINT, LogicalType::UUID, LogicalType::BIGINT});
			input.data[0].Reference(Value::BIGINT(NumericCast<int64_t>(file.second.id.GetIndex())),
			                        count_t(chunk.size()));
			for (idx_t col = 0; col < 2; col++) {
				input.data[col + 1].Reference(chunk.data[col]);
			}
			input.SetCardinality(chunk.size());
			app.AppendDataChunk(input);
		}
	}
	app.Close();
	run("CREATE TEMP TABLE mo_delta AS SELECT fid,version,sum(n)::BIGINT AS n FROM mo_raw GROUP BY ALL; DROP "
	    "TABLE mo_raw;");
	run(R"(SELECT CASE WHEN EXISTS(SELECT 1 FROM mo_delta d LEFT JOIN {METADATA_CATALOG}.ducklake_object_version v USING(version)
 LEFT JOIN {METADATA_CATALOG}.ducklake_object_live l USING(version) WHERE v.version IS NULL OR l.version IS NULL)
 THEN error('Unknown or retired managed FILE') ELSE true END;
 INSERT INTO {METADATA_CATALOG}.ducklake_object_refs
 SELECT fid,version,n,(fid::HUGEINT << 64) + ((row_number() OVER (PARTITION BY fid) - 1) // 128)
 FROM mo_delta;
 UPDATE {METADATA_CATALOG}.ducklake_object_live AS l SET n=l.n+d.n FROM (SELECT version,sum(n) n FROM mo_delta GROUP BY version) d WHERE l.version=d.version;
 DELETE FROM {METADATA_CATALOG}.ducklake_object_ready WHERE version IN (SELECT version FROM mo_delta);
 DROP TABLE mo_delta;)");
}

} // namespace duckdb
