#include "common/ducklake_file_type.hpp"
#include "storage/ducklake_object_manager.hpp"
#include "storage/ducklake_catalog.hpp"
#include "storage/ducklake_transaction.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "storage/ducklake_object_storage.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/common/types/uuid.hpp"
#include "mbedtls_wrapper.hpp"

namespace duckdb {
DuckLakeObjectManager::DuckLakeObjectManager() = default;
DuckLakeObjectManager::~DuckLakeObjectManager() = default;

namespace ducklake_objects {
string ObjectPath(FileSystem &fs, DuckLakeTransaction &transaction, const string &version) {
	return fs.JoinPath(transaction.GetCatalog().DataPath(), "_ducklake_objects", version);
}

static string CopyAndHash(FileHandle &source, optional_ptr<FileHandle> target, idx_t size) {
	duckdb_mbedtls::MbedTlsWrapper::SHA256State hash;
	vector<data_t> buffer(1024 * 1024);
	idx_t offset = 0;
	while (offset < size) {
		auto count = MinValue<idx_t>(buffer.size(), size - offset);
		source.Read(buffer.data(), count, offset);
		hash.AddBytes(buffer.data(), count);
		if (target && target->Write(buffer.data(), count) != NumericCast<int64_t>(count)) {
			throw IOException("Short write to managed object");
		}
		offset += count;
	}
	char hex[64];
	hash.FinishHex(hex);
	return string(hex, sizeof(hex));
}

bool DiscardObject(FileSystem &fs, const string &path) {
	try {
		fs.RemoveFile(path);
		return true;
	} catch (const std::exception &) {
		// Leave the journal for offline recovery.
		return false;
	}
}

static string MarkerPath(FileSystem &fs, const string &path) {
	return fs.JoinPath(path.substr(0, path.size() - UUID::STRING_SIZE), "_pending",
	                   path.substr(path.size() - UUID::STRING_SIZE) + ".pending");
}

static void RemoveMarker(FileSystem &fs, const string &path) {
	if (!FileSystem::IsRemoteFile(path)) {
		DiscardObject(fs, MarkerPath(fs, path));
	}
}

} // namespace ducklake_objects

using namespace ducklake_objects;

void DuckLakeObjectManager::SpillObjects(ClientContext &ctx) {
	if (!pending) {
		pending = make_uniq<ColumnDataCollection>(
		    ctx, vector<LogicalType> {LogicalType::UUID, LogicalType::UUID, LogicalType::VARCHAR, LogicalType::VARCHAR,
		                              LogicalType::UBIGINT, LogicalType::VARCHAR});
	}
	DataChunk chunk;
	chunk.Initialize(ctx, pending->Types());
	idx_t row = 0;
	for (auto &item : objects) {
		auto &o = item.second;
		chunk.SetValue(0, row, Value::UUID(o.id));
		chunk.SetValue(1, row, Value::UUID(o.version));
		chunk.SetValue(2, row, Value(o.path));
		chunk.SetValue(3, row, Value(o.format));
		chunk.SetValue(4, row, Value::UBIGINT(o.size));
		chunk.SetValue(5, row, Value(o.checksum));
		row++;
	}
	chunk.SetCardinality(row);
	pending->Append(chunk);
	objects.clear();
}
void DuckLakeObjectManager::VisitObjects(const std::function<void(const Object &)> &visit) {
	for (auto &entry : objects) {
		visit(entry.second);
	}
	if (!pending) {
		return;
	}
	for (auto &chunk : pending->Chunks()) {
		for (idx_t row = 0; row < chunk.size(); row++) {
			Object o {chunk.GetValue(0, row).ToString(),        chunk.GetValue(1, row).ToString(),
			          chunk.GetValue(2, row).ToString(),        chunk.GetValue(3, row).ToString(),
			          chunk.GetValue(4, row).GetValue<idx_t>(), chunk.GetValue(5, row).ToString()};
			visit(o);
		}
	}
}
void DuckLakeObjectManager::Published(FileSystem &fs) {
	VisitObjects([&](const Object &object) { RemoveMarker(fs, object.path); });
}

void DuckLakeObjectManager::Rollback(FileSystem &fs) {
	VisitObjects([&](const Object &object) {
		if (DiscardObject(fs, object.path)) {
			RemoveMarker(fs, object.path);
		}
	});
	pending.reset();
	objects.clear();
}

DuckLakeObjectManager::VersionInfo DuckLakeObjectManager::Resolve(DuckLakeTransaction &transaction, const Value &ref) {
	lock_guard<mutex> guard(object_lock);
	auto key = ref.GetValueUnsafe<hugeint_t>();
	auto version = Value::UUID(key).ToString();
	auto entry = objects.find(version);
	if (entry != objects.end()) {
		auto &object = entry->second;
		return {Value::UUID(object.id), object.size, object.checksum};
	}
	if (pending) {
		for (auto &chunk : pending->Chunks()) {
			auto versions = FlatVector::GetData<hugeint_t>(chunk.data[1]);
			for (idx_t row = 0; row < chunk.size(); row++) {
				if (versions[row] == key) {
					return {chunk.GetValue(0, row), chunk.GetValue(4, row).GetValue<idx_t>(),
					        chunk.GetValue(5, row).GetValue<string>()};
				}
			}
		}
	}
	auto result = transaction.GetMetadataManager().Query(
	    StringUtil::Format("SELECT object_id, size_bytes, sha256 FROM {METADATA_CATALOG}.ducklake_object_version "
	                       "WHERE version = '%s'",
	                       version));
	if (result->HasError()) {
		result->ThrowError();
	}
	auto chunk = result->Fetch();
	if (!chunk || !chunk->size()) {
		throw InvalidInputException("Unknown managed FILE reference");
	}
	return {chunk->GetValue(0, 0), chunk->GetValue(1, 0).GetValue<idx_t>(), chunk->GetValue(2, 0).GetValue<string>()};
}

// At most one metadata query per input vector, including repeated versions.
void DuckLakeObjectManager::ResolveFiles(DuckLakeTransaction &transaction, const Vector &refs, idx_t count,
                                         Vector &result, optional_ptr<FileSystem> path_fs) {
	UnifiedVectorFormat input;
	refs.ToUnifiedFormat(input);
	auto versions = input.GetData<hugeint_t>();
	unordered_map<hugeint_t, Value> ids;
	for (idx_t row = 0; row < count; row++) {
		auto index = input.sel->get_index(row);
		if (input.validity.RowIsValid(index)) {
			ids.emplace(versions[index], Value(LogicalType::UUID));
		}
	}
	{
		lock_guard<mutex> guard(object_lock);
		if (pending) {
			for (auto &chunk : pending->Chunks()) {
				auto keys = FlatVector::GetData<hugeint_t>(chunk.data[1]);
				for (idx_t i = 0; i < chunk.size(); i++) {
					auto found = ids.find(keys[i]);
					if (found != ids.end()) {
						found->second = chunk.GetValue(0, i);
					}
				}
			}
		}
		vector<string> missing;
		for (auto &entry : ids) {
			if (!entry.second.IsNull()) {
				continue;
			}
			auto version = Value::UUID(entry.first);
			auto local = objects.find(version.ToString());
			if (local != objects.end()) {
				entry.second = Value::UUID(local->second.id);
			} else {
				missing.push_back(version.ToSQLString());
			}
		}
		if (!missing.empty()) {
			auto lookup = transaction.GetMetadataManager().Query(
			    "SELECT version, object_id FROM {METADATA_CATALOG}.ducklake_object_version WHERE version IN (" +
			    StringUtil::Join(missing, ",") + ")");
			if (lookup->HasError()) {
				lookup->ThrowError();
			}
			while (auto chunk = lookup->Fetch()) {
				for (idx_t i = 0; i < chunk->size(); i++) {
					ids.at(chunk->GetValue(0, i).GetValueUnsafe<hugeint_t>()) = chunk->GetValue(1, i);
				}
			}
		}
	}
	if (path_fs) {
		const auto &root = transaction.GetCatalog().DataPath();
		// Native readers must authenticate independently via secrets.
		if ((FileSystem::IsRemoteFile(root) || root.find("://") != string::npos) &&
		    root.find_first_of("@?#") != string::npos) {
			throw InvalidInputException("Managed paths require a credential-free URI without query or fragment");
		}
		for (auto &entry : ids) {
			if (!entry.second.IsNull()) {
				entry.second = Value(ObjectPath(*path_fs, transaction, Value::UUID(entry.first).ToString()));
			}
		}
	}
	for (idx_t row = 0; row < count; row++) {
		auto index = input.sel->get_index(row);
		if (!input.validity.RowIsValid(index)) {
			result.SetValue(row, Value(result.GetType()));
			continue;
		}
		auto &id = ids.at(versions[index]);
		if (id.IsNull()) {
			throw InvalidInputException("Unknown managed FILE reference");
		}
		result.SetValue(row, id);
	}
}

Value DuckLakeObjectManager::Import(ClientContext &context, DuckLakeTransaction &transaction, const string &source,
                                    const Value &previous) {
	auto &catalog = transaction.GetCatalog();
	if (transaction.IsReadOnly() || catalog.GetAttached().IsReadOnly()) {
		throw TransactionException("Import requires a write to the target DuckLake table");
	}
	if (catalog.OnBranch() || catalog.IsEncrypted() || transaction.GetMetadataManager().ExecuteRetrialsServerSide()) {
		throw NotImplementedException("Managed import requires an unencrypted main branch and client-side commit");
	}
	auto &fs = FileSystem::GetFileSystem(context);
	auto id = previous.IsNull() ? Value::UUID(UUID::GenerateRandomUUID()) : Resolve(transaction, previous).id;
	auto version = Value::UUID(UUID::GenerateRandomUUID());
	auto path = ObjectPath(fs, transaction, version.ToString());
	auto input = fs.OpenFile(source, FileFlags::FILE_FLAGS_READ);
	auto size = input->GetFileSize();
	if (!FileSystem::IsRemoteFile(path)) {
		fs.CreateDirectoriesRecursive(fs.JoinPath(catalog.DataPath(), "_ducklake_objects", "_pending"));
	}
	auto flags =
	    FileFlags::FILE_FLAGS_WRITE | FileFlags::FILE_FLAGS_FILE_CREATE | FileFlags::FILE_FLAGS_EXCLUSIVE_CREATE;
	if (!FileSystem::IsRemoteFile(path)) {
		auto marker = fs.OpenFile(MarkerPath(fs, path), flags);
		auto record = "ducklake-upload-v1 " + version.ToString();
		if (marker->Write(&record[0], record.size()) != NumericCast<int64_t>(record.size())) {
			throw IOException("Short write to upload journal");
		}
		marker->Sync();
		marker->Close();
	}
	auto output = fs.OpenFile(path, flags);
	try {
		auto checksum = CopyAndHash(*input, output.get(), size);
		if (input->GetFileSize() != size) {
			throw IOException("Managed source size changed during import");
		}
		if (!FileSystem::IsRemoteFile(path)) {
			output->Sync();
		}
		output->Close();
		auto stored = fs.OpenFile(path, FileFlags::FILE_FLAGS_READ);
		if (stored->GetFileSize() != size || CopyAndHash(*stored, nullptr, size) != checksum) {
			throw IOException("Managed object failed SHA-256 verification");
		}
		lock_guard<mutex> guard(object_lock);
		if (objects.size() >= STANDARD_VECTOR_SIZE) {
			SpillObjects(context);
		}
		objects.emplace(version.ToString(),
		                Object {id.ToString(), version.ToString(), path, fs.ExtractExtension(source), size, checksum});
	} catch (...) {
		output.reset();
		if (DiscardObject(fs, path)) {
			RemoveMarker(fs, path);
		}
		throw;
	}
	return version.WithType(DuckLakeFileType::Type());
}

Value DuckLakeObjectManager::Read(ClientContext &context, DuckLakeTransaction &transaction, const Value &ref,
                                  int64_t offset, int64_t length) {
	if (offset < 0 || length < 0 || length > 16 * 1024 * 1024) {
		throw InvalidInputException("Invalid managed byte range (maximum 16 MiB)");
	}
	auto size = Resolve(transaction, ref).size;
	auto start = NumericCast<idx_t>(offset);
	auto count = MinValue<idx_t>(NumericCast<idx_t>(length), size - MinValue(size, start));
	auto &fs = FileSystem::GetFileSystem(context);
	auto path = ObjectPath(fs, transaction, Value::UUID(ref.GetValueUnsafe<hugeint_t>()).ToString());
	auto input = fs.OpenFile(path, FileFlags::FILE_FLAGS_READ);
	if (input->GetFileSize() != size) {
		throw IOException("Managed object size mismatch");
	}
	vector<data_t> buffer(count);
	if (count) {
		input->Read(buffer.data(), count, start);
	}
	return count ? Value::BLOB(buffer.data(), count) : Value::BLOB_RAW(string());
}

Value DuckLakeObjectManager::Verify(ClientContext &context, DuckLakeTransaction &transaction, const Value &ref) {
	auto info = Resolve(transaction, ref);
	auto &fs = FileSystem::GetFileSystem(context);
	auto path = ObjectPath(fs, transaction, Value::UUID(ref.GetValueUnsafe<hugeint_t>()).ToString());
	auto input = fs.OpenFile(path, FileFlags::FILE_FLAGS_READ);
	return Value::BOOLEAN(input->GetFileSize() == info.size &&
	                      CopyAndHash(*input, nullptr, info.size) == info.checksum);
}

} // namespace duckdb
