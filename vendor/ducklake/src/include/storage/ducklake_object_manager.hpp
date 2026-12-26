#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/common/mutex.hpp"
#include "duckdb/common/unordered_map.hpp"
#include "duckdb/common/types/value.hpp"

namespace duckdb {
class DuckLakeTransaction;
class ExtensionLoader;
class FileSystem;
class CopyFunction;
class DuckLakeCatalog;
class ColumnDataCollection;
class Vector;
class DuckLakeObjectManager {
public:
	DuckLakeObjectManager();
	~DuckLakeObjectManager();
	static bool ContainsFiles(const vector<LogicalType> &types);
	static void Wrap(CopyFunction &function, DuckLakeCatalog &catalog, const vector<LogicalType> &types);
	void BindFile(const string &path, idx_t id);
	void ResetBindings();
	void Retire(idx_t id) {
		retired.push_back(id);
	}
	void WriteIndex(DuckLakeTransaction &tx, idx_t snapshot);
	static bool Indexed(DuckLakeTransaction &tx);
	static void Register(ExtensionLoader &loader);
	Value Import(ClientContext &context, DuckLakeTransaction &transaction, const string &source, const Value &previous);
	Value Read(ClientContext &context, DuckLakeTransaction &transaction, const Value &ref, int64_t offset,
	           int64_t length);

	void Rollback(FileSystem &fs);
	void Published(FileSystem &fs);
	void ResolveFiles(DuckLakeTransaction &transaction, const Vector &refs, idx_t count, Vector &result,
	                  optional_ptr<FileSystem> path_fs);
	Value Verify(ClientContext &context, DuckLakeTransaction &transaction, const Value &ref);
	bool HasChanges() const {
		return !objects.empty() || pending != nullptr;
	}

private:
	struct Object {
		string id;
		string version;
		string path;
		string format;
		idx_t size;
		string checksum;
	};
	struct VersionInfo {
		Value id;
		idx_t size;
		string checksum;
	};
	VersionInfo Resolve(DuckLakeTransaction &transaction, const Value &ref);
	struct OutputFile {
		unique_ptr<ColumnDataCollection> counts;
		optional_idx id;
	};
	unordered_map<string, OutputFile> outputs;
	vector<idx_t> retired;
	mutex object_lock;
	unordered_map<string, Object> objects;
	unique_ptr<ColumnDataCollection> pending;
	void SpillObjects(ClientContext &context);
	void VisitObjects(const std::function<void(const Object &)> &visit);
};
} // namespace duckdb
