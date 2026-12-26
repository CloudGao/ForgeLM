#pragma once

#include "duckdb/common/common.hpp"

namespace duckdb {
class DuckLakeTransaction;
class ExtensionLoader;
class FileSystem;

namespace ducklake_objects {
string ObjectPath(FileSystem &fs, DuckLakeTransaction &transaction, const string &version);
bool DiscardObject(FileSystem &fs, const string &path);
void RegisterGC(ExtensionLoader &loader);
} // namespace ducklake_objects
} // namespace duckdb
