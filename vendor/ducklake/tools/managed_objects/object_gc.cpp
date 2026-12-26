#include "duckdb.hpp"
#include "duckdb/common/types/uuid.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>

namespace fs = std::filesystem;
using namespace duckdb;

namespace {
struct Source {
	Appender &output;
	int64_t file_id = -1;
	string inline_table;
	int64_t row_id = -1;
	int64_t begin = -1;
};

void Require(bool condition, const string &message) {
	if (!condition) {
		throw std::runtime_error(message);
	}
}

unique_ptr<QueryResult> Run(Connection &con, const string &sql) {
	auto result = con.Query(sql);
	if (result->HasError()) {
		result->ThrowError();
	}
	return result;
}

string Scalar(Connection &con, const string &sql) {
	auto result = Run(con, sql);
	Require(result->RowCount() == 1, "Expected a single catalog value");
	return result->Fetch()->GetValue(0, 0).ToString();
}

bool IsFile(const LogicalType &type) {
	return type.id() == LogicalTypeId::STRUCT && StructType::GetChildCount(type) == 2 &&
	       StructType::GetChildName(type, 0) == Identifier("object_id") &&
	       StructType::GetChildName(type, 1) == Identifier("version") &&
	       StructType::GetChildType(type, 0) == LogicalType::UUID &&
	       StructType::GetChildType(type, 1) == LogicalType::UUID;
}

bool ContainsFile(const LogicalType &type) {
	switch (type.id()) {
	case LogicalTypeId::STRUCT: {
		bool found = IsFile(type);
		for (auto &entry : StructType::GetChildTypes(type)) {
			found |= ContainsFile(entry.second);
		}
		return found;
	}
	case LogicalTypeId::ARRAY:
		return ContainsFile(ArrayType::GetChildType(type));
	case LogicalTypeId::LIST:
		return ContainsFile(ListType::GetChildType(type));
	case LogicalTypeId::MAP: {
		auto key = ContainsFile(MapType::KeyType(type));
		return ContainsFile(MapType::ValueType(type)) || key;
	}
	case LogicalTypeId::UNION: {
		bool found = false;
		for (idx_t i = 0; i < UnionType::GetMemberCount(type); i++) {
			found |= ContainsFile(UnionType::GetMemberType(type, i));
		}
		return found;
	}
	default:
		Require(!type.IsNested() && type.id() != LogicalTypeId::VARIANT, "Unsupported nested type");
		return false;
	}
}

void Count(const Value &value, Source &source, int64_t occurrences = 1) {
	if (value.IsNull()) {
		return;
	}
	auto &type = value.type();
	switch (type.id()) {
	case LogicalTypeId::STRUCT: {
		auto &fields = StructValue::GetChildren(value);
		if (IsFile(type)) {
			Require(!fields[0].IsNull() && !fields[1].IsNull(), "Incomplete FILE reference");
			source.output.AppendRow(source.file_id, Value(source.inline_table), source.row_id, source.begin, fields[0],
			                        fields[1], occurrences);
			return;
		}
		for (auto &child : fields) {
			Count(child, source);
		}
		return;
	}
	case LogicalTypeId::LIST:
	case LogicalTypeId::MAP:
	case LogicalTypeId::ARRAY: {
		auto &children = type.id() == LogicalTypeId::LIST  ? ListValue::GetChildren(value)
		                 : type.id() == LogicalTypeId::MAP ? MapValue::GetChildren(value)
		                                                   : ArrayValue::GetChildren(value);
		for (auto &child : children) {
			Count(child, source);
		}
		return;
	}
	case LogicalTypeId::UNION:
		Count(UnionValue::GetValue(value), source);
		return;
	default:
		Require(!type.IsNested() && type.id() != LogicalTypeId::VARIANT, "Unsupported nested type");
	}
}

string Quote(const string &name) {
	return "\"" + StringUtil::Replace(name, "\"", "\"\"") + "\"";
}

idx_t Extract(Connection &reader, Source &source, const string &relation, const string &filter) {
	const bool inlined = source.file_id < 0;
	auto schema = Run(reader, "SELECT * FROM " + relation + " LIMIT 0");
	vector<string> columns;
	bool simple = false;
	for (idx_t i = 0; i < schema->ColumnCount(); i++) {
		auto &type = schema->GetTypes()[i];
		if (ContainsFile(type)) {
			simple = IsFile(type);
			columns.push_back(Quote(schema->GetNames()[i].GetIdentifierName()));
		}
	}
	if (columns.empty()) {
		return 0;
	}
	// Let DuckDB aggregate repeated top-level references before crossing the scalar Value boundary.
	if (!inlined && simple && columns.size() == 1) {
		QueryResultStream<> groups(
		    reader.Submit("SELECT " + columns[0] + ", count(*) FROM " + relation + " GROUP BY 1"));
		idx_t rows = 0;
		while (auto chunk = groups.Fetch()) {
			for (idx_t i = 0; i < chunk->size(); i++) {
				auto n = chunk->GetValue(1, i).GetValue<int64_t>();
				rows += NumericCast<idx_t>(n);
				Count(chunk->GetValue(0, i), source, n);
			}
		}
		if (groups.HasError()) {
			throw std::runtime_error(groups.GetError());
		}
		return rows;
	}
	string projection = inlined ? "_ducklake_row_id, _ducklake_begin_snapshot, " : "";
	QueryResultStream<> stream(
	    reader.Submit("SELECT " + projection + StringUtil::Join(columns, ",") + " FROM " + relation + filter));
	idx_t rows = 0;
	while (auto data = stream.Fetch()) {
		rows += data->size();
		for (idx_t i = 0; i < data->size(); i++) {
			if (inlined) {
				source.row_id = data->GetValue(0, i).GetValue<int64_t>();
				source.begin = data->GetValue(1, i).GetValue<int64_t>();
			}
			for (idx_t col = inlined ? 2 : 0; col < data->ColumnCount(); col++) {
				Count(data->GetValue(col, i), source);
			}
		}
	}
	if (stream.HasError()) {
		throw std::runtime_error(stream.GetError());
	}
	return rows;
}

void IndexDelta(Connection &con, Connection &reader, Connection &listing, const fs::path &data, const string &last,
                const string &next_file, const string &head, bool reconcile) {
	Run(con,
	    R"(CREATE TEMP TABLE incoming(fid BIGINT, src VARCHAR, rid BIGINT, birth BIGINT, oid UUID, ver UUID, occurrences BIGINT);
	    CREATE TEMP TABLE inline_keys(src VARCHAR, rid BIGINT, birth BIGINT);
	    CREATE TEMP TABLE removed AS SELECT * FROM meta.ducklake_object_edges WHERE false;)");
	Appender output(con, "temp", "main", "incoming");
	idx_t files = 0, parquet_rows = 0, inline_rows = 0;
	QueryResultStream<> paths(listing.Submit(R"(
SELECT DISTINCT f.data_file_id, s.path, t.path, f.path, s.path_is_relative AND t.path_is_relative AND f.path_is_relative
 AND f.file_format='parquet' AND f.mapping_id IS NULL AND f.encryption_key IS NULL
FROM meta.ducklake_data_file f
LEFT JOIN meta.ducklake_table t USING(table_id)
LEFT JOIN meta.ducklake_schema s USING(schema_id)
WHERE f.data_file_id >= )" + next_file + " ORDER BY 1"));
	int64_t previous = -1;
	while (auto chunk = paths.Fetch()) {
		for (idx_t i = 0; i < chunk->size(); i++) {
			auto id = chunk->GetValue(0, i).GetValue<int64_t>();
			Require(id > previous && !chunk->GetValue(4, i).IsNull() && chunk->GetValue(4, i).GetValue<bool>(),
			        "Unsupported or ambiguous physical file mapping");
			previous = id;
			auto path = data;
			for (idx_t col = 1; col <= 3; col++) {
				path /= chunk->GetValue(col, i).ToString();
			}
			auto relative = fs::canonical(path).lexically_relative(fs::canonical(data));
			Require(!relative.empty() && *relative.begin() != ".." &&
			            path.string().find_first_of("*?[") == string::npos,
			        "Unsafe physical file path");
			Source source {output, id, ""};
			parquet_rows += Extract(reader, source, "read_parquet(" + Value(path.string()).ToSQLString() + ")", "");
			files++;
		}
	}
	if (paths.HasError()) {
		throw std::runtime_error(paths.GetError());
	}
	auto tables = Run(con, "SELECT DISTINCT table_name FROM meta.ducklake_inlined_data_tables");
	while (auto chunk = tables->Fetch()) {
		for (idx_t i = 0; i < chunk->size(); i++) {
			auto name = chunk->GetValue(0, i).ToString();
			auto relation = "meta.main." + Quote(name);
			Source source {output, -1, name};
			inline_rows += Extract(reader, source, relation, " WHERE _ducklake_begin_snapshot > " + last);
			if (reconcile) {
				Run(con, "INSERT INTO inline_keys SELECT " + Value(name).ToSQLString() +
				             ", _ducklake_row_id, _ducklake_begin_snapshot FROM " + relation);
			}
		}
	}
	output.Close();
	if (reconcile) {
		Run(con, R"(CREATE TEMP TABLE retired AS
		    SELECT fid FROM meta.ducklake_object_files ANTI JOIN meta.ducklake_data_file ON fid=data_file_id;
		    INSERT INTO removed SELECT * FROM meta.ducklake_object_edges WHERE fid IN (SELECT fid FROM retired);
		    DELETE FROM meta.ducklake_object_edges WHERE fid IN (SELECT fid FROM retired);
		    DELETE FROM meta.ducklake_object_files WHERE fid IN (SELECT fid FROM retired);
		    INSERT INTO removed SELECT e.* FROM meta.ducklake_object_edges e
		    ANTI JOIN inline_keys USING(src,rid,birth) WHERE e.fid=-1;
		    DELETE FROM meta.ducklake_object_edges e WHERE e.fid=-1 AND (e.src,e.rid,e.birth) IN
		    (SELECT (src,rid,birth) FROM removed WHERE fid=-1);)");
	}
	Require(Scalar(con, R"(SELECT count(*) FROM incoming i ANTI JOIN meta.ducklake_object_version v
	         ON i.oid=v.object_id AND i.ver=v.version)") == "0",
	        "Dangling FILE reference");
	Run(con, R"(CREATE TEMP TABLE additions AS SELECT fid,src,rid,birth,ver AS version,sum(occurrences)::BIGINT AS n
	    FROM incoming GROUP BY ALL;
	    INSERT INTO meta.ducklake_object_edges SELECT * FROM additions ORDER BY fid;
	    INSERT INTO meta.ducklake_object_files SELECT DISTINCT fid FROM additions WHERE fid>=0;
	    CREATE TEMP TABLE delta AS SELECT version, sum(n)::BIGINT AS n FROM (
	        SELECT version,n FROM additions UNION ALL SELECT version,-n FROM removed UNION ALL
	        SELECT version,0 FROM meta.ducklake_object_version WHERE begin_snapshot > )" +
	             last + R"() GROUP BY version;
	    INSERT INTO meta.ducklake_object_counts SELECT * FROM delta
	    ON CONFLICT(version) DO UPDATE SET n=ducklake_object_counts.n+excluded.n;
	    DELETE FROM meta.ducklake_object_zero USING delta d WHERE ducklake_object_zero.version=d.version;
	    INSERT INTO meta.ducklake_object_zero SELECT c.version FROM meta.ducklake_object_counts c JOIN delta USING(version)
	    WHERE c.n=0;)");
	Require(Scalar(con, "SELECT count(*) FROM meta.ducklake_object_counts JOIN delta USING(version) WHERE "
	                    "ducklake_object_counts.n<0") == "0",
	        "Negative reference count");
	Run(con, "DELETE FROM meta.ducklake_object_progress; INSERT INTO meta.ducklake_object_progress SELECT snapshot_id, "
	         "next_file_id FROM meta.ducklake_snapshot WHERE snapshot_id=" +
	             head);
	std::cout << "files_read=" << files << " parquet_rows=" << parquet_rows << " inline_rows=" << inline_rows
	          << " reconcile=" << reconcile << std::endl;
}

void Maintain(const fs::path &catalog, const string &mode) {
	Require(fs::is_regular_file(catalog), "Expected an existing local catalog");
	DuckDB db(nullptr);
	Connection con(db);
	Run(con, "LOAD ducklake");
	Run(con, "ATTACH " + Value("ducklake:" + catalog.string()).ToSQLString() +
	             " AS lake (METADATA_CATALOG 'meta', CREATE_IF_NOT_EXISTS false)");
	auto data = fs::path(catalog.string() + ".files");
	auto root = data / "_ducklake_objects";
	auto actual = Scalar(con, "SELECT value FROM meta.ducklake_metadata WHERE key='data_path' AND scope IS NULL");
	Require(!fs::is_symlink(data) && !fs::is_symlink(root) && fs::is_directory(root) &&
	            fs::canonical(data) == fs::canonical(actual),
	        "Requires a dedicated default local data directory");
	Require(Scalar(con, "SELECT value FROM meta.ducklake_metadata WHERE key='version'") == "2.0-dev1",
	        "Unsupported metadata version");
	Require(Scalar(con, R"(SELECT (SELECT count(*) FROM meta.ducklake_branch WHERE branch_id<>0)
	    + (SELECT count(*) FROM meta.ducklake_schema WHERE parent_schema_id IS NOT NULL)
	    + (SELECT count(*) FROM meta.ducklake_snapshot WHERE branch_id<>0)
	    + (SELECT count(*) FROM meta.ducklake_snapshot_tag t ANTI JOIN meta.ducklake_snapshot s USING(snapshot_id)))") ==
	            "0",
	        "Branches, nested schemas or missing tagged snapshots");
	Require(Scalar(con, "SELECT count(*) FROM meta.ducklake_snapshot") != "0", "No retained snapshots");
	auto exists = [&](const string &name) {
		return Scalar(con, "SELECT count(*) FROM duckdb_tables() WHERE database_name='meta' AND schema_name='main' AND "
		                   "table_name='" +
		                       name + "'") == "1";
	};
	bool bootstrap = !exists("ducklake_object_progress");
	for (auto name : {"ducklake_object_edges", "ducklake_object_counts", "ducklake_object_zero",
	                  "ducklake_object_files", "ducklake_object_legacy"}) {
		Require(exists(name) != bootstrap, "Incomplete reference index");
	}
	Require(!exists("ducklake_object_live"), "Use CALL ducklake_object_gc for a write-indexed catalog");
	Require(bootstrap || exists("ducklake_object_version"), "Missing object registry");
	Connection reader(db);
	Connection listing(db);
	Run(con, "BEGIN");
	Run(con, R"(CREATE TABLE IF NOT EXISTS meta.ducklake_object_version (
	    object_id UUID NOT NULL, version UUID PRIMARY KEY, format VARCHAR, size_bytes BIGINT NOT NULL,
	    sha256 VARCHAR NOT NULL, begin_snapshot BIGINT NOT NULL);
	    CREATE TABLE IF NOT EXISTS meta.ducklake_object_progress(snapshot_id BIGINT, next_file_id BIGINT);
	    CREATE TABLE IF NOT EXISTS meta.ducklake_object_edges(fid BIGINT,src VARCHAR,rid BIGINT,birth BIGINT,version UUID,n BIGINT);
	    CREATE TABLE IF NOT EXISTS meta.ducklake_object_files(fid BIGINT PRIMARY KEY);
	    CREATE TABLE IF NOT EXISTS meta.ducklake_object_legacy(version UUID PRIMARY KEY);
	    CREATE TABLE IF NOT EXISTS meta.ducklake_object_counts(version UUID PRIMARY KEY,n BIGINT);
	    CREATE TABLE IF NOT EXISTS meta.ducklake_object_zero(version UUID PRIMARY KEY);
	    CREATE TABLE IF NOT EXISTS meta.ducklake_object_gc_queue(version UUID PRIMARY KEY);)");
	auto last = bootstrap ? "-1" : Scalar(con, "SELECT snapshot_id FROM meta.ducklake_object_progress");
	auto next = bootstrap ? "0" : Scalar(con, "SELECT next_file_id FROM meta.ducklake_object_progress");
	auto head = Scalar(con, "SELECT max(snapshot_id) FROM meta.ducklake_snapshot");
	Require(std::stoll(last) <= std::stoll(head), "Catalog moved behind reference index");
	if (head != last) {
		auto changes = Scalar(con, "SELECT count(*) FROM meta.ducklake_snapshot_changes WHERE snapshot_id>" + last +
		                               " AND "
		                               "regexp_matches(changes_made,'expired_snapshot|flushed_inlined|inline_flush|"
		                               "merge_adjacent|rewrite_delete|compacted_table|dropped_table|dropped_schema')");
		bool reconcile = !bootstrap && changes != "0";
		IndexDelta(con, reader, listing, data, last, next, head, reconcile);
	} else {
		std::cout << "files_read=0 parquet_rows=0 inline_rows=0 reconcile=0" << std::endl;
	}
	std::set<string> garbage;
	std::set<fs::path> markers;
	auto queued = Run(con, "SELECT q.version, v.version FROM (SELECT version FROM meta.ducklake_object_gc_queue LIMIT "
	                       "1000) q LEFT JOIN meta.ducklake_object_version v USING(version)");
	while (auto chunk = queued->Fetch()) {
		for (idx_t i = 0; i < chunk->size(); i++) {
			auto version = chunk->GetValue(0, i).ToString();
			Require(chunk->GetValue(1, i).IsNull(), "Queued version is registered");
			garbage.insert(version);
		}
	}
	auto pending = root / "_pending";
	// Migrate old journal names once, without traversing the object directory on subsequent runs.
	if (bootstrap) {
		Appender legacy(con, "meta", "main", "ducklake_object_legacy");
		for (auto &entry : fs::directory_iterator(root)) {
			if (entry.path().extension() == ".pending") {
				auto name = entry.path().stem().string();
				Require(Value::UUID(name).ToString() == name, "Invalid legacy marker");
				legacy.AppendRow(Value::UUID(name));
			}
		}
		legacy.Close();
	}
	Run(con, "CREATE TEMP TABLE journals(version UUID, legacy BOOLEAN)");
	Appender journals(con, "temp", "main", "journals");
	Require(!fs::is_symlink(pending), "Unsafe journal directory");
	if (fs::exists(pending)) {
		idx_t scanned = 0;
		for (auto &entry : fs::directory_iterator(pending)) {
			auto path = entry.path();
			auto name = path.stem().string();
			Require(path.extension() == ".pending" && Value::UUID(name).ToString() == name, "Invalid upload marker");
			journals.AppendRow(Value::UUID(name), false);
			if (++scanned == 1000) {
				break;
			}
		}
	}
	journals.Close();
	Run(con, "INSERT INTO journals SELECT version,true FROM meta.ducklake_object_legacy LIMIT 1000");
	auto checked = Run(
	    con,
	    "SELECT j.version,j.legacy,v.version FROM journals j LEFT JOIN meta.ducklake_object_version v USING(version)");
	while (auto chunk = checked->Fetch()) {
		for (idx_t i = 0; i < chunk->size(); i++) {
			auto version = chunk->GetValue(0, i).ToString();
			auto path = (chunk->GetValue(1, i).GetValue<bool>() ? root : pending) / (version + ".pending");
			Require(!fs::is_symlink(path) && fs::is_regular_file(path), "Invalid upload marker");
			string expected = "ducklake-upload-v1 " + version;
			std::ifstream input(path);
			string record;
			std::getline(input, record);
			Require(record == expected && fs::file_size(path) == expected.size(), "Invalid upload journal");
			if (chunk->GetValue(2, i).IsNull()) {
				garbage.insert(version);
			}
			markers.insert(path);
		}
	}
	auto candidates = Run(con, "SELECT z.version,v.size_bytes FROM meta.ducklake_object_zero z "
	                           "LEFT JOIN meta.ducklake_object_version v USING(version) LEFT JOIN "
	                           "meta.ducklake_object_counts c USING(version) "
	                           "WHERE c.n=0 LIMIT 1000");
	while (auto chunk = candidates->Fetch()) {
		for (idx_t i = 0; i < chunk->size(); i++) {
			auto version = chunk->GetValue(0, i).ToString();
			auto path = root / version;
			Require(!chunk->GetValue(1, i).IsNull() && !fs::is_symlink(path) && fs::is_regular_file(path) &&
			            fs::file_size(path) == chunk->GetValue(1, i).GetValue<idx_t>(),
			        "Missing or truncated version " + version);
			garbage.insert(version);
		}
	}
	std::cout << mode << " candidates=" << garbage.size() << " markers=" << markers.size() << std::endl;
	if (mode == "dry-run" || mode == "--index") {
		Run(con, mode == "--index" ? "COMMIT" : "ROLLBACK");
		return;
	}
	Run(con, "CREATE TEMP TABLE batch(version UUID PRIMARY KEY)");
	Appender batch(con, "temp", "main", "batch");
	for (auto &version : garbage) {
		Require(Value::UUID(version).ToString() == version && !fs::is_symlink(root / version), "Unsafe object key");
		batch.AppendRow(Value::UUID(version));
	}
	batch.Close();
	Run(con,
	    R"(DELETE FROM meta.ducklake_object_version USING batch WHERE ducklake_object_version.version=batch.version;
	    DELETE FROM meta.ducklake_object_zero USING batch WHERE ducklake_object_zero.version=batch.version;
	    DELETE FROM meta.ducklake_object_counts USING batch WHERE ducklake_object_counts.version=batch.version;
	    INSERT OR IGNORE INTO meta.ducklake_object_gc_queue SELECT version FROM batch;
	    DELETE FROM meta.ducklake_object_legacy USING journals WHERE legacy AND ducklake_object_legacy.version=journals.version;
	    COMMIT;)");
	for (auto &version : garbage) {
		auto path = root / version;
		if (fs::exists(path)) {
			Require(fs::is_regular_file(path), "Unexpected object type");
			fs::remove(path);
		}
	}
	for (auto &marker : markers) {
		fs::remove(marker);
	}
	Run(con,
	    "DELETE FROM meta.ducklake_object_gc_queue USING batch WHERE ducklake_object_gc_queue.version=batch.version");
}
} // namespace

int main(int argc, char **argv) {
	try {
		Require(argc == 2 || (argc == 3 && (string(argv[2]) == "--apply" || string(argv[2]) == "--index")),
		        "Usage: object_gc catalog.db [--index|--apply]");
		Maintain(fs::canonical(argv[1]), argc == 3 ? argv[2] : "dry-run");
		return 0;
	} catch (const std::exception &error) {
		std::cerr << error.what() << std::endl;
		return 1;
	}
}
