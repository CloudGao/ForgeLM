# Native managed files

DuckLake registers FILE as a named UUID type using 16 bytes per value. Load DuckLake before binding FILE or CONTENT. DuckLake registers CONTENT as a list of text and FILE fragments. Run native.sql with a newly built CLI from an empty directory. The SQL demo copies synthetic bytes, replaces the version, deletes the row and reads the old snapshot. It needs no Python package.

Use the unmodified DuckDB checkout at d54cbbe3df, the pinned extension-ci-tools submodule and a CMake-discoverable CRoaring. For a minimal local build on Linux with Ninja run from the DuckLake checkout.

```sh
git submodule update --init duckdb extension-ci-tools
export DISABLE_EXTENSIONS_FOR_TEST=1
cmake -S duckdb -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DDUCKDB_EXTENSION_CONFIGS="$PWD/extension_config.cmake" -DSKIP_EXTENSIONS="icu;jemalloc"
cmake --build build/native --target shell unittest ducklake_loadable_extension
build/native/test/unittest --test-dir "$PWD" 'test/sql/managed_objects/*'
```

For S3 also build with the httpfs revision pinned in duckdb/.github/config/extensions/httpfs.cmake. Use an S3 secret scoped to the test bucket and attach a fresh DuckLake catalog with an s3:// DATA_PATH. For rclone 1.76.1 apply rclone-httpfs.patch with patch -p1 in the pinned httpfs source tree before building. It accepts the alternate XML root for multipart initiation and still requires a valid upload ID. The local test uses default multipart settings, a 33 MiB random source and a loopback-only bucket. Run the test with python3 tools/managed_objects/test_rclone.py /path/to/duckdb /path/to/.store. It retains its isolated catalog and objects.

Use ducklake_file_import(lake, source_path) inside a write to that lake. ducklake_file_replace(lake, source_path, previous_file) preserves the object UUID. ducklake_file_read_range(lake, file, offset, length) returns up to 16 MiB as a BLOB with a zero-based offset. NULL arguments propagate. Keep the _ducklake_objects directory private and include it in backups.

Only unencrypted main-branch imports with local DuckDB metadata and client-side commits are supported. The extension records versions at commit and resolves references on read. Commit verifies each referenced version against the target registry and live counts. Use ducklake_file_version(f) for the version UUID and ducklake_file_object_id('dl', f) for the stable object ID. Prefer a constant catalog name for batched lookups. A standalone FILE value or exported Parquet UUID does not retain an object. FILE defaults, in-place type changes and external file registration for managed tables are unsupported. Use ducklake_file_verify(lake, file) for a full SHA-256 check. Use an isolated test lake.

## Scan managed files with native readers

Run `python3 examples/managed_objects/file_path.py /path/to/duckdb` from the extension checkout. The script uses the standard library and the native CLI. It deletes the original Parquet, CSV and JSONL sources before opening a fresh process for the scans. Append the dedicated rclone test store directory as a second argument to exercise S3, HTTP range requests and cleanup. Use only a disposable test bucket.

`ducklake_file_path(catalog_name VARCHAR, file_ref FILE) -> VARCHAR` propagates NULL. A plain UUID fails binding. An explicit cast still requires a registered version in the target lake or a pending import in this transaction. Use a constant catalog name when possible.

```sql
BEGIN;
SET VARIABLE source = (
    SELECT ducklake_file_path('dl', data) FROM dl.datasets WHERE id = 1
);
SELECT * FROM read_parquet(getvariable('source'));

SET VARIABLE sources = (
    SELECT list(ducklake_file_path('dl', data) ORDER BY id)
    FROM dl.datasets WHERE data IS NOT NULL
);
SELECT * FROM read_parquet(getvariable('sources'), union_by_name = true);
COMMIT;
```

Use the reader matching the original bytes. Managed keys have no extension. Specify format or compression options explicitly when needed. The function returns a local path or object URI without opening the object. Configure S3 credentials separately with a scoped DuckDB secret. Remote roots containing `@`, `?` or `#` are rejected. Missing bytes and storage permission errors surface during the scan.

Keep the reference as FILE. Resolve and finish scanning inside one explicit transaction on the same connection. Autocommit can leave a GC window between statements. A variable, string, or exported path does not pin bytes. Pending uploads can disappear on rollback. Replaced versions remain readable while retained by snapshots. After logical retirement new transactions cannot resolve the version. An older reader can finish before physical deletion in the supported single-process configuration. No cross-process lease exists. Anyone with a saved path and storage access may read the bytes until physical deletion. Protect the directory or bucket accordingly.

## Online collection for fresh catalogs

Tables with FILE fields bypass inlining. Batch preparation collects references from in-memory vectors and flush assigns them to the actual output file. Commit writes the version registry, file edges and counts in the snapshot transaction. No Parquet rescan is needed. Use a single process, a dedicated data path and this writer on every connection. Do not mix builds or share directories.

Run `CALL ducklake_object_gc('dl')` in autocommit. Each call checks up to 64 retired files, releases up to 8192 file/version edges and processes up to 1000 candidates and 1000 queued deletions. The result reports released_refs, claimed, deferred and deleted. A reader can defer unlinking until a later call. A partial delete can pin a version until rewrite and expiry. The collector divides 64 reference pages across retired files and records the next page in the retirement transaction. An exactly full batch can require another call to confirm exhaustion. The three queue heads still use LIMIT. Interrupted uploads are separate from the committed deletion queue.

Run `python3 tools/managed_objects/test_online.py /path/to/duckdb` to hide the output files before commit. Append `--gc` to the rclone test command to expire the fresh test snapshots and check that both objects are gone.

## Spill and page indexes

The writer buffers up to one vector of distinct UUIDs per active batch. Pending imports use a separate vector-sized cache. DuckDB manages the resulting column collections and may spill to temp_directory. Provide enough temporary disk space. memory_limit governs managed buffers, and additional memory is used for indexes, file descriptors, segment metadata and parallel work.

Each indexed page covers at most 128 file/version pairs. GC issues point filters for at most eight pages or 1024 UUIDs per statement. Run tools/managed_objects/test_pages.py with the CLI path to verify ART access on the pinned engine with default settings. Run test_spill.py the same way to exercise high cardinality and rollback.

Create a new isolated test lake for this development build. Earlier metadata layouts are unsupported. Use a single attachment of the metadata database for GC. A transaction on another lake does not defer removal.

## Legacy offline maintenance only

The following utility refuses write-indexed catalogs. Legacy tests require a matching legacy writer.

Build and exercise the separate C++ utility on Linux. Keep the matching libduckdb.so alongside object_gc.

```sh
cmake --build build/native --target duckdb
mkdir -p build/maintenance
sh tools/managed_objects/build_gc.sh build/native build/maintenance
python3 tools/managed_objects/test_gc.py /path/to/legacy/duckdb build/maintenance/object_gc
build/maintenance/object_gc /absolute/path/to/catalog.db
```

The last command previews a batch and rolls back its metadata changes. Stop all users first. Only use a trusted standalone DuckDB catalog with the dedicated default .files directory and no other catalog sharing the objects. The utility relies on DuckDB's local file lock. Saved UUIDs outside the lake, defaults, ad-hoc type conversions and external backups do not protect versions. Do not use this tool on such lakes. Branches, nested schemas, mapped external files and remote paths are unsupported.

Pass --index to persist progress without deleting objects. First use reads the retained physical sources once. Later runs use the next file ID and snapshot watermark, project columns that can contain FILE, and aggregate references by file or inline row version. The count is physical. A shared file contributes once across snapshots. A partially deleted row can pin its objects until rewrite and expiry. Compaction reads the new output. Retirement checks compare file IDs and inline keys with the catalog on expiry, flush or rewrite. They can still scale with metadata size. The index lives in internal tables in the metadata database. Do not edit them or mix this build with earlier collectors.

Pass --apply only to permanently remove candidates. Index updates and the deletion queue commit together before unlinking. Rerun after interruption. Each pass considers up to 1000 zero-count versions and separate batches of up to 1000 from the deletion queue and each marker source. A preview reports batch counts. Local _ducklake_objects/_pending records identify unfinished uploads. Legacy sibling markers are discovered during initial indexing. A committed version wins over a stale marker. Unknown unmarked files remain untouched. No online or S3 collection is supported.

Run the million-row delta test with python3 tools/managed_objects/test_incremental.py /path/to/legacy/duckdb build/maintenance/object_gc. It moves only its temporary fixture files. Reported parquet_rows counts input rows in new files containing reference columns. inline_rows counts rows returned by the snapshot filter. Neither metric measures metadata I/O or bytes from the storage device.
