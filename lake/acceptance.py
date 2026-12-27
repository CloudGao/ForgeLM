"""Native two-connection isolation test. Run with the shipped native libduckdb."""

import ctypes as c
import os
import tempfile
from pathlib import Path


def main():
    name = "windows-x64/libduckdb.dll" if os.name == "nt" else "libduckdb.so"
    default = Path(__file__).resolve().parents[1] / "vendor/ducklake/runtime" / name
    library = Path(os.environ.get("LLM_PLATFORM_DUCKLAKE_LIBRARY") or default).resolve(strict=True)
    lib = c.CDLL(str(library))
    db, writer, reader = c.c_void_p(), c.c_void_p(), c.c_void_p()
    lib.duckdb_result_error.restype = c.c_char_p
    lib.duckdb_library_version.restype = c.c_char_p
    print(lib.duckdb_library_version().decode(), flush=True)
    if lib.duckdb_open(None, c.byref(db)):
        raise RuntimeError("Cannot open DuckDB")
    for connection in (writer, reader):
        if lib.duckdb_connect(db, c.byref(connection)):
            raise RuntimeError("Cannot open connection")

    def query(sql, connection=writer):
        result = (c.c_uint64 * 6)()  # duckdb_result, six pointer-sized fields on x86_64
        try:
            if lib.duckdb_query(connection, sql.encode(), c.byref(result)):
                raise RuntimeError(lib.duckdb_result_error(c.byref(result)).decode())
        finally:
            lib.duckdb_destroy_result(c.byref(result))

    def check(expression, connection=writer):
        query(
            f"SELECT CASE WHEN ({expression}) THEN true ELSE error('assertion failed') END",
            connection,
        )

    with tempfile.TemporaryDirectory() as work:
        previous = Path.cwd()
        try:
            os.chdir(work)
            query(
                "LOAD ducklake; ATTACH 'ducklake:catalog.db' AS dl (DATA_PATH 'objects',DATA_INLINING_ROW_LIMIT 0)"
            )
            size = int(os.getenv("FORGE_TEST_SHARD_BYTES", 32 * 1024**2))
            with Path("shard.bin").open("wb") as stream:
                stream.seek(size)
                stream.write(b"tail")
            query("CREATE TABLE dl.files(id BIGINT, f FILE, parts CONTENT)")
            query("INSERT INTO dl.files VALUES (1,ducklake_file_import('dl','shard.bin'),NULL)")
            query(
                "INSERT INTO dl.files SELECT 2,f,[{'txt':'text','media':NULL},{'txt':NULL,'media':f}] FROM dl.files"
            )
            query("CALL ducklake_merge_adjacent_files('dl')")
            check("SELECT count(DISTINCT ducklake_file_version(f))=1 AND count(*)=2 FROM dl.files")
            query("DELETE FROM dl.files WHERE id=1")
            check(
                "SELECT parts[1].txt='text' AND ducklake_file_verify('dl',parts[2].media) FROM dl.files"
            )
            query("BEGIN", reader)
            query("SET VARIABLE pinned=(SELECT ducklake_file_path('dl',f) FROM dl.files)", reader)
            query("DELETE FROM dl.files")
            query(
                "CALL ducklake_expire_snapshots('dl',versions=>[1,2,3,4,5]); CALL ducklake_object_gc('dl')"
            )
            check(
                f"SELECT decode(ducklake_file_read_range('dl',f,{size},4))='tail' FROM dl.files",
                reader,
            )
            check("SELECT count(*)=1 FROM glob(getvariable('pinned'))", reader)
            query("ROLLBACK", reader)
            query("CALL ducklake_object_gc('dl')")
            check("SELECT count(*)=0 FROM glob(getvariable('pinned'))", reader)
            print(f"PASS: CONTENT, compaction, shared FILE, pinned reader, GC, range at {size}")
        finally:
            for connection in (reader, writer):
                lib.duckdb_disconnect(c.byref(connection))
            lib.duckdb_close(c.byref(db))
            os.chdir(previous)


if __name__ == "__main__":
    main()
