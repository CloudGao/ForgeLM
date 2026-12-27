"""Two-connection isolation test with the same managed host as the API."""

import os
import sys
import tempfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "apps/api"))
    if os.name == "nt":
        from llm_platform.services.native_lake import WheelLake

        host = WheelLake()
    else:
        from llm_platform.services.linux_lake import NativeLake

        default = root / "vendor/ducklake/runtime/libduckdb.so"
        host = NativeLake(
            Path(os.environ.get("LLM_PLATFORM_DUCKLAKE_LIBRARY") or default).resolve(strict=True)
        )
    writer, reader = host.writer, host.readers[0]

    def query(sql, connection=writer):
        return host.query(connection, sql)

    print(query("PRAGMA version"), flush=True)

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
                "ATTACH 'ducklake:catalog.db' AS dl (DATA_PATH 'objects',DATA_INLINING_ROW_LIMIT 0)"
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
            host.close()
            os.chdir(previous)


if __name__ == "__main__":
    main()
