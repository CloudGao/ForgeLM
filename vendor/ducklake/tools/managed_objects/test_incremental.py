"""Prove incremental reads using inaccessible old Parquet and a failed checkpoint."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def exercise(root, cli, collector):
    catalog = root / "index.db"
    attach = f"LOAD ducklake; ATTACH 'ducklake:{catalog}' AS dl (METADATA_CATALOG 'meta', DATA_INLINING_ROW_LIMIT 0);"

    def sql(statement):
        r = subprocess.run(
            [cli, "-batch", "-bail", "-csv", "-init", "/dev/null"],
            input=attach + statement,
            text=True,
            cwd=root,
            capture_output=True,
            timeout=180,
            check=False,
        )
        assert not r.returncode, r.stderr
        return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""

    def index(mode="--index", fail=False):
        result = subprocess.run(
            [collector, catalog, mode], cwd=root, capture_output=True, text=True, timeout=120, check=False
        )
        assert bool(result.returncode) == fail, (result.stderr, result.stdout)
        print(result.stdout.strip())
        return result.stdout

    (root / "src.bin").write_bytes(b"sample")
    sql("""
        SET threads=1;
        CREATE TABLE dl.seed (f FILE);
        INSERT INTO dl.seed VALUES (ducklake_file_import('dl','src.bin'));
        CREATE TABLE dl.samples (i INTEGER, f FILE);
        INSERT INTO dl.samples SELECT i, f FROM range(1000000) r(i), dl.seed;
    """)
    assert "parquet_rows=1000001 " in index()
    assert sql("SELECT sum(n) FROM meta.ducklake_object_counts;") == "1000001"
    assert "files_read=0 " in index()
    sample_dir = root / "index.db.files" / "main" / "samples"
    old = next(sample_dir.glob("*.parquet"))
    sql("INSERT INTO dl.samples SELECT 1000000,f FROM dl.seed;")
    new = next(path for path in sample_dir.glob("*.parquet") if path != old)
    old.rename(root / "hidden")
    new.rename(root / "new")
    index(fail=True)
    new_path = root / "new"
    new_path.rename(new)
    try:
        assert "files_read=1 parquet_rows=1 " in index()
    finally:
        (root / "hidden").rename(old)
    assert sql("SELECT sum(n) FROM meta.ducklake_object_counts;") == "1000002"
    assert "files_read=0 " in index()
    sql("CALL ducklake_merge_adjacent_files('dl','samples');")
    assert "candidates=0" in index()
    assert sql("SELECT sum(n) FROM meta.ducklake_object_counts;") == "1000002"
    sql("DELETE FROM dl.samples; DELETE FROM dl.seed;")
    assert "candidates=0" in index()
    sql("CALL ducklake_expire_snapshots('dl', versions => [1,2,3,4,5,6,7]);")
    assert "candidates=1" in index()
    # Reusing a registered version after it became a candidate must cancel its pending deletion.
    sql("""INSERT INTO dl.seed SELECT {'object_id':object_id, 'version':version}
           FROM meta.ducklake_object_version;""")
    assert "candidates=0" in index("--apply")
    assert sql("SELECT ducklake_file_verify('dl',f) FROM dl.seed;") == "true"
    sql("""SET VARIABLE protected_snapshot=(SELECT id FROM ducklake_current_snapshot('dl'));
           DELETE FROM dl.seed;
           CALL ducklake_expire_snapshots('dl', versions => [getvariable('protected_snapshot')]);""")
    assert "candidates=1" in index("--apply")
    assert "candidates=0" in index()
    print("OK incremental checkpoint, shared references, compaction and reclamation")

    sql("""
        SET threads=1;
        INSERT INTO dl.seed SELECT ducklake_file_import('dl','src.bin') FROM range(1025);
    """)
    assert "candidates=0" in index()
    assert sql("SELECT count(DISTINCT version) FROM meta.ducklake_object_counts WHERE n=1;") == "1025"
    sql("""SET VARIABLE start_version=(SELECT id FROM ducklake_current_snapshot('dl'));
           DELETE FROM dl.seed;
           CALL ducklake_expire_snapshots('dl', versions => [getvariable('start_version')]);""")
    assert "candidates=1000" in index("--apply")
    assert sql("SELECT count(*) FROM meta.ducklake_object_version;") == "25"
    assert "candidates=25" in index("--apply")
    assert "candidates=0" in index("--apply")
    assert not any(p.is_file() for p in (root / "index.db.files" / "_ducklake_objects").iterdir())
    print("OK 1025 independent versions reclaimed in two bounded batches")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        exercise(Path(directory), *[Path(s).resolve() for s in sys.argv[1:]])
