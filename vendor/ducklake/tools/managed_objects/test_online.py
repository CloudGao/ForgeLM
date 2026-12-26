"""Run native commit and GC with every newly written Parquet file unavailable."""
import pathlib
import subprocess
import sys
import tempfile

cli = pathlib.Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as work:
    root = pathlib.Path(work)
    (root / "sample").write_bytes(b"sample")
    # The CLI executes .shell synchronously between INSERT and COMMIT.
    (root / "hide.py").write_text("""
from pathlib import Path
files=list(Path('data').rglob('*.parquet'))
assert len(files)>=5, files
for path in files:
    path.rename(path.with_suffix('.hidden'))
Path('hidden').write_text(str(len(files)))
""")
    sql = """
LOAD ducklake;
ATTACH 'ducklake:lake.db' AS dl (METADATA_CATALOG 'meta', DATA_PATH 'data');
CREATE TABLE dl.files (p INTEGER, f FILE);
ALTER TABLE dl.files SET PARTITIONED BY (p);
BEGIN;
INSERT INTO dl.files VALUES (0,ducklake_file_import('dl','sample'));
INSERT INTO dl.files SELECT 1+i%4,f FROM dl.files,range(1000000) t(i);
.shell python3 hide.py
COMMIT;
SELECT 'indexed=' || sum(n) FROM meta.ducklake_object_refs JOIN meta.ducklake_data_file ON fid=data_file_id;
SELECT 'live=' || n FROM meta.ducklake_object_live;
CALL ducklake_object_gc('dl');
SELECT 'retained=' || count(*) FROM meta.ducklake_object_version;
DROP TABLE dl.files;
CALL ducklake_expire_snapshots('dl',versions=>[1,2,3]);
CALL ducklake_object_gc('dl');
SELECT 'edges=' || count(*) FROM meta.ducklake_object_refs;
SELECT 'remaining=' || count(*) FROM meta.ducklake_object_version;
"""
    result = subprocess.run([cli, "-batch", "-bail", "-csv", "-noheader"], cwd=root,
                            input=sql, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert (root / "hidden").exists(), result.stderr
    for expected in ("indexed=1000001", "live=1000001", "retained=1", "edges=0", "remaining=0"):
        assert expected in result.stdout.splitlines(), result.stdout
    print("hidden parquet files", (root / "hidden").read_text())
    print(result.stdout)

# Leave one committed trash entry after an unlink failure, then reopen in a fresh process.
with tempfile.TemporaryDirectory() as work:
    root = pathlib.Path(work)
    (root / "sample").write_bytes(b"sample")

    def execute(query):
        result = subprocess.run(
            [cli, "-batch", "-bail", "-csv", "-noheader"], cwd=root,
            input="LOAD ducklake; ATTACH 'ducklake:lake.db' AS dl (METADATA_CATALOG 'meta');\n" + query,
            text=True, capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.splitlines()

    # Simulate the durable state after a failed unlink by making the object path
    # a nonempty directory, then restore the file before reopening.
    (root / "block.py").write_text("""
from pathlib import Path
obj, = Path('lake.db.files/_ducklake_objects').glob('????????-????-????-????-????????????')
obj.rename('saved')
obj.mkdir()
(obj / 'hold').touch()
Path('blocked').write_text(str(obj))
""")
    first = execute("""
CREATE TABLE dl.files (f FILE);
INSERT INTO dl.files VALUES (ducklake_file_import('dl','sample'));
DELETE FROM dl.files;
CALL ducklake_expire_snapshots('dl',versions=>[1,2]);
.shell python3 block.py
CALL ducklake_object_gc('dl');
SELECT 'queued=' || count(*) FROM meta.ducklake_object_trash;
""")
    assert "queued=1" in first, first
    obj = root / (root / "blocked").read_text()
    (obj / "hold").unlink()
    obj.rmdir()
    (root / "saved").rename(obj)
    second = execute("CALL ducklake_object_gc('dl'); SELECT count(*) FROM meta.ducklake_object_trash;")
    assert second == ["0,0,0,1", "0"] and not obj.exists(), second
    print("OK replayed failed unlink after process restart")
