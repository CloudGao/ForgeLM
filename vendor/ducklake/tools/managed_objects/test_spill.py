"""Force the reference buffer to spill before commit, then exercise rollback."""
from pathlib import Path
import subprocess
import sys
import tempfile

cli = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as work:
    # The fixture contains synthetic IDs only. Rollback avoids publishing any of them.
    sql = """
LOAD ducklake;
SET threads=1;
SET memory_limit='96MB';
SET temp_directory='spill';
ATTACH 'ducklake:lake.db' AS dl (METADATA_CATALOG 'meta', DATA_INLINING_ROW_LIMIT 0);
CREATE TABLE dl.files (f FILE);
BEGIN;
""" + 48 * "INSERT INTO dl.files SELECT uuid()::FILE FROM range(100000);\n" + """
SELECT 'spill='||coalesce(sum(size),0) FROM duckdb_temporary_files();
SELECT 'buffers='||sum(memory_usage_bytes) FROM duckdb_memory();
ROLLBACK;
SELECT 'remaining='||count(*) FROM dl.files;
"""
    result = subprocess.run([cli, "-batch", "-csv", "-bail", "-noheader"], cwd=work,
                            input=sql, text=True, capture_output=True, timeout=240)
    print(result.stdout)
    assert result.returncode == 0, result.stderr[:1000]
    assert int(result.stdout.split('spill=')[1].splitlines()[0]) > 0
    assert "remaining=0" in result.stdout
    # Reuse 100,000 registered versions in one output file across many prepared batches.
    Path(work, 'sample').write_bytes(b'test')
    sql = """
LOAD ducklake;
SET threads=1;
SET memory_limit='192MB';
SET temp_directory='spill';
ATTACH 'ducklake:lake.db' AS dl (METADATA_CATALOG 'meta', DATA_INLINING_ROW_LIMIT 0);
INSERT INTO dl.files VALUES (ducklake_file_import('dl','sample'));
INSERT INTO meta.ducklake_object_version
    SELECT uuid(),uuid(),'bin',0,'',2 FROM range(100000);
INSERT INTO meta.ducklake_object_live
    SELECT version,0 FROM meta.ducklake_object_version WHERE sha256='';
BEGIN;
INSERT INTO dl.files
    SELECT version::FILE
    FROM meta.ducklake_object_version, range(3) WHERE sha256='';
COMMIT;
SELECT 'counts='||count(*)||'/'||sum(n) FROM meta.ducklake_object_live;
SELECT 'edges='||sum(n) FROM meta.ducklake_object_refs;
"""
    result = subprocess.run([cli, "-batch", "-csv", "-bail", "-noheader"], cwd=work,
                            input=sql, text=True, capture_output=True, timeout=240)
    print(result.stdout)
    assert result.returncode == 0, result.stderr[:1000]
    assert 'counts=100001/300001' in result.stdout and 'edges=300001' in result.stdout

# Exceed the pending import cache with real objects. Check read-your-writes,
# rollback cleanup and publication from both the collection and the final tail.
with tempfile.TemporaryDirectory() as work:
    Path(work, 'sample').write_bytes(b'test')
    sql = """
LOAD ducklake;
SET threads=2;
ATTACH 'ducklake:lake.db' AS dl (METADATA_CATALOG 'meta', DATA_PATH 'data');
CREATE TABLE dl.files (f FILE);
BEGIN;
INSERT INTO dl.files SELECT ducklake_file_import('dl','sample') FROM range(2100);
SELECT 'first='||decode(ducklake_file_read_range('dl',f,0,4)) FROM dl.files LIMIT 1;
ROLLBACK;
SELECT 'orphans='||count(*) FROM glob('data/_ducklake_objects/*');
BEGIN;
INSERT INTO dl.files SELECT ducklake_file_import('dl','sample') FROM range(2100);
COMMIT;
SELECT 'published='||count(*) FROM meta.ducklake_object_version;
DELETE FROM dl.files;
CALL ducklake_expire_snapshots('dl',versions=>[1,2]);
CALL ducklake_object_gc('dl');
CALL ducklake_object_gc('dl');
CALL ducklake_object_gc('dl');
SELECT 'remaining='||count(*) FROM glob('data/_ducklake_objects/*');
"""
    result = subprocess.run([cli, "-batch", "-csv", "-bail", "-noheader"], cwd=work,
                            input=sql, text=True, capture_output=True, timeout=300)
    print(result.stdout)
    assert result.returncode == 0, result.stderr[:1000]
    for line in ('first=test', 'orphans=0', 'published=2100', '2100,1000,0,1000',
                 '0,1000,0,1000', '0,100,0,100', 'remaining=0'):
        assert line in result.stdout.splitlines(), line
