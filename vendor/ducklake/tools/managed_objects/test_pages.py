"""Exercise the native writer and page cursor with synthetic registry metadata."""
from pathlib import Path
import subprocess
import sys
import tempfile

cli = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as work:
    def run(sql):
        result = subprocess.run([cli, "-batch", "-csv", "-bail", "-noheader"], cwd=work,
                                input=sql, text=True, capture_output=True, timeout=240)
        assert not result.returncode, result.stderr[:1200]
        return result.stdout

    Path(work, "seed").write_bytes(b"seed")
    attach = "LOAD ducklake; ATTACH 'ducklake:lake.db' AS dl (METADATA_CATALOG 'meta', DATA_INLINING_ROW_LIMIT 0);"
    # Synthetic versions have one retained edge each. Never attempt to read their bytes.
    init = run(attach + """
    SET threads=2;
    CREATE TABLE dl.seed (f FILE);
    INSERT INTO dl.seed VALUES (ducklake_file_import('dl','seed'));
    INSERT INTO meta.ducklake_object_version
      SELECT uuid(),md5(i::VARCHAR)::UUID,'bin',0,'',2 FROM range(100000) t(i);
    INSERT INTO meta.ducklake_object_live
      SELECT version,1 FROM meta.ducklake_object_version WHERE sha256='';
    INSERT INTO meta.ducklake_object_refs
      SELECT 999999, version, 1, (999999::HUGEINT << 64) + ((row_number() OVER () - 1) // 128)
      FROM meta.ducklake_object_version WHERE sha256='';
    CREATE TABLE dl.target(f FILE);
    BEGIN;
    INSERT INTO dl.target SELECT version::FILE
      FROM (SELECT * FROM meta.ducklake_object_version WHERE sha256='' LIMIT 9000) t,range(2);
    COMMIT;
    SELECT 'written='||count(*)||'/'||sum(n)||'/'||count(DISTINCT page_key)
      FROM meta.ducklake_object_refs WHERE fid=1;
    DROP TABLE dl.target;
    CALL ducklake_expire_snapshots('dl',versions=>[3,4]);
    CALL ducklake_object_gc('dl');
    SELECT 'cursor='||next_page FROM meta.ducklake_object_retired WHERE fid=1;
    """)
    print(init[-500:])
    assert 'written=9000/18000/71' in init and '8192,0,0,0' in init and 'cursor=64' in init
    again = run(attach + """
    CALL ducklake_object_gc('dl');
    SELECT 'retained='||count(*)||'/'||sum(n) FROM meta.ducklake_object_live;
    SELECT 'queue='||count(*) FROM meta.ducklake_object_retired;
    """)
    print(again)
    assert '808,0,0,0' in again and 'retained=100001/100001' in again and 'queue=0' in again
    # Probe the same typed IN filters used by GC on a populated catalog.
    import hashlib
    uuids = ",".join("'" + hashlib.md5(str(i).encode()).hexdigest() + "'::UUID" for i in range(1024))
    pages = "(-2)::HUGEINT," + ",".join(str((999999 << 64) + i) + "::HUGEINT" for i in range(8))
    for stmt in (
        f"SELECT * FROM ducklake_object_refs WHERE page_key IN ({pages})",
        f"DELETE FROM ducklake_object_refs WHERE page_key IN ({pages})",
        f"UPDATE ducklake_object_live AS l SET n=l.n-d.n FROM changes d WHERE l.version=d.version AND l.version IN ({uuids}) RETURNING version,n",
        f"DELETE FROM ducklake_object_version WHERE version IN ({uuids})",
    ):
        plan = run(f"""
        ATTACH 'lake.db' AS meta;
        USE meta;
        CREATE TEMP TABLE changes AS SELECT version,0 n FROM ducklake_object_live WHERE version IN ({uuids});
        BEGIN;
        EXPLAIN ANALYZE {stmt};
        ROLLBACK;
        """)
        print(stmt[:36], "index", "Index Scan" in plan)
        assert "Index Scan" in plan, stmt[:80]
