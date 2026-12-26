"""Run with python3 file_path.py /path/to/duckdb [local-rclone-store]."""

import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

cli = Path(sys.argv[1]).resolve()
remote = len(sys.argv) > 2
prefix = "path-" + uuid4().hex
setup = "LOAD ducklake;\n"
root = "data"
if remote:
    secret = (Path(sys.argv[2]) / "secret").read_text().strip()
    if not secret.isalnum():
        raise ValueError("Expected the local test service's alphanumeric secret")
    root = f"s3://ducklake-test/{prefix}"
    setup += f"""
    LOAD httpfs;
    CREATE SECRET path_test (TYPE s3, KEY_ID 'ducklake', SECRET '{secret}',
        ENDPOINT '127.0.0.1:19090', URL_STYLE 'path', USE_SSL false,
        REGION 'us-east-1', SCOPE 's3://ducklake-test/');
    """
setup += f"ATTACH 'ducklake:lake.db' AS dl (DATA_PATH '{root}/');\n"


def run(work, sql):
    result = subprocess.run(
        [cli, "-batch", "-bail", "-list", "-noheader"],
        cwd=work, input=setup + sql, text=True, capture_output=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.replace(secret, "***") if remote else result.stderr)
    lines = result.stdout.strip().splitlines()
    if remote and lines and lines[0] == "true":  # CREATE SECRET
        lines.pop(0)
    return lines


with tempfile.TemporaryDirectory() as work:
    sources = ["a.parquet", "b.parquet", "c.csv", "d.jsonl"]
    run(work, """
        COPY (SELECT i AS id, md5(i::VARCHAR) AS payload FROM range(262144) t(i))
          TO 'a.parquet' (FORMAT PARQUET, COMPRESSION UNCOMPRESSED, ROW_GROUP_SIZE 16384);
        COPY (SELECT 262144 AS id, 'extra' AS label) TO 'b.parquet' (FORMAT PARQUET);
        COPY (SELECT 3 AS id, 'three' AS s) TO 'c.csv' (FORMAT CSV, HEADER);
        COPY (SELECT 4 AS id, 'four' AS s) TO 'd.jsonl' (FORMAT JSON);
        CREATE TABLE dl.samples (k INTEGER, f FILE);
        INSERT INTO dl.samples VALUES (1,ducklake_file_import('dl','a.parquet')),
          (2,ducklake_file_import('dl','b.parquet')), (3,ducklake_file_import('dl','c.csv')),
          (4,ducklake_file_import('dl','d.jsonl'));
    """)
    size = Path(work, sources[0]).stat().st_size
    for source in sources:
        Path(work, source).unlink()

    # Start a new process so import-time caches cannot satisfy these reads.
    query = "SELECT id FROM read_parquet(getvariable('p')) WHERE id=12345"
    check_resolution = ""
    if remote:
        check_resolution = f"""
            SELECT 'resolved', starts_with(getvariable('p'),'{root}/_ducklake_objects/'),
                   count(*) FROM duckdb_logs_parsed('HTTP')
            WHERE contains(request.url,'/_ducklake_objects/');
        """
    scan = f"""
        BEGIN;
        SET VARIABLE p=(SELECT ducklake_file_path('dl',f) FROM dl.samples WHERE k=1);
        {check_resolution}
        EXPLAIN {query};
        {query};
        COMMIT;
    """
    if remote:
        scan = "CALL enable_logging('HTTP', storage='memory');" + scan + """
            SELECT 'traffic', count(*), count(request.headers['Range']) FILTER (
                       WHERE response.headers['Content-Range'] IS NOT NULL
                         AND response.headers['Content-Length'] IS NOT NULL),
                   sum(response.headers['Content-Length']::BIGINT)
            FROM duckdb_logs_parsed('HTTP')
            WHERE request.type='GET' AND contains(request.url,'/_ducklake_objects/');
        """
    lines = run(work, scan)
    plan = "".join(lines).replace(" ", "")
    assert "12345" in lines and "Projections:id" in plan and "Filters:id=12345" in plan, lines
    if remote:
        assert any(line.endswith("resolved|true|0") for line in lines), lines
        tag, gets, ranges, transferred = lines[-1].split("|")
        assert tag == "traffic" and gets == ranges and 0 < int(transferred) < size // 2, lines
        print(f"{ranges} range GETs, {transferred} of {size} bytes")

    rows = run(work, """
        BEGIN;
        SET VARIABLE sources=(SELECT list(ducklake_file_path('dl',f) ORDER BY k) FROM dl.samples WHERE k<=2);
        SET VARIABLE c=(SELECT ducklake_file_path('dl',f) FROM dl.samples WHERE k=3);
        SET VARIABLE j=(SELECT ducklake_file_path('dl',f) FROM dl.samples WHERE k=4);
        SELECT count(*),sum(id),count(payload),max(label),bool_and(payload=md5(id::VARCHAR))
          FROM read_parquet(getvariable('sources'),union_by_name=true);
        SELECT * FROM read_csv(getvariable('c'));
        SELECT * FROM read_json(getvariable('j'));
        SELECT content=E'id,s\\n3,three\\n' FROM read_text(getvariable('c'));
        SELECT content=encode(E'id,s\\n3,three\\n') FROM read_blob(getvariable('c'));
        COMMIT;
    """)
    assert rows == ["262145|34359869440|262144|extra|true", "3|three", "4|four", "true", "true"], rows
    if remote:
        run(work, """
            DROP TABLE dl.samples;
            CALL ducklake_expire_snapshots('dl',versions=>[1,2]);
            CALL ducklake_object_gc('dl');
        """)
        assert run(work, f"SELECT count(*) FROM glob('{root}/_ducklake_objects/*');") == ["0"]
    print("All five readers passed", root)
