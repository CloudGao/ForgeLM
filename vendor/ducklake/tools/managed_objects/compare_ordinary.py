"""Compare ordinary SQL results and CLI timings on two equivalent local builds."""

from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

SQL = """
LOAD ducklake;
SET threads=2;
ATTACH 'ducklake:t.db' AS dl (METADATA_CATALOG 'meta', DATA_INLINING_ROW_LIMIT 100);
CREATE TABLE dl.ordinary(v STRUCT(object_id UUID, version UUID));
INSERT INTO dl.ordinary SELECT {'object_id':uuid(),'version':uuid()};
SELECT count(*), count(v.version) FROM dl.ordinary;
SELECT count(*) FROM meta.ducklake_data_file;
CREATE TABLE dl.big AS SELECT i, i%100 AS g FROM range(100000) t(i);
UPDATE dl.big SET g=0 WHERE i=5;
DELETE FROM dl.big WHERE i=12;
SELECT count(*), sum(g) FROM dl.big;
SELECT count(*) FROM duckdb_tables()
WHERE database_name='meta' AND starts_with(table_name,'ducklake_object_');
"""


def run(cli):
    with tempfile.TemporaryDirectory() as work:
        start = time.monotonic()
        result = subprocess.run(
            [cli, "-csv", "-noheader", "-bail", "-init", "/dev/null"],
            cwd=work, input=SQL, capture_output=True, text=True, timeout=120
        )
        elapsed = time.monotonic() - start
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == ["1,1", "0", "99999,4949983", "0"], result.stdout
        return elapsed


if __name__ == "__main__":
    baseline, candidate = [Path(arg).resolve() for arg in sys.argv[1:]]
    samples = {"baseline": [], "candidate": []}
    builds = [("baseline", baseline), ("candidate", candidate)]
    for iteration in range(8):
        for name, cli in builds:
            elapsed = run(cli)
            if iteration:
                samples[name].append(elapsed)
        builds.reverse()
    for name, values in samples.items():
        print(name, "median seconds", statistics.median(values), "samples", values)
