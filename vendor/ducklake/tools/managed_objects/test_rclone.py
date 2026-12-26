"""Run only against the dedicated local rclone test bucket. Keeps the test lake for inspection."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4


def main():
    cli = Path(sys.argv[1]).resolve()
    store = Path(sys.argv[2]).resolve()
    key = (store / "secret").read_text().strip()
    if not key.isalnum():
        raise ValueError("Expected the local test service's alphanumeric secret")
    name = "native-" + uuid4().hex
    root = store / name
    root.mkdir()
    data = os.urandom(33 * 1024**2)
    (root / "source.bin").write_bytes(data)
    (root / "second.bin").write_bytes(b"second")
    sql = f"""
    LOAD httpfs;
    LOAD ducklake;
    CREATE SECRET localtest (TYPE s3, KEY_ID 'ducklake', SECRET '{key}', ENDPOINT '127.0.0.1:19090',
        URL_STYLE 'path', USE_SSL false, REGION 'us-east-1', SCOPE 's3://ducklake-test');
    ATTACH 'ducklake:samples.db' AS dl (DATA_PATH 's3://ducklake-test/{name}/', DATA_INLINING_ROW_LIMIT 0);
    CREATE TABLE dl.samples(id INT, media FILE);
    CALL enable_logging('HTTP', storage='memory');
    INSERT INTO dl.samples VALUES (1,ducklake_file_import('dl','source.bin'));
    SELECT 'multipart=' || (count(*) FILTER (WHERE request.type='POST') >= 2
        AND count(*) FILTER (WHERE request.type='PUT') >= 3) FROM duckdb_logs_parsed('HTTP');
    SET VARIABLE s=(SELECT id FROM ducklake_current_snapshot('dl'));
    UPDATE dl.samples SET media=ducklake_file_replace('dl','second.bin',media);
    DELETE FROM dl.samples;
    SELECT sha256(ducklake_file_read_range('dl',media,8388508,65536))
    FROM dl.samples AT (VERSION => getvariable('s'));
    """
    collect = "--gc" in sys.argv[3:]
    if collect:
        # Only retire objects created by this invocation under its fresh UUID prefix.
        sql += f"""
        CALL ducklake_expire_snapshots('dl',versions=>[1,2,3]);
        CALL ducklake_object_gc('dl');
        CALL ducklake_object_gc('dl');
        SELECT 'remaining=' || count(*) FROM glob('s3://ducklake-test/{name}/_ducklake_objects/*');
        """
    expected = hashlib.sha256(data[8388508 : 8388508 + 65536]).hexdigest()
    result = subprocess.run(
        [cli, "-batch", "-bail", "-csv", "-init", "/dev/null"],
        env={**os.environ, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"},
        cwd=root,
        input=sql,
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )
    if result.returncode or expected not in result.stdout or "multipart=true" not in result.stdout:
        raise RuntimeError((result.stderr + result.stdout).replace(key, "***")[:1000])
    if collect and ("remaining=0" not in result.stdout or "2,2," not in result.stdout):
        raise RuntimeError(result.stdout.replace(key, "***")[:1000])
    if collect:
        print("OK online GC removed both test versions")
    print("OK multipart POST/PUT and 64 KiB historical SHA-256", expected, root)


if __name__ == "__main__":
    main()
