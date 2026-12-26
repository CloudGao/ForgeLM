"""Exercise the native CLI and offline collector in a fresh isolated lake."""

import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


def exercise(root, cli, collector):
    catalog = root / "gc.db"
    objects = root / "gc.db.files" / "_ducklake_objects"
    attach = f"LOAD ducklake; ATTACH 'ducklake:{catalog}' AS dl (METADATA_CATALOG 'meta');"
    command = [cli, "-batch", "-bail", "-csv", "-init", "/dev/null"]

    def sql(statement):
        r = subprocess.run(
            command, input=attach + statement, text=True, cwd=root, capture_output=True, timeout=60, check=False
        )
        assert not r.returncode, r.stderr
        return r.stdout.strip()

    def gc(*args, fail=False):
        r = subprocess.run(
            [collector, catalog, *args], cwd=root, capture_output=True, text=True, timeout=60, check=False
        )
        assert bool(r.returncode) == fail, (r.stderr, r.stdout)
        return r.stdout + r.stderr

    (root / "src").write_bytes(b"01234567")
    sql("""
        CREATE TABLE dl.t (f FILE, parts CONTENT);
        INSERT INTO dl.t VALUES (ducklake_file_import('dl', 'src'), NULL);
        UPDATE dl.t SET parts=[{'txt':NULL, 'media':f}, {'txt':NULL, 'media':f}],
                        f=ducklake_file_replace('dl', 'src', f);
        DELETE FROM dl.t;
    """)

    def counts():
        return (
            sql("SELECT string_agg(n::VARCHAR, ',' ORDER BY n) FROM meta.ducklake_object_counts;")
            .splitlines()[-1]
            .strip(chr(34))
        )

    def files():
        return [entry for entry in objects.iterdir() if entry.is_file()]

    assert "inline_rows=2" in gc("--index")
    assert counts() == "1,3"
    assert "inline_rows=0" in gc()
    assert "candidates=0" in gc("--apply")
    assert len(files()) == 2
    sql("CALL ducklake_expire_snapshots('dl', versions => [2]);")
    assert "inline_rows=0" in gc("--index")
    assert counts() == "1,2"
    sql("CALL ducklake_expire_snapshots('dl', versions => [3]);")
    assert "candidates=2" in gc()
    assert len(files()) == 2
    assert "candidates=2" in gc("--apply")
    assert not files()
    assert "candidates=0" in gc("--apply")
    print("OK historical references, repeated CONTENT, expiry, dry-run, deletion and replay")

    sql("INSERT INTO dl.t VALUES (ducklake_file_import('dl', 'src'), NULL);")
    live = files()[0]
    data = live.read_bytes()
    live.write_bytes(b"XXXXXXXX")
    assert sql("SELECT ducklake_file_verify('dl', f) FROM dl.t;").endswith("false")
    live.write_bytes(data)
    assert sql("SELECT ducklake_file_verify('dl', f) FROM dl.t;").endswith("true")
    marker = objects / "_pending" / (live.name + ".pending")
    marker.write_text("ducklake-upload-v1 " + live.name)
    assert "markers=1" in gc("--apply")
    assert not marker.exists() and live.read_bytes() == data
    print("OK same-size corruption and committed journal recovery")

    with subprocess.Popen(command, cwd=root, stdin=subprocess.PIPE, text=True) as writer:
        try:
            writer.stdin.write(attach + """
                BEGIN;
                INSERT INTO dl.t VALUES (ducklake_file_import('dl', 'src'), NULL);
                COPY (SELECT 1) TO 'ready.csv';
            """)
            writer.stdin.flush()
            for _ in range(300):
                if (root / "ready.csv").exists():
                    break
                time.sleep(0.1)
            assert (root / "ready.csv").exists() and len(list((objects / "_pending").glob("*.pending"))) == 1
            assert "lock" in gc("--apply", fail=True).lower()
        finally:
            writer.kill()
            writer.wait()
    assert "candidates=1" in gc()
    gc("--apply")
    assert files() == [live]
    print("OK exclusive writer lock and process crash recovery")

    sql("CALL ducklake_flush_inlined_data('dl');")
    assert "candidates=0" in gc("--index")
    assert counts() == "1"
    print("OK inline flush transfers the reference without double counting")

    queued = objects / str(uuid4())
    queued.write_bytes(b"queued")
    sql(f"INSERT INTO meta.ducklake_object_gc_queue VALUES ('{queued.name}');")
    assert "candidates=1" in gc("--apply")
    assert not queued.exists() and live.exists()
    sql("ALTER TABLE dl.t RENAME TO renamed;")
    assert "candidates=0" in gc()
    sql("ALTER TABLE dl.renamed RENAME TO t;")
    assert "candidates=0" in gc()
    sql("INSERT INTO dl.t VALUES ({'object_id':uuid(), 'version':uuid()}, NULL);")
    assert "Dangling" in gc("--apply", fail=True)
    assert live.exists()
    print("OK deletion queue replay and fail-closed dangling reference")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        exercise(Path(directory), *[Path(s).resolve() for s in sys.argv[1:]])
