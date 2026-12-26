"""Run against the loopback S3 server. Keeps two versions for inspection."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from s3_lake import BUCKET, STORE, S3Lake

catalog = STORE / "test.db"
sample = uuid4()
with TemporaryDirectory() as tmp, S3Lake(catalog) as lake:
    sql = lake.db.execute
    sql("CREATE TABLE IF NOT EXISTS lake.samples(id UUID, video FILE)")
    source = Path(tmp) / "test.bin"
    source.write_bytes(os.urandom(16 * 1024**2))
    start = perf_counter()
    with lake.transaction():
        ref = lake.put(source)
        sql("INSERT INTO lake.samples VALUES (?, ?)", [sample, ref])
    print(
        "16 MiB upload + SHA-256 readback + commit (ms)",
        round(1000 * (perf_counter() - start), 2),
    )
    snapshot = sql(
        "SELECT max(snapshot_id) FROM ducklake_snapshots('lake')"
    ).fetchone()[0]
    offset = 8 * 1024**2 - 100
    with source.open("rb") as f:
        f.seek(offset)
        expected = f.read(65536)
    source.write_bytes(b"second")
    with lake.transaction():
        newer = lake.put(source, ref)
        sql("UPDATE lake.samples SET video = ? WHERE id = ?", [newer, sample])
    source.unlink()
    assert lake.read_range(newer, 0, 20) == b"second"
    sql("DELETE FROM lake.samples WHERE id = ?", [sample])
    try:
        with lake.transaction():
            aborted = lake.put(Path(__file__))
            raise ValueError("abort")
    except ValueError as exc:
        assert str(exc) == "abort"
    assert not lake.client.list_objects_v2(
        Bucket=BUCKET, Prefix=str(aborted["version"])
    ).get("Contents", [])

with S3Lake(catalog) as lake:
    events = []

    def record(http_response, parsed, **kwargs):
        events.append(
            (
                http_response.status_code,
                parsed.get("ContentRange"),
                parsed["ContentLength"],
            )
        )

    lake.client.meta.events.register("after-call.s3.GetObject", record)
    sql = lake.db.execute
    table = f"lake.samples AT (VERSION => {snapshot}) WHERE id = ?"
    assert sql(f"SELECT id FROM {table}", [sample]).fetchone()[0] == sample
    assert not events
    start = perf_counter()
    data = sql(
        f"SELECT file_read_range(video, {offset}, 65536) FROM {table}", [sample]
    ).fetchone()[0]
    elapsed = perf_counter() - start
    assert data == expected
    assert len(events) == 1 and events[0][2] == 65536
    print("SQL historical range (ms)", round(elapsed * 1000, 2), events)
    print("sample", sample, "snapshot", snapshot, "version", ref["version"])
    assert lake.verify(ref)
