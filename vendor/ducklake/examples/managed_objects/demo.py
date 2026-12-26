"""Run with python demo.py. The temporary lake is removed on exit."""

from pathlib import Path
from tempfile import TemporaryDirectory

from managed_objects import Lake

with TemporaryDirectory() as directory, Lake(Path(directory) / "demo.db") as lake:
    source = Path(directory) / "sample.bin"
    sql = lake.db.execute
    sql("""CREATE TABLE lake.training_samples (
        id UUID, prompt VARCHAR, answer VARCHAR, metadata JSON,
        image FILE, video FILE, audio FILE, mcap FILE, conversation CONTENT
    )""")
    source.write_bytes(b"first version")
    with lake.transaction():
        video = lake.put(source)
        sql(
            """INSERT INTO lake.training_samples(id, prompt, video, conversation)
               VALUES (uuid(), 'Describe this clip', ?, ?)""",
            [video, lake.content("watch", video)],
        )
    snapshot = sql(
        "SELECT max(snapshot_id) FROM ducklake_snapshots('lake')"
    ).fetchone()[0]
    source.write_bytes(b"second version")
    with lake.transaction():
        sql("UPDATE lake.training_samples SET video = ?", [lake.put(source, video)])
    source.unlink()
    query = "SELECT file_read_range(video, 0, 64) FROM lake.training_samples"
    print("Current:", sql(query).fetchone()[0])
    sql("DELETE FROM lake.training_samples")
    print("After delete:", sql(query).fetchall())
    print("Historical:", sql(f"{query} AT (VERSION => {snapshot})").fetchone()[0])
