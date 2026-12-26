"""Warm single-reader latency comparison with identical 64 KiB reads."""

import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from managed_objects import Lake
from s3_lake import S3Lake


def compare(backend, root, source):
    with backend(root / (backend.__name__ + ".db")) as lake:
        sql = lake.db.execute
        sql("CREATE TABLE lake.bench(video FILE)")

        class EndTrial(Exception):
            pass

        try:
            with lake.transaction():
                ref = lake.put(source)
                sql("INSERT INTO lake.bench VALUES (?)", [ref])
                with lake.open(ref) as stream, source.open("rb") as original:
                    for mode in ("stream", "sql"):
                        times = []
                        for i in range(33):
                            offset = (i * 524287) % (source.stat().st_size - 65536)
                            original.seek(offset)
                            expected = original.read(65536)
                            start = perf_counter_ns()
                            if mode == "stream":
                                stream.seek(offset)
                                result = stream.read(65536)
                            else:
                                result = sql(
                                    "SELECT file_read_range(video, ?, 65536) FROM lake.bench",
                                    [offset],
                                ).fetchone()[0]
                            times.append((perf_counter_ns() - start) / 1e6)
                            assert result == expected
                        print(
                            backend.__name__,
                            mode,
                            "median ms",
                            round(median(times[1:]), 4),
                        )
                raise EndTrial
        except EndTrial:
            pass


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "benchmark.bin"
        source.write_bytes(os.urandom(16 * 1024**2))
        for backend in (Lake, S3Lake):
            compare(backend, root, source)
