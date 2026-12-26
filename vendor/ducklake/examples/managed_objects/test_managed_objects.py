import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import duckdb

from managed_objects import MAX_RANGE, REGISTRY, Lake


class ManagedTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.catalog = Path(tmp.name) / "samples.db"
        self.src = Path(tmp.name) / "sample.mcap"
        self.src.write_bytes(b"0123456789")
        self.lake = Lake(self.catalog)
        self.addCleanup(self.lake.db.close)
        self.sql = self.lake.db.execute
        self.sql("CREATE TABLE lake.samples(id INT, image FILE, message CONTENT)")

    def insert(self):
        with self.lake.transaction():
            ref = self.lake.put(self.src)
            parts = self.lake.content("start", ref, "again", ref)
            self.sql("INSERT INTO lake.samples VALUES (1, ?, ?)", [ref, parts])
        return ref

    def snapshot(self):
        return self.sql(
            "SELECT max(snapshot_id) FROM ducklake_snapshots('lake')"
        ).fetchone()[0]

    def test_history(self):
        first = self.insert()
        s1 = self.snapshot()
        self.src.write_bytes(b"replacement")
        with self.lake.transaction():
            second = self.lake.put(self.src, first)
            self.sql("UPDATE lake.samples SET image = ?", [second])
        self.assertEqual(second["object_id"], first["object_id"])
        self.assertNotEqual(second["version"], first["version"])
        s2 = self.snapshot()
        self.sql("DELETE FROM lake.samples")
        self.src.unlink()
        self.lake.db.close()
        with Lake(self.catalog) as reopened:
            sql = reopened.db.execute
            self.assertEqual(sql("SELECT * FROM lake.samples").fetchall(), [])
            for snap, expected in [(s1, b"123"), (s2, b"epl")]:
                row = sql(f"""SELECT file_read_range(image, 1, 3), message
                              FROM lake.samples AT (VERSION => {snap})""").fetchone()
                self.assertEqual(row[0], expected)
                self.assertEqual(
                    row[1], reopened.content("start", first, "again", first)
                )
            self.assertTrue(reopened.verify(first))
            self.assertTrue(reopened.verify(second))

    def test_rollback(self):
        before = self.snapshot()
        with self.assertRaises(duckdb.Error), self.lake.transaction():
            ref = self.lake.put(self.src)
            self.sql("INSERT INTO lake.samples VALUES ('bad', ?, NULL)", [ref])
        self.assertEqual(before, self.snapshot())
        self.assertEqual(list(self.lake.root.iterdir()), [])
        self.assertEqual(self.sql(f"SELECT count(*) FROM {REGISTRY}").fetchone()[0], 0)

    def test_range(self):
        ref = self.insert()
        for start, length, expected in [
            (9, 3, b"9"),
            (10, 4, b""),
            (0, 0, b""),
            (2**62, 1, b""),
        ]:
            self.assertEqual(self.lake.read_range(ref, start, length), expected)
        for start, length in [(-1, 2), (0, -1), (0, MAX_RANGE + 1), (2**63, 1)]:
            with self.assertRaises(ValueError):
                self.lake.read_range(ref, start, length)
        with self.lake.open(ref) as stream:
            stream.seek(5)
            self.assertEqual(stream.read(2), b"56")
        with self.assertRaises(KeyError):
            self.lake.open(dict(ref, object_id=uuid4()))

    def test_corruption_and_lazy_projection(self):
        ref = self.insert()
        path = self.lake._path(ref["version"])
        path.write_bytes(b"xxxxxxxxxx")
        self.assertFalse(self.lake.verify(ref))
        path.unlink()
        self.assertEqual(self.sql("SELECT id FROM lake.samples").fetchall(), [(1,)])
        with self.assertRaises(duckdb.Error):
            self.sql("SELECT file_read_range(image, 0, 1) FROM lake.samples").fetchall()

    def test_failed_verification(self):
        with patch("managed_objects.digest", return_value="bad"), self.assertRaises(
            OSError
        ):
            self.insert()
        self.assertEqual(list(self.lake.root.iterdir()), [])

    def test_empty(self):
        self.src.write_bytes(b"")
        ref = self.insert()
        self.assertEqual(self.lake.info(ref)["size_bytes"], 0)
        self.assertEqual(self.lake.read_range(ref, 0, 32), b"")
        self.assertTrue(self.lake.verify(ref))

    def test_large_offset(self):
        # Exercise the actual range reader without copying a 4 GiB fixture.
        import os

        version = uuid4()
        offset = 2**32 - 32768
        payload = bytes(range(256)) * 256
        with self.lake._path(version).open("xb") as stream:
            if os.name == "nt":
                import ctypes
                import msvcrt

                handle = ctypes.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
                returned = ctypes.c_ulong()
                if not ctypes.windll.kernel32.DeviceIoControl(
                    handle, 0x900C4, None, 0, None, 0, ctypes.byref(returned), None
                ):
                    self.skipTest("Sparse files unavailable")
            stream.seek(offset)
            stream.write(payload)
        self.assertEqual(
            self.lake._range(version, offset + len(payload), offset, len(payload)),
            payload,
        )

    def test_concurrent_reads(self):
        from concurrent.futures import ThreadPoolExecutor

        ref = self.insert()
        with self.lake.open(ref) as stream:
            self.assertEqual(stream.read(1), b"0")

            def read(i):
                with self.lake._open(ref["version"], 10) as reader:
                    reader.seek(i)
                    return reader.read(1)

            with ThreadPoolExecutor(4) as pool:
                self.assertEqual(
                    b"".join(pool.map(read, range(10))), self.src.read_bytes()
                )
            self.assertEqual(stream.read(1), b"1")


if __name__ == "__main__":
    unittest.main()
