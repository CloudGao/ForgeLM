"""Local managed objects on DuckLake. One connection per worker."""

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID, uuid4

import duckdb

CHUNK = 1024 * 1024
MAX_RANGE = 16 * CHUNK
REGISTRY = "lake._managed.versions"


def digest(stream):
    checksum = hashlib.sha256()
    for block in iter(lambda: stream.read(CHUNK), b""):
        checksum.update(block)
    return checksum.hexdigest()


class Lake:
    def __init__(self, catalog):
        catalog = Path(catalog).resolve()
        catalog.parent.mkdir(parents=True, exist_ok=True)
        self.root = catalog.with_name(catalog.name + ".objects")
        self.root.mkdir(exist_ok=True)
        self.pending = None
        self.db = db = duckdb.connect()
        db.execute("LOAD ducklake")
        uri = ("ducklake:" + catalog.as_posix()).replace("'", "''")
        db.execute(f"ATTACH '{uri}' AS lake (DATA_INLINING_ROW_LIMIT 0)")
        db.execute("CREATE TYPE FILE AS STRUCT(object_id UUID, version UUID)")
        db.execute("CREATE TYPE CONTENT AS STRUCT(txt VARCHAR, media FILE)[]")
        db.execute("CREATE SCHEMA IF NOT EXISTS lake._managed")
        db.execute(f"""CREATE TABLE IF NOT EXISTS {REGISTRY} (
            object_id UUID, version UUID, format VARCHAR, size_bytes BIGINT, sha256 VARCHAR
        )""")
        db.create_function(
            "_read_managed",
            self._range,
            ["UUID", "BIGINT", "BIGINT", "BIGINT"],
            "BLOB",
            side_effects=True,
        )
        db.execute(f"""CREATE TEMP MACRO file_read_range(ref, off_bytes, n_bytes) AS (
            SELECT _read_managed(v.version, v.size_bytes, off_bytes, n_bytes)
            FROM {REGISTRY} v WHERE v.object_id = (ref).object_id AND v.version = (ref).version
        )""")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()

    @contextmanager
    def transaction(self):
        if self.pending is not None:
            raise RuntimeError("Nested transactions are unsupported")
        self.db.execute("BEGIN")
        self.pending = []
        try:
            yield self
        except BaseException:
            self.db.execute("ROLLBACK")
            for version in self.pending:
                self._discard(version)
            raise
        else:
            # Commit errors may mean publication succeeded. Preserve the bytes.
            self.db.execute("COMMIT")
        finally:
            self.pending = None

    def _path(self, version):
        return self.root / str(UUID(str(version)))

    def info(self, ref):
        row = self.db.execute(
            f"""SELECT format, size_bytes, sha256 FROM {REGISTRY}
            WHERE object_id = ? AND version = ?""",
            [ref["object_id"], ref["version"]],
        ).fetchone()
        if row is None:
            raise KeyError("Unknown object version")
        return dict(zip(("format", "size_bytes", "sha256"), row))

    def put(self, source, previous=None):
        if self.pending is None:
            raise RuntimeError("Use lake.transaction()")
        source = Path(source)
        if previous is not None:
            self.info(previous)
        oid = uuid4() if previous is None else previous["object_id"]
        version = uuid4()
        size, checksum = self._store(source, version)
        self.db.execute(
            f"INSERT INTO {REGISTRY} VALUES (?, ?, ?, ?, ?)",
            [oid, version, source.suffix[1:].lower(), size, checksum],
        )
        return {"object_id": oid, "version": version}

    def _discard(self, version):
        self._path(version).unlink(missing_ok=True)

    def _store(self, source, version):
        path = self._path(version)
        checksum = hashlib.sha256()
        with source.open("rb") as src, path.open("xb") as dst:
            self.pending.append(version)
            before = os.fstat(src.fileno())
            for block in iter(lambda: src.read(CHUNK), b""):
                dst.write(block)
                checksum.update(block)
            dst.flush()
            os.fsync(dst.fileno())
            after = os.fstat(src.fileno())
            size = dst.tell()
            if size != before.st_size or before.st_mtime_ns != after.st_mtime_ns:
                raise OSError("Source changed during import")
        with path.open("rb") as stored:
            if digest(stored) != checksum.hexdigest():
                raise OSError("Copy verification failed")
        return size, checksum.hexdigest()

    def content(self, *parts):
        result = []
        for part in parts:
            if isinstance(part, str):
                result.append({"txt": part, "media": None})
            else:
                self.info(part)
                result.append({"txt": None, "media": part})
        return result

    def _open(self, version, size):
        stream = self._path(version).open("rb")
        if os.fstat(stream.fileno()).st_size != size:
            stream.close()
            raise OSError("Object size mismatch")
        return stream

    def open(self, ref):
        return self._open(ref["version"], self.info(ref)["size_bytes"])

    def verify(self, ref):
        expected = self.info(ref)["sha256"]
        with self.open(ref) as stream:
            return digest(stream) == expected

    def _range(self, version, size, offset, length):
        if not 0 <= offset < 2**63 or not 0 <= length <= MAX_RANGE:
            raise ValueError("Invalid byte range (maximum 16 MiB per call)")
        with self._open(version, size) as stream:
            if offset >= size:
                return b""
            stream.seek(offset)
            count = min(length, size - offset)
            data = stream.read(count)
            if len(data) != count:
                raise OSError("Unexpected end of object")
            return data

    def read_range(self, ref, offset, length):
        return self._range(ref["version"], self.info(ref)["size_bytes"], offset, length)
