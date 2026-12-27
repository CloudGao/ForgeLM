"""C API of the bundled DuckDB with statically linked managed DuckLake."""

import ctypes as c
import os
from contextlib import nullcontext
from pathlib import Path

from ..config import get_settings


def library_path():
    settings = get_settings()
    if settings.ducklake_library:
        return Path(settings.ducklake_library).resolve(strict=True)
    name = "windows-x64/libduckdb.dll" if os.name == "nt" else "libduckdb.so"
    # Older supervisors supply the runtime directory through a CLI path.
    # Only use its parent for discovery. No subprocess or executable is needed.
    if settings.ducklake_cli:
        return (Path(settings.ducklake_cli).parent / name).resolve(strict=True)
    return (Path(__file__).resolve().parents[4] / "vendor/ducklake/runtime" / name).resolve(
        strict=True
    )


class Result(c.Structure):
    # duckdb_result from duckdb.h. Data access only through the exported functions.
    _fields_ = [(name, c.c_uint64) for name in ("columns", "rows", "changed")] + [
        (name, c.c_void_p) for name in ("data", "error", "internal")
    ]


def load(path):
    with os.add_dll_directory(str(path.parent)) if os.name == "nt" else nullcontext():
        lib = c.CDLL(str(path))
    ptr, idx, result = c.c_void_p, c.c_uint64, c.POINTER(Result)

    def bind(name, returns, *args):
        fn = getattr(lib, "duckdb_" + name)
        fn.argtypes = args
        fn.restype = returns

    bind("open", c.c_int, c.c_char_p, c.POINTER(ptr))
    bind("close", None, c.POINTER(ptr))
    bind("connect", c.c_int, ptr, c.POINTER(ptr))
    bind("disconnect", None, c.POINTER(ptr))
    bind("query", c.c_int, ptr, c.c_char_p, result)
    bind("result_error", c.c_char_p, result)
    bind("destroy_result", None, result)
    bind("row_count", idx, result)
    bind("column_count", idx, result)
    bind("column_type", c.c_int, result, idx)
    bind("value_varchar", ptr, result, idx, idx)
    bind("free", None, ptr)
    bind("library_version", c.c_char_p)
    if lib.duckdb_library_version() != b"v2.0.0" and os.name == "nt":
        raise RuntimeError("Expected Windows DuckDB v2.0.0")
    return lib


class NativeLake:
    def __init__(self, path):
        self.lib = load(path)
        self.db = c.c_void_p()
        self.connections = []
        if self.lib.duckdb_open(None, c.byref(self.db)):
            raise RuntimeError("Cannot open native DuckDB")
        try:
            self.writer = self.connect()
            if os.name == "nt" and self.query(
                self.writer, "SELECT source_id FROM pragma_version()"
            ) != ["d54cbbe3df"]:
                raise RuntimeError("Managed DuckLake requires DuckDB source d54cbbe3df")
            self.readers = [self.connect() for _ in range(4)]
        except BaseException:
            self.close()
            raise

    def connect(self):
        handle = c.c_void_p()
        if self.lib.duckdb_connect(self.db, c.byref(handle)):
            raise RuntimeError("Cannot connect to native DuckDB")
        self.connections.append(handle)
        return handle

    def close(self):
        for handle in self.connections:
            self.lib.duckdb_disconnect(c.byref(handle))
        self.connections.clear()
        if self.db:
            self.lib.duckdb_close(c.byref(self.db))

    def query(self, conn, sql):
        if chr(0) in sql:
            raise ValueError("Invalid SQL")
        lib = self.lib
        data = Result()
        ref = c.byref(data)
        try:
            if lib.duckdb_query(conn, sql.encode(), ref):
                message = lib.duckdb_result_error(ref) or b"Native DuckDB query failed"
                raise RuntimeError(message.decode(errors="replace"))
            columns = lib.duckdb_column_count(ref)
            # The legacy scalar accessor cannot materialize UUID/nested results;
            # even unrelated fields may silently become NULL. Project them as text.
            if any(
                lib.duckdb_column_type(ref, i) in (24, 25, 26, 27, 28, 33) for i in range(columns)
            ):
                raise RuntimeError("Project complex DuckLake result columns as VARCHAR or JSON")
            rows = []
            for row in range(lib.duckdb_row_count(ref)):
                fields = []
                for column in range(columns):
                    value = lib.duckdb_value_varchar(ref, column, row)
                    try:
                        fields.append(c.string_at(value).decode() if value else "")
                    finally:
                        if value:
                            lib.duckdb_free(value)
                rows.append("|".join(fields))
            return rows
        finally:
            lib.duckdb_destroy_result(ref)
