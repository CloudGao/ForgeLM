"""Windows managed DuckLake on the official DuckDB Python wheel."""

import hashlib
import os
from pathlib import Path

from ..config import get_settings

# Reviewed MSVC Release binaries. Never trust a checksum supplied by a restored lake.
EXTENSIONS = {
    "httpfs": "ec30fda30f81f90cf11052be6e7ccf22a98e138f18e31cf74c76f9971936947e",
    "ducklake": "f48e2e084efae251eb0da726b44ddaf8ac67da0c8d6bc17cac39b9837914f555",
}


def extension_directory():
    settings = get_settings()
    if settings.ducklake_extensions:
        return Path(settings.ducklake_extensions).resolve(strict=True)
    # Locate the new bundle next to a previous deployment, without executing the CLI.
    if settings.ducklake_library:
        runtime = Path(settings.ducklake_library).parent.parent
    elif settings.ducklake_cli:
        runtime = Path(settings.ducklake_cli).parent
    else:
        runtime = Path(__file__).resolve().parents[4] / "vendor/ducklake/runtime"
    return (runtime / "windows-msvc-x64").resolve(strict=True)


def checked_extensions(folder):
    paths = []
    for name, expected in EXTENSIONS.items():
        path = (folder / f"{name}.duckdb_extension").resolve(strict=True)
        if path.parent != folder:
            raise ValueError(f"Unexpected extension path: {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Untrusted extension: {name}")
        paths.append(path)
    return paths


def _text(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


class WheelLake:
    def __init__(self):
        import duckdb

        paths = checked_extensions(extension_directory())
        self.writer = duckdb.connect(
            config={
                "allow_unsigned_extensions": True,
                "autoinstall_known_extensions": False,
                "autoload_known_extensions": False,
            }
        )
        self.readers = []
        try:
            version = self.writer.execute("PRAGMA version").fetchone()
            platform = self.writer.execute("PRAGMA platform").fetchone()[0]
            if version[:2] != ("v2.0.0", "d54cbbe3df") or platform != "windows_amd64":
                raise RuntimeError(f"Unexpected DuckDB build: {version}, {platform}")
            for path in paths:
                self.writer.load_extension(path.as_posix())
            self.writer.execute("SELECT typeof(NULL::FILE),typeof(NULL::CONTENT)").fetchone()
            for _ in range(4):
                self.readers.append(self.writer.cursor())
        except BaseException:
            self.close()
            raise

    def close(self):
        for reader in self.readers:
            reader.close()
        self.writer.close()

    @staticmethod
    def query(conn, sql):
        import duckdb

        try:
            result = conn.execute(sql).fetchall()
        except duckdb.Error as exc:
            raise RuntimeError(str(exc)) from exc
        return ["|".join(map(_text, row)) for row in result]


if os.name == "nt":
    NativeLake = WheelLake
else:
    from .linux_lake import NativeLake as NativeLake
