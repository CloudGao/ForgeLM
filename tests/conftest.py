from __future__ import annotations

import gc
import tempfile
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from llm_platform_core.storage_cleanup import filesystem_path

# Own a unique tree per pytest process, including mkdtemp() workspaces and
# temporary files created by child processes. Never sweep the caller's TEMP.
# Cleanup must preserve trailing dots in WSL filenames on Windows. Keep
# ordinary paths for application URLs and pass verbatim paths to rmtree.
_temp_parent = Path(tempfile.gettempdir()).resolve()
_session_dir = tempfile.TemporaryDirectory(prefix="flm-", dir=filesystem_path(_temp_parent))
TEST_ROOT = _temp_parent / Path(_session_dir.name).name
_env = pytest.MonkeyPatch()
_env.setattr(tempfile, "tempdir", str(TEST_ROOT))
for _name in ("TEMP", "TMP", "TMPDIR"):
    _env.setenv(_name, str(TEST_ROOT))
_env.setenv("NODE_COMPILE_CACHE", str(TEST_ROOT / "node-cache"))
_env.setenv("LLM_PLATFORM_DUCKLAKE_ROOT", "")
_env.setenv("LLM_PLATFORM_DATABASE_URL", f"sqlite:///{(TEST_ROOT / 'test.db').as_posix()}")
_env.setenv("LLM_PLATFORM_STORAGE_ROOT", "")

from llm_platform.database import engine, init_database  # noqa: E402
from llm_platform.legacy import app  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def migrated_test_database():
    init_database()


@pytest.fixture(autouse=True)
def isolated_metadata(migrated_test_database, monkeypatch, tmp_path):
    from llm_platform.services import storage_retention

    monkeypatch.setattr(
        storage_retention, "policy_path", lambda: tmp_path / "policy" / "storage.json"
    )
    platform_root = storage_retention.platform_state_root
    monkeypatch.setattr(
        storage_retention,
        "platform_state_root",
        lambda configured: platform_root(configured) if configured else tmp_path / "platform",
    )
    # Services/background workers open their own sessions, so an outer rollback
    # cannot isolate these tests. Clear only the dedicated test database between
    # cases, preserving the real migrated schema and Alembic revision.
    connection = engine.raw_connection()
    try:
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=OFF")
        tables = cursor.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        for (name,) in tables:
            if name != "alembic_version" and not name.startswith("sqlite_"):
                cursor.execute('DELETE FROM "' + name.replace('"', '""') + '"')
        connection.commit()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()
    finally:
        connection.close()


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    with TestClient(app) as test_client:
        yield test_client


def pytest_configure(config: pytest.Config) -> None:
    # Preserve caller-supplied --basetemp. Keep the default short for Windows.
    if config.option.basetemp is None:
        config.option.basetemp = str(TEST_ROOT / "cases")


def pytest_unconfigure(config: pytest.Config) -> None:
    # Called after fixture teardown even on failed tests and collection errors.
    # SQLite on Windows keeps files locked until pooled connections close.
    try:
        gc.collect()
        engine.dispose()
    finally:
        _env.undo()
        _session_dir.cleanup()
