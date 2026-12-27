import io
import os
from datetime import timedelta
from uuid import uuid4

import pytest
from llm_platform.config import get_settings
from llm_platform.database import SessionLocal
from llm_platform.models import Project, Task, utcnow
from llm_platform.services import storage_management


@pytest.fixture(autouse=True)
def isolated_global_workspace(tmp_path, monkeypatch):
    # Startup registers this project before storage_root is set. Full scans
    # include its files even when its workspace is outside the managed root.
    monkeypatch.setattr(get_settings(), "global_assets_workspace_uri", str(tmp_path / "global-assets"))


@pytest.fixture
def storage_root(client, tmp_path, monkeypatch):
    root = tmp_path / "managed"
    root.mkdir()
    monkeypatch.setattr(get_settings(), "storage_root", str(root))
    monkeypatch.setenv("LLM_PLATFORM_STORAGE_ROOT", str(root))
    monkeypatch.setattr(storage_management._executor, "submit", lambda fn, *args: fn(*args))
    return root


def write(path, data=b"12345", days=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if days:
        stamp = (utcnow() - timedelta(days=days)).timestamp()
        os.utime(path, (stamp, stamp))
    return path


def scan(client, ids=None):
    result = client.post("/api/storage/scans", json={"project_ids": ids or []})
    assert result.status_code == 202, result.text
    result = client.get(f"/api/storage/scans/{result.json()['id']}").json()
    assert result["status"] == "succeeded", result
    return result


def test_global_accounting_includes_shared_and_nested_projects_once(client, storage_root):
    root = storage_root
    outer = root / "projects" / "outer"
    nested = outer / "nested"
    write(outer / "runs" / "file")
    write(nested / "artifacts" / "file")
    for relative in ["dataset/objects/file", "weights/objects/file", "platform/backups/old.db",
                     "platform/cache/file", "projects/unregistered/file", "platform.db"]:
        write(root / relative)
    with SessionLocal() as session:
        projects = [Project(name=uuid4().hex, target_model_name="m", workspace_uri=str(p)) for p in (outer, nested)]
        session.add_all(projects)
        session.commit()
        ids = [p.id for p in projects]
    result = scan(client)
    summary = result["summary"]
    assert summary["managed_bytes"] == 8 * 5
    assert sum(summary["categories"].values()) == 40
    assert sum(v["managed_bytes"] for v in summary["volumes"]) == 40
    assert sum(p["managed_bytes"] for p in summary["projects"]) == 10
    assert summary["categories"]["global_dataset"] == 5
    assert summary["categories"]["global_weights"] == 5
    assert summary["categories"]["platform_backup"] == 5
    assert summary["scope"] == "all"
    scoped = scan(client, [ids[1]])["summary"]
    assert scoped["managed_bytes"] == 5 and scoped["shared_directories"] == []
    assert scoped["scope"] == "projects"


def test_unreadable_shared_directory_is_reported_not_silently_zero(client, storage_root, monkeypatch):
    write(storage_root / "dataset" / "file")
    original = storage_management.inspect_path
    def inspect(path, **kwargs):
        if path == storage_root / "dataset":
            raise PermissionError("no access")
        return original(path, **kwargs)
    monkeypatch.setattr(storage_management, "inspect_path", inspect)
    summary = scan(client)["summary"]
    assert summary["unscanned_shared_count"] == 1
    assert summary["shared_directories"][0]["error"] == "no access"


def test_backup_policy_preview_and_execution_revalidate_retention(client, storage_root):
    old = write(storage_root / "platform/backups/old.db", days=90)
    newest = write(storage_root / "platform/backups/new.db", days=40)
    current = write(storage_root / "platform/backups/current.db")
    assert not any(row["reclaimable"] for row in scan(client)["items"])
    response = client.put("/api/storage/maintenance-policy", json={
        "backup_cleanup": "manual", "backup_keep_last": 2, "backup_min_age_days": 30})
    assert response.status_code == 200
    snapshot = scan(client)
    candidates = [row for row in snapshot["items"] if row["reclaimable"]]
    assert [row["path"] for row in candidates] == [str(old)]
    assert candidates[0]["project_id"] is None
    plan = client.post("/api/storage/cleanup-plans", json={"scan_id": snapshot["id"],
        "item_ids": [candidates[0]["id"]]}).json()
    assert plan["summary"]["kind"] == "data_cleanup"
    client.put("/api/storage/maintenance-policy", json={"backup_cleanup": "retain"})
    execute = client.post(f"/api/storage/cleanup-plans/{plan['id']}/execute",
                         json={"confirmation": plan["confirmation_phrase"]})
    assert execute.status_code == 202
    result = client.get(f"/api/storage/cleanup-plans/{plan['id']}").json()
    assert result["items"][0]["status"] == "skipped" and old.exists()
    client.put("/api/storage/maintenance-policy", json={
        "backup_cleanup": "manual", "backup_keep_last": 2, "backup_min_age_days": 30})
    snapshot = scan(client)
    plan = client.post("/api/storage/cleanup-plans", json={"scan_id": snapshot["id"]}).json()
    client.post(f"/api/storage/cleanup-plans/{plan['id']}/execute", json={"confirmation": plan["confirmation_phrase"]})
    result = client.get(f"/api/storage/cleanup-plans/{plan['id']}").json()
    assert result["status"] == "succeeded"
    assert result["summary"]["actual_reclaimed_bytes"] == 5
    assert not old.exists() and newest.exists() and current.exists()


def test_backup_references_and_live_database_are_protected(client, storage_root, monkeypatch):
    old = write(storage_root / "platform/backups/old.db", days=90)
    write(storage_root / "platform/backups/new.db")
    client.put("/api/storage/maintenance-policy", json={"backup_cleanup": "manual", "backup_keep_last": 1})
    with SessionLocal() as session:
        p = Project(name="reader", target_model_name="m")
        session.add(p)
        session.flush()
        reader = Task(project_id=p.id, title="paused reader", kind="data", observed_state="paused",
                      payload={"input": old.as_uri()})
        session.add(reader)
        session.commit()
    row = next(row for row in scan(client)["items"] if row["path"] == str(old))
    assert not row["reclaimable"] and "引用" in row["reason"]
    with SessionLocal() as session:
        session.get(Task, reader.id).observed_state = "succeeded"
        session.commit()
    monkeypatch.setattr(get_settings(), "database_url", "sqlite:///" + str(old))
    row = next(row for row in scan(client)["items"] if row["path"] == str(old))
    assert not row["reclaimable"] and "控制面数据库" in row["reason"]


def test_failed_upload_removes_partial_staging(client, storage_root):
    from llm_platform.services.artifacts import artifact_storage
    class BrokenStream(io.BytesIO):
        def read(self, n=-1):
            if self.tell():
                raise OSError("upload interrupted")
            return super().read(3)
    with SessionLocal() as session:
        workspace = storage_root / "projects/upload"
        workspace.mkdir(parents=True)
        p = Project(name="upload", target_model_name="m", workspace_uri=str(workspace))
        session.add(p)
        session.flush()
        with pytest.raises(OSError, match="upload interrupted"):
            artifact_storage.put_stream(session, project_id=p.id, kind="dataset_snapshot",
                source=BrokenStream(b"123456"), filename="data.bin")
    assert list((storage_root / "dataset/objects/.staging").iterdir()) == []


def test_slow_maintenance_does_not_block_health_requests(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from fastapi.testclient import TestClient
    from llm_platform import legacy as main

    entered, release, answered = Event(), Event(), Event()
    def slow_reconciliation(session):
        entered.set()
        assert release.wait(10), "test must release background maintenance"
    monkeypatch.setattr(main, "reap_expired_leases", slow_reconciliation)
    def request_health():
        with TestClient(main.app) as local_client:
            response = local_client.get("/api/health")
            answered.set()
            release.wait(10)
            return response
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(request_health)
        try:
            assert entered.wait(5)
            assert answered.wait(3), "maintenance must not block the HTTP event loop"
        finally:
            release.set()
        assert result.result(timeout=10).status_code == 200
