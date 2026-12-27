"""Isolated API + real Worker + native DuckLake, opt in with FORGE_TEST_LAKE=1."""

import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from test_api_worker_process import _free_port, _stop

ROOT = Path(__file__).resolve().parents[2]


def wait(client, task_id):
    for _ in range(400):
        task = client.get("/api/tasks/" + task_id).raise_for_status().json()
        if task["observed_state"] in {"succeeded", "failed", "cancelled", "lost"}:
            assert task["observed_state"] == "succeeded", task.get("error")
            return task["result"]
        time.sleep(0.1)
    pytest.fail("task timed out")


@pytest.mark.skipif(os.getenv("FORGE_TEST_LAKE") != "1", reason="requires native managed DuckLake")
def test_dataset_lake(tmp_path):
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    db = tmp_path / "platform.db"
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in ("apps/api", "apps/worker", "packages")),
        LLM_PLATFORM_DATABASE_URL="sqlite:///" + db.as_posix(),
        LLM_PLATFORM_STORAGE_ROOT=str(tmp_path / "storage"),
        LLM_PLATFORM_DUCKLAKE_ROOT=str(tmp_path / "lake"),
        LLM_PLATFORM_WORKER_WORKSPACE_ROOT=str(tmp_path / "worker"),
    )
    api = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "llm_platform.legacy:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=ROOT,
        env=env,
    )
    worker = None
    try:
        with httpx.Client(base_url=url, timeout=30, trust_env=False) as client:
            for _ in range(120):
                try:
                    if client.get("/api/health").is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.15)
            else:
                pytest.fail("API did not start")
            worker = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "llm_platform_worker.main",
                    "--api-url",
                    url,
                    "--name",
                    "lake-test",
                    "--poll-seconds",
                    "0.1",
                ],
                cwd=ROOT,
                env=env,
            )
            source = tmp_path / "source.jsonl"
            source.write_text('{"text":"湖仓第一条"}\n{"text":"second row"}\n', encoding="utf-8")
            data = (
                client.post(
                    "/api/catalog/datasets",
                    json={
                        "name": "alpha's dataset",
                        "source_type": "local",
                        "source_uri": str(source),
                        "source_config": {"copy_mode": "managed"},
                        "license": "MIT",
                        "language": "zh",
                        "initial_version": {"tier": "bronze"},
                        "start_import": True,
                        "adapter_id": "builtin.data-import",
                        "resource_request": {"gpus": 0},
                    },
                )
                .raise_for_status()
                .json()
            )
            version = data["current_version"]
            wait(client, version["task_id"])
            vid = version["id"]
            source.unlink()
            with sqlite3.connect(db) as conn:
                conn.execute("UPDATE dataset_versions SET sample_preview='[]' WHERE id=?", (vid,))
                conn.execute(
                    "UPDATE dataset_analysis_revisions SET sample_preview='[]' WHERE dataset_version_id=?",
                    (vid,),
                )
            view = (
                client.get("/api/datasets/" + data["id"])
                .raise_for_status()
                .json()["current_version"]
            )
            assert view["storage_backend"] == "ducklake"
            assert "湖仓第一条" in str(view["sample_preview"])
            bindings = []
            for name in ("alpha", "beta"):
                project = (
                    client.post(
                        "/api/projects",
                        json={
                            "name": name,
                            "target_model_name": "Test",
                            "project_type": "pretrain",
                            "workspace_uri": str(tmp_path / name),
                        },
                    )
                    .raise_for_status()
                    .json()
                )
                route = "/api/projects/" + project["id"] + "/data-bindings"
                body = {"asset_type": "dataset_version", "asset_version_id": vid}
                assert client.post(route, json=body).status_code == 201
                assert client.post(route, json=body).status_code == 409
                binding = client.get(route).json()[0]
                assert binding["asset_version_id"] == vid
                assert binding["asset"]["asset"]["sample_preview"] == view["sample_preview"]
                project_route = "/api/projects/" + project["id"] + "/datasets"
                bound = client.get(project_route).json()[0]
                assert bound["binding_scope"] == "bound"
                assert bound["current_version"]["id"] == vid
                bindings.append((route, binding["id"], project_route))
            import duckdb

            replacement = tmp_path / "replacement"
            replacement.mkdir()
            for index, split in enumerate(("train", "train", "dev")):
                with duckdb.connect() as conn:
                    conn.execute(
                        f"COPY (SELECT 'new version {index}' AS text) TO ? (FORMAT PARQUET)",
                        [str(replacement / f"{split}-{index}.parquet")],
                    )
            changed = (
                client.patch(
                    "/api/datasets/" + data["id"],
                    json={"source_uri": str(replacement), "resource_request": {"gpus": 0}},
                )
                .raise_for_status()
                .json()["current_version"]
            )
            wait(client, changed["task_id"])
            assert changed["id"] != vid
            current = client.get("/api/datasets/" + data["id"]).json()["current_version"]
            assert current["storage_backend"] == "ducklake"
            assert "new version" in str(current["sample_preview"])
            for folder in (replacement, tmp_path / "storage/dataset/objects/external/imports" / changed["id"]):
                parts = list(folder.rglob("*.parquet"))
                assert len(parts) == 3
                for path in parts:
                    path.unlink()
            parquet = client.post(
                f"/api/catalog/dataset-versions/{changed['id']}/viewer/query",
                json={"sql": "SELECT text FROM dataset ORDER BY text"},
            ).raise_for_status().json()
            scanned = wait(client, parquet["id"])
            assert scanned["read_mode"] == "ducklake_file_path"
            assert scanned["rows"] == [["new version 0"], ["new version 1"]]
            validation = client.post(
                f"/api/catalog/dataset-versions/{changed['id']}/viewer/query",
                json={"sql": "SELECT text FROM dataset", "split": "validation"},
            ).raise_for_status().json()
            subset = wait(client, validation["id"])
            assert subset["rows"] == [["new version 2"]]
            assert subset["files"] == ["dev-2.parquet"]
            assert subset["splits"] == ["train", "validation"]
            dataset_url = "/api/datasets/" + data["id"]
            original_url = "/api/dataset-versions/" + vid
            for url in (dataset_url, original_url):
                blocked = client.delete(url)
                assert blocked.status_code == 409
                assert "alpha" in blocked.json()["detail"]["message"]
            assert len(client.get(dataset_url).json()["versions"]) == 2
            for route, binding_id, project_route in bindings:
                visible = client.get(project_route).json()[0]
                assert visible["current_version_id"] == vid
                assert [v["id"] for v in visible["versions"]] == [vid]
                pinned = visible["current_version"]
                assert pinned["id"] == vid and pinned["sample_preview"] == view["sample_preview"]
                assert client.delete(route + "/" + binding_id).is_success
                assert client.get(project_route).json() == []
            assert (
                client.get("/api/catalog/datasets").json()[0]["current_version"]["id"]
                == changed["id"]
            )
            with sqlite3.connect(db) as conn:
                hashes = conn.execute(
                    "SELECT content_hash FROM artifacts WHERE id IN (?, ?)",
                    (view["artifact_id"], view["record_manifest_artifact_id"]),
                ).fetchall()
            caches = [
                p
                for (digest,) in hashes
                for p in (tmp_path / "storage").rglob("*")
                if p.parent.name == digest and p.is_file() and p.name != "manifest.json"
            ]
            caches += list((tmp_path / "storage/dataset/objects/external/imports" / vid).rglob("*.jsonl"))
            assert len(caches) == 2, caches
            for path in caches:
                path.unlink()
            query = client.post(
                f"/api/catalog/dataset-versions/{vid}/viewer/query",
                json={"sql": "SELECT text FROM dataset", "limit": 1},
            )
            assert query.status_code == 202, query.text
            result = wait(client, query.json()["id"])
            assert result["read_mode"] == "ducklake_file_path"
            assert not any(p.exists() for p in caches)
            assert result["total_rows"] == 2 and len(result["rows"]) == 1
            deleted = client.delete("/api/dataset-versions/" + changed["id"])
            assert deleted.status_code == 204, deleted.text
            restored = client.get(dataset_url).raise_for_status().json()
            assert restored["current_version_id"] == vid
            assert restored["source_uri"] == str(source)
            assert len(restored["versions"]) == 1
            assert client.delete(original_url).status_code == 409
            next_url = "/api/catalog/datasets/" + data["id"] + "/versions"
            assert client.post(next_url, json={"tier": "gold"}).status_code == 201
            assert client.get(dataset_url).json()["current_version"]["version"] == 3
            assert client.delete(dataset_url).status_code == 204
            assert client.get(dataset_url).status_code == 404
            assert client.get("/api/tasks/" + query.json()["id"]).is_success
            assert client.get("/api/catalog/datasets").json() == []
    finally:
        if worker:
            _stop(worker)
        _stop(api)
