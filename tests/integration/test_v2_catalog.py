import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from llm_platform.config import get_settings
from llm_platform.services.dataset_lake import lake
from llm_platform.v2.app import create_app

pytestmark = pytest.mark.skipif(
    os.getenv("FORGE_TEST_LAKE") != "1", reason="native DuckLake required"
)


def test_catalog_is_lake_owned(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    with TestClient(create_app()) as api:
        lake.query("""
          INSERT INTO lake.datasets VALUES ('d','demo',NULL,NULL,'b',false,now());
          INSERT INTO lake.dataset_versions(id,dataset_id,version,kind,scope,state,schema_spec,sources,params,created_at)
          VALUES ('a','d',1,'raw','global','ready','{}',[],'{}',now()),
                 ('b','d',2,'raw','global','ready','{}',[],'{}',now());
        """)
        pid = api.post(
            "/api/projects", json={"name": "demo", "workspace_uri": "local://demo"}
        ).json()["id"]
        url = f"/api/projects/{pid}/bindings"
        binding = {"family": "D", "version_id": "a", "purpose": "train"}
        key = api.post(url, json=binding).json()["id"]
        assert api.get(url).json()[0]["version_id"] == "a"
        assert api.delete("/api/datasets/d").status_code == 409
        assert api.delete("/api/dataset-versions/b").status_code == 200
        assert api.get("/api/catalog/D").json()["items"][0]["default_version_id"] == "a"
        assert api.delete("/api/dataset-versions/a").status_code == 409
        assert api.delete(url + "/" + key).status_code == 200
        lake.close()
        assert api.get("/api/catalog/D/a").json()["id"] == "a"
        with ThreadPoolExecutor(2) as pool:
            delete = pool.submit(api.delete, "/api/datasets/d")
            bind = pool.submit(api.post, url, json=binding)
            assert (delete.result().status_code, bind.result().status_code) in [
                (200, 404),
                (409, 200),
            ]
        assert bool(api.get(url).json()) == bool(api.get("/api/catalog/D").json()["items"])


def wait(api, submit):
    import time

    assert submit.status_code == 202, submit.text
    for _ in range(150):
        row = api.get("/api/tasks/" + submit.json()["task_id"]).json()
        if row["observed"] in ("failed", "succeeded"):
            assert row["observed"] == "succeeded", row["error"]
            return row["result"]
        time.sleep(0.1)
    raise AssertionError(row)


def test_native_worker(tmp_path, monkeypatch):
    import duckdb
    from llm_platform.v2 import runtime

    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    files = []
    with duckdb.connect() as db:
        for i in range(2):
            path = tmp_path / f"train-{i}.parquet"
            db.execute(
                f"copy (select i+{6 * i} as id from range(6) t(i)) to '{path.as_posix()}' (format parquet)"
            )
            files.append(("files", (path.name, path.read_bytes())))
    ack = runtime.acknowledge
    calls = []

    def interrupt(db, task, fact):
        calls.append(fact["id"])
        if len(calls) == 1:
            raise RuntimeError("Simulated interruption after lake commit")
        ack(db, task, fact)

    monkeypatch.setattr(runtime, "acknowledge", interrupt)
    with TestClient(create_app()) as api:
        result = wait(
            api, api.post("/api/imports", data={"family": "D", "name": "demo"}, files=files)
        )
        assert calls == [result["experiment_id"]] * 2
        key = result["outputs"][0]["version_id"]
        v = api.get("/api/catalog/D/" + key).json()
        assert v["row_count"] == 12 and len(v["files"]) == 2
        assert lake.query(
            "SELECT count(*) FROM lake.dataset_files WHERE ducklake_file_verify('lake',payload);"
        ) == ["2"]
        preview = wait(
            api,
            api.post(
                f"/api/dataset-versions/{key}/preview",
                json={"sql": "select * from dataset order by id", "split": "train"},
            ),
        )
        assert preview["rows"] == [[i] for i in range(12)]
        assert len(api.get("/api/experiments").json()) == 1
        for family in ("M", "C"):
            rv = wait(
                api,
                api.post(
                    "/api/imports",
                    data={"family": family, "name": "demo"},
                    files={"files": ("example.bin", b"123")},
                ),
            )
            assert (
                len(
                    api.get("/api/catalog/" + family + "/" + rv["outputs"][0]["version_id"]).json()[
                        "files"
                    ]
                )
                == 1
            )
        with api.app.state.control.transaction(write=False) as db:
            assert (
                db.execute("SELECT count(*) FROM attempts WHERE state='succeeded'").fetchone()[0]
                == 4
            )
            assert not db.execute("SELECT 1 FROM leases WHERE state='active'").fetchone()


def workflow(api, pid, nodes):
    import time

    def post(url, data):
        r = api.post("/api/" + url, json=data)
        assert r.is_success, r.text
        return r.json()

    key = post("definitions", {"kind": "workflow", "project_id": pid, "name": "test"})["id"]
    rid = post(f"definitions/{key}/revisions", {"spec": {"nodes": nodes}})["id"]
    instance = post("instances", {"name": "test", "project_id": pid, "revision_id": rid})["id"]
    run = post(f"instances/{instance}/runs", {})["run_id"]
    for _ in range(250):
        result = api.get("/api/runs/" + run).json()
        if result["run"]["state"] in ("failed", "succeeded"):
            assert result["run"]["state"] == "succeeded", result["tasks"]
            return result
        time.sleep(0.1)
    raise AssertionError(result)


def test_workflow(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    with TestClient(create_app()) as api:
        pid = api.post(
            "/api/projects", json={"name": "demo", "workspace_uri": "local://demo"}
        ).json()["id"]
        result = wait(
            api,
            api.post(
                "/api/imports",
                data={"family": "D", "name": "demo"},
                files={"files": ("a.jsonl", b'{"text":" a "}\n{"text":"a"}\n{"text":"b"}\n')},
            ),
        )
        version = result["outputs"][0]["version_id"]
        url = f"/api/projects/{pid}/bindings"
        assert api.post(
            url, json={"family": "D", "version_id": version, "purpose": "clean"}
        ).is_success
        graph = [
            dict(
                key="clean",
                kind="clean",
                inputs=[dict(family="D", version_id=version, role="source")],
                parameters={"rules": [{"op": "trim", "column": "text"}, {"op": "deduplicate"}]},
            ),
            dict(
                key="view",
                kind="view",
                inputs=[dict(family="D", node="clean", role="source")],
                parameters={"seq_len": 32},
            ),
            dict(
                key="mix",
                kind="mixture",
                inputs=[dict(family="D", node=k, role="source") for k in ("view", "clean")],
                parameters={"seed": 5, "weights": [1, 2]},
            ),
        ]
        run = workflow(api, pid, graph)
        outputs = json.loads(run["run"]["summary"])

        def version_for(k):
            return api.get("/api/catalog/D/" + outputs[k][0]["version_id"]).json()

        clean = version_for("clean")
        view = version_for("view")
        mix = version_for("mix")
        assert clean["row_count"] == 2
        assert view["files"][0]["file_version"] == clean["files"][0]["file_version"]
        assert mix["files"] == [] and [s["weight"] for s in mix["sources"]] == [1, 2]
        assert api.delete("/api/datasets/" + view["dataset_id"]).status_code == 409
