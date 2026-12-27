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
