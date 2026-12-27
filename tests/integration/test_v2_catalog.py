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
