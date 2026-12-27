"""Compare the bootstrap DDL to the reviewed domain dictionary, not the ORM."""

import os
import re
from pathlib import Path

import pytest
from llm_platform.config import get_settings
from llm_platform.services import dataset_lake as owner

ROOT = Path(__file__).resolve().parents[2]


def _expected_schema():
    design = (ROOT / "docs/changes/2026-12-26-ducklake-assets.md").read_text(encoding="utf-8")
    section = design.split("## 3. DuckLake")[1].split("### 3.1")[0]
    aliases = dict(re.findall(r"^\| (Member|Ref|Snap) \| (.*?) \|", design, re.M))
    expected = {}
    for table, columns in re.findall(r"^\| `(\w+)` \| (.*?) \|", section, re.M):
        expected[table] = {}
        for column in columns.split(", "):
            name, kind = column.split()
            nullable = kind.endswith("?")
            kind = kind.rstrip("?")
            if kind.removesuffix("[]") in aliases:
                kind = "STRUCT(" + aliases[kind[:-2]].replace("?", "") + ")[]"
            expected[table][name] = kind + ("" if nullable else " NOT NULL")
    return expected


def test_reader_matches_ducklake_build_source():
    import duckdb

    vendor = (ROOT / "vendor/ducklake/README.md").read_text(encoding="utf-8")
    pin = re.search(r"duckdb/duckdb at ([a-f0-9]{40})", vendor)
    assert pin
    with duckdb.connect() as db:
        version, source, _ = db.execute("PRAGMA version").fetchone()
    assert version == "v2.0.0"
    assert source == pin[1][:10]


def test_asset_schema_matches_domain_dictionary():
    expected = _expected_schema()
    ddl = (ROOT / "lake/schema.sql").read_text(encoding="utf-8")
    actual = {
        name: dict(re.findall(r'^    "(\w+)" (.*?)(?:,)?$', body, re.M))
        for name, body in re.findall(r"CREATE TABLE lake\.(\w+) \((.*?)\n\);", ddl, re.S)
    }
    assert len(expected) == 11
    assert actual == expected
    assert {
        (t, c, typ) for t, cols in actual.items() for c, typ in cols.items() if "FILE" in typ
    } == {
        (t + "_files", "payload", "FILE NOT NULL")
        for t in ("dataset", "model", "code", "experiment")
    }


@pytest.mark.skipif(os.getenv("FORGE_TEST_LAKE") != "1", reason="requires managed DuckLake")
@pytest.mark.parametrize("legacy_dataset,collision", [(True, False), (False, False), (True, True)])
def test_upgrade_all_file_roles(tmp_path, monkeypatch, legacy_dataset, collision):
    lake = owner.Lake()
    root = tmp_path / "old"
    monkeypatch.setattr(get_settings(), "ducklake_root", str(root))
    with monkeypatch.context() as legacy:
        legacy.setattr(owner, "SCHEMA", ROOT / "tests/fixtures/v2_lake_8.sql")
        lake.query("SELECT 1;")
    (root / "input").write_bytes(b"shared")
    (root / "other").write_bytes(b"second")
    extra = "same" if collision else "extra"
    try:
        lake.query(f"""
            BEGIN;
            INSERT INTO lake.datasets VALUES ('d','demo',NULL,NULL,'v',false,now());
            INSERT INTO lake.dataset_versions
                (id,dataset_id,version,kind,scope,state,schema_spec,sources,params,created_at)
            VALUES ('v','d',1,'raw','global','ready','{{}}',[],'{{}}',now());
            INSERT INTO lake.dataset_files VALUES
                ('f','v','source','a.bin',0,'default',NULL,ducklake_file_import('lake',{owner._text((root / 'input').as_posix())}));
            INSERT INTO lake.models VALUES ('m','model',NULL,NULL,'mv',false,now());
            INSERT INTO lake.model_versions
              (id,model_id,version,kind,scope,state,parent_ids,capabilities,config,
               weights,files,tokenizer,optimizer,scheduler,rng,is_best,is_candidate,is_official,created_at)
            SELECT 'mv','m',1,'weights','global','ready',[],[],'{{}}',
              [struct_pack(role := 'weight',path := 'b',ordinal := 7,payload := ducklake_file_import('lake',{owner._text((root / 'other').as_posix())})),
               struct_pack(role := 'weight',path := 'same',ordinal := 0,payload := payload)],
              [struct_pack(role := 'weight',path := '{extra}',ordinal := 0,payload := payload)],
              payload,payload,payload,payload,false,false,false,now() FROM lake.dataset_files;
            INSERT INTO lake.code_sources VALUES ('c','source',NULL,NULL,'cv',false,now());
            INSERT INTO lake.code_versions
                (id,source_id,version,kind,scope,state,package,dependency_lock,manifest,created_at)
            SELECT 'cv','c',1,'source','global','ready',payload,payload,'{{}}',now()
            FROM lake.dataset_files;
            INSERT INTO lake.experiments
                (id,kind,outcome,inputs,outputs,parameters,environment,snapshots,
                 summary,reports,identity,created_at)
            SELECT 'e','train','success',[],[],'{{}}','{{}}',[],'{{}}',
                [struct_pack(role := 'report',path := 'report.txt',ordinal := 0,payload := payload)],
                'train:1',now() FROM lake.dataset_files;
            COMMIT;
        """)
        before = lake.query("SELECT ducklake_file_version(payload)::VARCHAR FROM lake.dataset_files;")[0]
        if legacy_dataset:
            lake.query("""
                BEGIN;
                ALTER TABLE lake.dataset_versions ADD COLUMN relation_name VARCHAR;
                ALTER TABLE lake.dataset_versions ADD COLUMN files STRUCT(role VARCHAR,path VARCHAR,ordinal BIGINT,payload FILE)[];
                UPDATE lake.dataset_versions SET files=(SELECT [struct_pack(role := role,path := path,ordinal := ordinal,payload := payload)] FROM lake.dataset_files);
                DROP TABLE lake.dataset_files;
                COMMIT;
            """)
        lake.close()
        if collision:
            with pytest.raises(ValueError, match="transaction failed"):
                lake.query("SELECT 1;")
            with monkeypatch.context() as legacy:
                from llm_platform.services import lake_migration

                legacy.setattr(lake_migration, "migration_sql", lambda *args: None)
                assert lake.query("SELECT len(weights),len(files) FROM lake.model_versions;") == [
                    "2|1"
                ]
                assert lake.query("SELECT len(files) FROM lake.dataset_versions;") == ["1"]
            return
        for _ in range(2):
            catalog = {}
            for line in lake.query(
                "SELECT table_name,column_name,data_type,is_nullable "
                "FROM duckdb_columns() WHERE database_name='lake';"
            ):
                table, column, kind, nullable = line.split("|")
                kind = kind.replace('"', "").replace("TIMESTAMP WITH TIME ZONE", "TIMESTAMPTZ")
                catalog.setdefault(table, {})[column] = kind + (
                    " NOT NULL" if nullable == "false" else ""
                )
            assert catalog == _expected_schema()
            assert lake.query("SELECT path FROM lake.model_files ORDER BY ordinal;") == [
                "same",
                "b",
                "extra",
                "tokenizer",
                "optimizer",
                "scheduler",
                "rng",
            ]
            assert lake.query("SELECT role FROM lake.code_files ORDER BY ordinal;") == [
                "package",
                "dependency_lock",
            ]
            assert lake.query("SELECT path FROM lake.experiment_files;") == ["report.txt"]
            for domain in ("dataset", "model", "code", "experiment"):
                assert lake.query(
                    f"SELECT ducklake_file_version(payload)::VARCHAR FROM lake.{domain}_files WHERE ordinal=0;"
                ) == [before]
                assert lake.query(
                    f"SELECT bool_and(ducklake_file_verify('lake',payload)) FROM lake.{domain}_files;"
                ) == ["true"]
            assert lake.query(
                "SELECT decode(ducklake_file_read_range('lake',payload,0,6)) FROM lake.model_files WHERE ordinal=1;"
            ) == ["second"]
            lake.close()
    finally:
        lake.close()


@pytest.mark.skipif(os.getenv("FORGE_TEST_LAKE") != "1", reason="requires managed DuckLake")
def test_native_file_routes(client, tmp_path, monkeypatch):
    from io import BytesIO
    from zipfile import ZipFile

    from llm_platform.database import SessionLocal
    from llm_platform.models import (
        Artifact,
        CodeSource,
        CodeVersion,
        ModelWeightAsset,
        ModelWeightVersion,
    )

    owner.lake.close()
    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    (tmp_path / "workspace").mkdir()
    project = (
        client.post(
            "/api/projects",
            json={
                "name": "project",
                "target_model_name": "demo",
                "project_type": "pretrain",
                "workspace_uri": str(tmp_path / "workspace"),
            },
        )
        .raise_for_status()
        .json()
    )
    with SessionLocal() as db:
        models = [Artifact, CodeSource, CodeVersion, ModelWeightAsset, ModelWeightVersion]
        counts = [db.query(m).count() for m in models]
    try:
        blobs = [
            ("weights", ("a.bin", b"alpha")),
            ("weights", ("b.bin", b"beta")),
            ("configs", ("config.json", b"{}")),
            ("reports", ("summary.txt", b"report")),
        ]
        response = client.post("/api/model-weights/upload", data={"name": "weights"}, files=blobs)
        assert response.status_code == 201, response.text
        model = response.json()
        duplicate = client.post(
            "/api/model-weights/upload", data={"name": "bad"}, files=blobs[:1] * 2
        )
        assert duplicate.status_code == 422
        assert len(client.get("/api/model-weights").json()["items"]) == 1
        archive = BytesIO()
        with ZipFile(archive, "w") as package:
            package.writestr("run.py", "print(42)")
        url = f"/api/projects/{project['id']}/code-sources"
        files = {"file": ("source.zip", archive.getvalue())}
        files["dependency_lock"] = ("deps.lock", b"dependency")
        result = client.post(
            url + "/upload",
            files=files,
            data={"name": "demo", "entrypoints_json": '{"train":"run.py"}'},
        )
        assert result.status_code == 201, result.text
        source = result.json()
        version = (
            client.post(f"/api/code-sources/{source['id']}/versions/upload", files=files)
            .raise_for_status()
            .json()
        )
        assert version["version"] == 2 and version["entrypoints"] == {"train": "run.py"}
        owner.lake.close()
        assert client.get(url).json()[0]["current_version_id"] == version["id"]
        assert client.get(f"/api/model-weights/{model['id']}").json()["id"] == model["id"]
        for route, expected in [
            (f"model-versions/{model['id']}", ["a.bin", "b.bin", "config.json"]),
            (f"code-versions/{version['id']}", ["source.zip", "deps.lock"]),
            (f"experiments/{model['producer_id']}", ["summary.txt"]),
        ]:
            rows = client.get("/api/catalog/" + route + "/files").raise_for_status().json()
            assert [r["path"] for r in rows] == expected
            assert all(r["file_version"] for r in rows)
            if route.startswith("model-"):
                url = "/api/catalog/" + route + "/files/" + rows[0]["id"]
                assert client.get(url).content == b"alpha"
                assert client.get(url.replace(model["id"], "unknown")).status_code == 404
        assert owner.lake.query(
            "SELECT decode(ducklake_file_read_range('lake',payload,0,6)) FROM lake.experiment_files;"
        ) == ["report"]
        with SessionLocal() as db:
            assert [db.query(m).count() for m in models] == counts
    finally:
        owner.lake.close()
