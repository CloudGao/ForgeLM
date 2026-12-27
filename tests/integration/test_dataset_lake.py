import hashlib
import os
from types import SimpleNamespace as Record

import pytest
from fastapi import HTTPException
from llm_platform.config import get_settings
from llm_platform.services.dataset_lake import _text, delete_versions, lake, publish, read_version
from llm_platform_worker.adapters.data_import import DataImportAdapter


@pytest.mark.skipif(os.getenv("FORGE_TEST_LAKE") != "1", reason="requires managed DuckLake")
def test_restart_retry_conflict_and_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "湖目录 with spaces"))
    monkeypatch.setattr(get_settings(), "storage_root", str(tmp_path))
    archive = tmp_path / "dataset/objects/external/imports/v1/snapshot.bin"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"frozen")
    files = [dict(path=archive.name, size_bytes=6, sha256=hashlib.sha256(b"frozen").hexdigest())]
    dataset = Record(id="d1", source_type="local", project_id="global", name="x';\n.quit")
    version = Record(
        id="v1",
        dataset_id="d1",
        version=1,
        record_manifest_artifact_id=None,
        sample_preview=[{"text": "湖仓"}],
        tier="bronze",
        modality="text",
        parser_id="text",
        data_schema={},
        source_snapshot={"files": files},
        record_count=1,
        token_estimate=2,
    )
    artifact = Record(kind="dataset_snapshot", content_hash=DataImportAdapter._manifest_hash(files))
    task = Record(id="t", adapter_id="builtin.data-import", payload={"ducklake_import": True})
    args = (None, dataset, version, artifact, task, Record(id="a"))
    try:
        publish(*args)
        lake.close()
        publish(*args)
        assert read_version(version)["preview"] == version.sample_preview
        assert lake.query("SELECT count(*) FROM lake.dataset_versions;") == ["1"]
        assert lake.query("SELECT role,path,ordinal,split FROM lake.dataset_files;") == [
            "source|snapshot.bin|0|default"
        ]
        assert lake.query("SELECT outputs[1].version_id FROM lake.experiments;") == ["v1"]
        version.version = 2
        with pytest.raises(HTTPException) as mismatch:
            read_version(version)
        assert mismatch.value.status_code == 409
        with pytest.raises(ValueError, match="Conflicting"):
            publish(*args)
        archive.write_bytes(b"changed")
        with pytest.raises(ValueError, match="digest"):
            publish(*args)
        assert lake.query("SELECT count(*) FROM lake.experiments;") == ["1"]
        with pytest.raises(ValueError, match="transaction failed"):
            lake.query("BEGIN; DELETE FROM lake.dataset_versions; SELECT error('rollback');")
        assert lake.query("SELECT count(*) FROM lake.dataset_versions;") == ["1"]
    finally:
        lake.close()

@pytest.mark.skipif(os.getenv("FORGE_TEST_LAKE") != "1", reason="requires managed DuckLake")
@pytest.mark.parametrize("duplicate", [False, True])
def test_file_row_upgrade(tmp_path, monkeypatch, duplicate):
    root = tmp_path / "lake"
    monkeypatch.setattr(get_settings(), "ducklake_root", str(root))
    try:
        lake.query("SELECT 1;")
        (root / "sample").write_bytes(b"same")
        second = "dev-a.parquet" if duplicate else "train-b.parquet"
        lake.query(f"""
            BEGIN;
            DROP TABLE lake.dataset_files;
            ALTER TABLE lake.dataset_versions ADD COLUMN relation_name VARCHAR;
            ALTER TABLE lake.dataset_versions ADD COLUMN files STRUCT(role VARCHAR, path VARCHAR, ordinal BIGINT, payload FILE)[];
            INSERT INTO lake.dataset_versions
                (id,dataset_id,version,kind,scope,state,schema_spec,sources,params,created_at,row_count,files)
            SELECT 'v','d',1,'raw','global','ready','{{}}',[],'{{}}',now(),2, [
              struct_pack(role := 'source', path := 'dev-a.parquet', ordinal := 0, payload := ref),
              struct_pack(role := 'source', path := '{second}', ordinal := 1, payload := ref)]
            FROM (SELECT ducklake_file_import('lake',{_text((root / 'sample').as_posix())}) ref);
            COMMIT;
        """)
        before = lake.query("SELECT ducklake_file_version(files[1].payload)::VARCHAR FROM lake.dataset_versions;")
        lake.close()
        if duplicate:
            for _ in range(2):
                with pytest.raises(ValueError, match="transaction failed"):
                    lake.query("SELECT 1;")
            return
        for _ in range(2):
            assert lake.query("""
                SELECT split,ducklake_file_version(payload)::VARCHAR FROM lake.dataset_files
                WHERE dataset_version_id='v' ORDER BY ordinal;
            """) == [f"validation|{before[0]}", f"train|{before[0]}"]
            assert lake.query("SELECT id,row_count FROM lake.dataset_versions;") == ["v|2"]
            lake.close()
    finally:
        lake.close()


@pytest.mark.skipif(os.getenv("FORGE_TEST_LAKE") != "1", reason="requires managed DuckLake")
def test_delete_shared_file_and_derived_version(tmp_path, monkeypatch):
    root = tmp_path / "lake"
    monkeypatch.setattr(get_settings(), "ducklake_root", str(root))
    versions = [
        Record(id=f"v{i}", version=i, source_snapshot={"ducklake_v2": {"digest": "hash"}})
        for i in (1, 2)
    ]
    try:
        lake.query("SELECT 1;")
        (root / "data.bin").write_bytes(b"shared")
        sql = """
            BEGIN;
            INSERT INTO lake.datasets VALUES ('d','demo',NULL,NULL,'v2',false,now());
            INSERT INTO lake.dataset_versions
                (id,dataset_id,version,kind,scope,state,schema_spec,sources,params,digest,created_at)
            VALUES ('v1','d',1,'raw','global','ready','{}',[],'{}','hash',now()),
                   ('v2','d',2,'raw','global','ready','{}',
                    [{'dataset_version_id':'v1','ordinal':0,'weight':NULL,'selection':'{}'}],
                    '{}','hash',now());
            INSERT INTO lake.dataset_files VALUES
                ('a','v1','source','a.bin',0,'default',NULL,ducklake_file_import('lake',DATA_FILE));
            INSERT INTO lake.dataset_files SELECT 'b','v2',role,path,ordinal,split,row_count,payload
                FROM lake.dataset_files WHERE dataset_version_id='v1';
            COMMIT;
        """
        lake.query(sql.replace("DATA_FILE", _text((root / "data.bin").as_posix())))
        with pytest.raises(HTTPException) as blocked:
            delete_versions("d", versions, {"v1"}, whole=False)
        assert blocked.value.status_code == 409
        assert lake.query("SELECT count(*) FROM lake.dataset_files;") == ["2"]
        delete_versions("d", versions, {"v2"}, whole=False)
        lake.close()
        assert lake.query("SELECT default_version_id FROM lake.datasets;") == ["v1"]
        assert lake.query("SELECT decode(ducklake_file_read_range('lake',payload,0,6)) FROM lake.dataset_files;") == ["shared"]
        delete_versions("d", versions[:1], {"v1"}, whole=True)
        for table in ("datasets", "dataset_versions", "dataset_files"):
            assert lake.query(f"SELECT count(*) FROM lake.{table};") == ["0"]
        assert (root / "data.bin").read_bytes() == b"shared"
    finally:
        lake.close()
