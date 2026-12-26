import hashlib
import os
from types import SimpleNamespace as Record

import pytest
from fastapi import HTTPException
from llm_platform.config import get_settings
from llm_platform.services.artifacts import artifact_storage
from llm_platform.services.dataset_lake import lake, publish, read_version


@pytest.mark.skipif(os.getenv("FORGE_TEST_LAKE") != "1", reason="requires managed DuckLake")
def test_restart_retry_conflict_and_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "湖目录 with spaces"))
    archive = tmp_path / "snapshot.bin"
    archive.write_bytes(b"frozen")
    monkeypatch.setattr(artifact_storage, "managed_payload_path", lambda *args: archive)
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
        source_snapshot={},
        record_count=1,
        token_estimate=2,
    )
    artifact = Record(kind="dataset_snapshot", content_hash=hashlib.sha256(b"frozen").hexdigest())
    task = Record(id="t", adapter_id="builtin.data-import", payload={"ducklake_import": True})
    args = (None, dataset, version, artifact, task, Record(id="a"))
    try:
        publish(*args)
        lake.close()
        publish(*args)
        assert read_version(version)["preview"] == version.sample_preview
        assert lake.query("SELECT count(*) FROM lake.dataset_versions;") == ["1"]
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
