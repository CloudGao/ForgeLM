"""One serialized, private DuckLake CLI for the opt-in v2 catalog.

Only static SQL templates cross this boundary. User SQL stays on the viewer worker.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import subprocess
import threading
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException

from ..config import get_settings

ROOT = Path(__file__).resolve().parents[4]
CLI = ROOT / "vendor/ducklake/runtime/duckdb"
SCHEMA = ROOT / "lake/schema.sql"
log = logging.getLogger(__name__)


def _text(value: str) -> str:
    # No raw user-controlled characters (including newlines or CLI dot commands).
    return "decode(from_hex('" + value.encode().hex() + "'))"


def _json(value) -> str:
    return _text(json.dumps(value, ensure_ascii=False, allow_nan=False)) + "::JSON"


def _path(path: Path) -> str:
    path = path.resolve()
    if os.name == "nt":
        if len(path.drive) != 2:
            raise ValueError("DuckLake requires a local drive")
        return "/mnt/" + path.drive[0].lower() + path.as_posix()[2:]
    return str(path)


class Lake:
    def __init__(self):
        self.lock = threading.RLock()
        self.process = None
        self.directory = None

    def close(self):
        with self.lock:
            process, self.process = self.process, None
            if process is not None:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                process.stdout.close()

    def _exchange(self, sql):
        marker = uuid4().hex
        process = self.process
        process.stdin.write(sql + "\nSELECT '" + marker + "';\n")
        process.stdin.flush()
        result = []
        while True:
            line = self.lines.get(timeout=120)
            if line is None:
                raise RuntimeError("DuckLake host exited")
            if line == marker:
                return result
            result.append(line)

    def _start(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / "forge-v2.db").exists() and any(directory.iterdir()):
            raise ValueError("Expected an empty, dedicated DuckLake directory")
        cmd = [
            "stdbuf",
            "-oL",
            _path(CLI),
            "-init",
            "/dev/null",
            "-batch",
            "-bail",
            "-noheader",
            "-list",
        ]
        if os.name == "nt":
            cmd = ["wsl.exe", "-d", get_settings().ducklake_distro, "--", *cmd]
        self.process = subprocess.Popen(
            cmd,
            cwd=directory,
            text=True,
            encoding="utf-8",
            bufsize=1,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.directory = directory
        self.lines = queue.Queue()

        def drain(stream, lines):
            try:
                for line in stream:
                    lines.put(line.rstrip("\r\n"))
            finally:
                lines.put(None)

        threading.Thread(target=drain, args=(self.process.stdout, self.lines), daemon=True).start()
        self._exchange(
            "LOAD ducklake; ATTACH 'ducklake:forge-v2.db' AS lake (DATA_PATH 'objects');"
        )
        tables = self._exchange(
            "SELECT table_name FROM duckdb_tables() WHERE database_name='lake';"
        )
        if not tables:
            self._exchange("BEGIN;\n" + SCHEMA.read_text(encoding="utf-8-sig") + "\nCOMMIT;")
        elif not {"datasets", "dataset_versions", "experiments"}.issubset(tables):
            raise ValueError("Unexpected DuckLake catalog")

    def query(self, sql):
        with self.lock:
            try:
                directory = Path(get_settings().ducklake_root).resolve()
                if not get_settings().ducklake_root:
                    raise ValueError("Missing DuckLake configuration")
                if (
                    not self.process
                    or self.process.poll() is not None
                    or directory != self.directory
                ):
                    self.close()
                    self._start(directory)
                return self._exchange(sql)
            except Exception as exc:
                self.close()
                log.exception("DuckLake operation failed")
                raise ValueError("DuckLake unavailable or transaction failed") from exc


lake = Lake()


def _lookup(version_id):
    rows = lake.query(f"""
        SELECT hex(to_json(struct_pack(dataset_id := dataset_id, version := version,
            digest := digest, preview := params->'preview', count_rows := row_count,
            manifest_digest := params->>'manifest_digest', producer := producer_id, status := state))::VARCHAR)
        FROM lake.dataset_versions WHERE id={_text(version_id)};
    """)
    if len(rows) > 1:
        raise ValueError("Duplicate DuckLake version")
    return json.loads(bytes.fromhex(rows[0])) if rows else None


def read_version(version):
    marker = (version.source_snapshot or {}).get("ducklake_v2")
    if not isinstance(marker, dict) or not marker.get("digest"):
        return None
    try:
        row = _lookup(version.id)
    except ValueError as exc:
        raise HTTPException(503, "DuckLake unavailable") from exc
    if not row or (row["dataset_id"], row["version"], row["digest"], row["status"]) != (
        version.dataset_id,
        version.version,
        marker["digest"],
        "ready",
    ):
        raise HTTPException(409, "DuckLake dataset version mismatch")
    return row


def publish(session, dataset, version, artifact, task, attempt):
    from .artifacts import artifact_storage

    if not task.payload.get("ducklake_import") or task.adapter_id != "builtin.data-import":
        return
    if dataset.source_type != "local":
        return
    path = artifact_storage.managed_payload_path(session, artifact, dataset.project_id)
    if path is None or artifact.kind != "dataset_snapshot":
        raise ValueError("DuckLake import requires a managed snapshot")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != artifact.content_hash:
        raise ValueError("Dataset snapshot digest mismatch")
    did, vid, eid = map(_text, [dataset.id, version.id, attempt.id])
    params = {
        "preview": version.sample_preview,
        "modality": version.modality,
        "tier": version.tier,
        "parser": version.parser_id,
    }
    inputs = [("snapshot", "dataset.tar.gz", path)]
    if version.record_manifest_artifact_id:
        from ..models import Artifact

        manifest = session.get(Artifact, version.record_manifest_artifact_id)
        if manifest is None or manifest.kind != "dataset_record_manifest":
            raise ValueError("Invalid record manifest")
        manifest_path = artifact_storage.managed_payload_path(session, manifest, dataset.project_id)
        if not manifest_path:
            raise ValueError("Missing managed record manifest")
        with manifest_path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest.content_hash:
                raise ValueError("Record manifest digest mismatch")
        params["manifest_digest"] = manifest.content_hash
        inputs.append(("record_manifest", "records.jsonl.gz", manifest_path))
    parts = ", ".join(
        f"{{'role':'{role}','path':'{name}','ordinal':{index},"
        f"'payload':ducklake_file_import('lake',{_text(_path(source))})}}"
        for index, (role, name, source) in enumerate(inputs)
    )
    with lake.lock:
        existing = _lookup(version.id)
        if existing:
            if (
                existing["dataset_id"],
                existing["digest"],
                existing["version"],
                existing["manifest_digest"],
            ) != (dataset.id, digest, version.version, params.get("manifest_digest")):
                raise ValueError("Conflicting immutable dataset version")
        else:
            lake.query(f"""
            BEGIN;
            INSERT INTO lake.datasets
            SELECT {did},{_text(dataset.name)},NULL,NULL,NULL,false,now()
            WHERE NOT EXISTS (SELECT 1 FROM lake.datasets WHERE id={did});
            INSERT INTO lake.dataset_versions
                (id,dataset_id,version,kind,scope,state,schema_spec,row_count,
                 token_count,sources,params,files,digest,producer_id,created_at)
            VALUES ({vid},{did},{int(version.version)},'raw','global','ready',
                    {_json(version.data_schema or {})},{int(version.record_count or version.document_count or 0)},
                    {int(version.token_estimate or 0)},[],{_json(params)},
                    [{parts}],
                    {_text(digest)},{eid},now());
            UPDATE lake.datasets SET default_version_id={vid}, name={_text(dataset.name)}
            WHERE id={did} AND {int(version.version)}=(
                SELECT max(version) FROM lake.dataset_versions WHERE dataset_id={did});
            INSERT INTO lake.experiments
                (id,kind,project_id,task_id,attempt_id,outcome,inputs,outputs,parameters,
                 environment,snapshots,summary,reports,identity,created_at)
            VALUES ({eid},'data_import',{_text(dataset.project_id)},{_text(task.id)},{eid},
                'success',[],[{{'family':'D','version_id':{vid},'role':'dataset','ordinal':0,
                'original_ref':NULL,'missing':false}}],'{{}}','{{}}',[],'{{}}',[],{eid},now());
            COMMIT;
            """)
    version.source_snapshot = {**(version.source_snapshot or {}), "ducklake_v2": {"digest": digest}}


def ensure_viewer_cache(session, dataset, version, snapshot):
    """Materialize missing registered cache files before scheduling the existing viewer."""
    from ..models import Artifact
    from .artifacts import artifact_storage
    from .storage_relocation import guard_writes

    row = read_version(version)
    if row is None:
        return
    if row["digest"] != snapshot.content_hash:
        raise HTTPException(409, "Snapshot identity mismatch")
    artifacts = [snapshot]
    if version.record_manifest_artifact_id:
        artifacts.append(session.get(Artifact, version.record_manifest_artifact_id))
    for index, artifact in enumerate(artifacts, 1):
        if not artifact or (index == 2 and row["manifest_digest"] != artifact.content_hash):
            raise HTTPException(409, "Missing cache registration")
        path = artifact_storage.managed_payload_path(
            session, artifact, dataset.project_id, allow_missing=True
        )
        if path is None:
            raise HTTPException(409, "No valid cache destination")
        if path.is_file():
            continue
        guard_writes(session)
        temp = path.with_name(f".{uuid4().hex}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with temp.open("xb") as output:
                for offset in range(0, artifact.size_bytes, 1024 * 1024):
                    length = min(1024 * 1024, artifact.size_bytes - offset)
                    chunks = lake.query(f"""
                        SELECT hex(ducklake_file_read_range(
                            'lake',files[{index}].payload,{offset},{length}))
                        FROM lake.dataset_versions WHERE id={_text(version.id)};
                    """)
                    if len(chunks) != 1 or len(chunks[0]) != length * 2:
                        raise ValueError("Incomplete lake object")
                    data = bytes.fromhex(chunks[0])
                    output.write(data)
                    digest.update(data)
            if digest.hexdigest() != artifact.content_hash:
                raise ValueError("Lake object digest mismatch")
            temp.replace(path)
        except (ValueError, OSError) as exc:
            raise HTTPException(503, "DuckLake cache restoration failed") from exc
        finally:
            temp.unlink(missing_ok=True)
