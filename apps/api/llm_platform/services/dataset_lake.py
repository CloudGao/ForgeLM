"""Native lake host. Only internal SQL templates reach the catalog."""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import threading
from contextlib import contextmanager, suppress
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException

from ..config import get_settings
from .native_lake import NativeLake, library_path

ROOT = Path(__file__).resolve().parents[4]
SCHEMA = ROOT / "lake/schema.sql"
log = logging.getLogger(__name__)


def _text(value: str) -> str:
    # Encode user input independently of SQL string quoting.
    return "decode(from_hex('" + value.encode().hex() + "'))"


def _json(value) -> str:
    return _text(json.dumps(value, ensure_ascii=False, allow_nan=False)) + "::JSON"


def _path(path: Path) -> str:
    return path.resolve().as_posix()


def _split_sql(column: str) -> str:
    # Matches the logical path convention used by the viewer.
    value = f"regexp_extract(lower({column}), '(?:^|[-_./])(train|training|test|validation|valid|dev)(?:[-_./]|$)', 1)"
    return (f"CASE {value} WHEN 'training' THEN 'train' WHEN 'valid' THEN 'validation' "
            f"WHEN 'dev' THEN 'validation' WHEN '' THEN 'default' ELSE {value} END")


class Lake:
    def __init__(self):
        self._writes = threading.RLock()
        self._state = threading.RLock()
        self._local = threading.local()
        self.directory = None
        self.native = None

    @property
    @contextmanager
    def lock(self):
        # Pin every statement of a publication, including reads, to one connection.
        with self._writes:
            previous = getattr(self._local, "pinned", False)
            self._local.pinned = True
            try:
                yield
            finally:
                self._local.pinned = previous

    @contextmanager
    def exclusive(self):
        with self.lock, self._state:
            yield

    def close(self):
        with self.exclusive():
            if self.native:
                for _ in self.native.readers:
                    self._available.get()
                self.native.close()
                self.native = None
                self.directory = None

    def _exchange(self, sql):
        return self.native.query(self.native.writer, sql)

    def rollback(self):
        if self.native:
            with suppress(RuntimeError):
                self._exchange("ROLLBACK;")

    def _start(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / "forge-v2.db").exists() and any(directory.iterdir()):
            raise ValueError("Expected an empty, dedicated DuckLake directory")
        self.native = NativeLake(library_path())
        self.directory = directory
        self._available = queue.SimpleQueue()
        for reader in self.native.readers:
            self._available.put(reader)
        root = directory.as_posix().replace("'", "''")
        self._exchange(
            f"LOAD ducklake; ATTACH 'ducklake:{root}/forge-v2.db' AS lake "
            f"(DATA_PATH '{root}/objects', OVERRIDE_DATA_PATH true);"
        )
        tables = self._exchange(
            "SELECT table_name FROM duckdb_tables() WHERE database_name='lake' AND schema_name='main';"
        )
        if not tables:
            self._exchange("BEGIN;\n" + SCHEMA.read_text(encoding="utf-8-sig") + "\nCOMMIT;")
        else:
            from .lake_migration import migration_sql

            columns = {}
            for row in self._exchange(
                "SELECT table_name,column_name,data_type,is_nullable FROM duckdb_columns() "
                "WHERE database_name='lake' AND schema_name='main';"
            ):
                table, name, kind, nullable = row.split("|", 3)
                if table in {"dataset_files", "code_files", "model_files", "experiment_files"}:
                    if name == "payload" and (kind != "FILE" or nullable != "false"):
                        raise ValueError(f"{table}.payload must be FILE NOT NULL")
                columns.setdefault(table, set()).add(name)
            sql = migration_sql(SCHEMA.read_text(encoding="utf-8-sig"), tables, columns,
                                self._dataset_upgrade)
            if sql:
                self._exchange(sql)

    @staticmethod
    def _dataset_upgrade(ddl):
        return f"""
            SELECT error('Unmapped dataset relation') FROM lake.dataset_versions
                WHERE relation_name IS NOT NULL LIMIT 1;
            {ddl};
            INSERT INTO lake.dataset_files
            SELECT uuid()::VARCHAR, id, f.role, f.path, f.ordinal,
                   CASE WHEN f.role='source' THEN {_split_sql("f.path")} END,
                   CASE WHEN f.role='source' AND n=1 THEN row_count END, f.payload
            FROM (SELECT id, row_count, unnest(files) AS f,
                         len(list_filter(files, lambda x: x.role='source')) AS n
                  FROM lake.dataset_versions);
            SELECT error('File count changed')
            WHERE (SELECT count(*) FROM lake.dataset_files) <>
                  (SELECT coalesce(sum(len(files)),0) FROM lake.dataset_versions);
            SELECT error('Duplicate file member') FROM lake.dataset_files
            GROUP BY dataset_version_id
            HAVING count(*) <> count(DISTINCT ordinal)
                OR count(*) <> count(DISTINCT (role,path));
            SELECT error('File identity changed') FROM (
                SELECT id, f.ordinal, f.role, f.path, ducklake_file_version(f.payload)
                FROM (SELECT id, unnest(files) f FROM lake.dataset_versions)
                EXCEPT ALL
                SELECT dataset_version_id, ordinal, role, path, ducklake_file_version(payload)
                FROM lake.dataset_files
            ) LIMIT 1;
            ALTER TABLE lake.dataset_versions DROP COLUMN files;
            ALTER TABLE lake.dataset_versions DROP COLUMN relation_name;
        """

    @contextmanager
    def reading(self):
        if getattr(self._local, "pinned", False) or getattr(self._local, "reader", None):
            yield
            return
        root = get_settings().ducklake_root
        if not root:
            raise ValueError("Missing DuckLake configuration")
        directory = Path(root).resolve()
        while True:
            with self._state:
                if self.native and self.directory == directory:
                    available = self._available
                    reader = available.get()
                    break
            # Reopen after backup without taking the writer lock under _state.
            self.query("SELECT 1;")
        self._local.reader = reader
        try:
            yield
        finally:
            self._local.reader = None
            available.put(reader)

    @contextmanager
    def snapshot(self):
        # Keep multi-query details and recursive lineage on one committed snapshot.
        with self.reading():
            if getattr(self._local, "pinned", False):
                yield
                return
            self.read("BEGIN;")
            try:
                yield
            finally:
                self.read("ROLLBACK;")

    def read(self, sql):
        if getattr(self._local, "pinned", False):
            return self.query(sql)
        with self.reading():
            try:
                return self.native.query(self._local.reader, sql)
            except RuntimeError as exc:
                raise ValueError("DuckLake read failed") from exc

    def query(self, sql):
        root = get_settings().ducklake_root
        if not root:
            raise ValueError("Missing DuckLake configuration")
        directory = Path(root).resolve()
        with self.lock:
            try:
                if directory != self.directory:
                    with self._state:
                        self.close()
                        try:
                            self._start(directory)
                        except BaseException:
                            self.close()
                            raise
                return self._exchange(sql)
            except Exception as exc:
                self.rollback()
                log.exception("DuckLake operation failed")
                raise ValueError("DuckLake unavailable or transaction failed") from exc


lake = Lake()


def _lookup(version_id):
    rows = lake.read(f"""
        SELECT hex(to_json(struct_pack(dataset_id := dataset_id, version := version,
            layout := (SELECT role FROM lake.dataset_files
                WHERE dataset_version_id={_text(version_id)} AND role IN ('source','snapshot')
                ORDER BY ordinal LIMIT 1), digest := digest, preview := params->'preview', count_rows := row_count,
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
    storage = get_settings().storage_root
    if not storage or artifact.kind != "dataset_snapshot":
        raise ValueError("Missing unified dataset snapshot")
    base = (Path(storage) / "dataset/objects/external/imports").resolve()
    root = (base / version.id).resolve()
    if root.parent != base or root.name != version.id:
        raise ValueError("Invalid snapshot directory")
    inputs = []
    identity = hashlib.sha256()
    for item in sorted(version.source_snapshot["files"], key=lambda f: f["path"]):
        name = item["path"]
        source = (root / name).resolve()
        if not source.is_relative_to(root) or source.relative_to(root).as_posix() != name:
            raise ValueError("Invalid snapshot file")
        with source.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        size = source.stat().st_size
        if sha != item["sha256"] or size != item["size_bytes"]:
            raise ValueError("Dataset file digest mismatch")
        identity.update(f"{name}\0{size}\0{sha}\n".encode())
        inputs.append(("source", name, source))
    digest = identity.hexdigest()
    if not inputs or digest != artifact.content_hash:
        raise ValueError("Dataset snapshot digest mismatch")
    did, vid, eid = map(_text, [dataset.id, version.id, attempt.id])
    params = {
        "preview": version.sample_preview,
        "modality": version.modality,
        "tier": version.tier,
        "parser": version.parser_id,
    }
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
    counts = {
        item["path"]: int(item["document_count"])
        for item in (getattr(version, "quality_report", None) or {}).get("parsed_files", [])
        if item.get("document_count") is not None
    }
    parts = []
    seen = set()
    for index, (role, name, source) in enumerate(inputs):
        if (role, name) in seen:
            raise ValueError("Duplicate file member")
        seen.add((role, name))
        count = counts.get(name, "NULL") if role == "source" else "NULL"
        parts.append(
            f"({vid},'{role}',{_text(name)},{index},{count},{_text(_path(source))})"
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
                 token_count,sources,params,digest,producer_id,created_at)
            VALUES ({vid},{did},{int(version.version)},'raw','global','ready',
                    {_json(version.data_schema or {})},{int(version.record_count or version.document_count or 0)},
                    {int(version.token_estimate or 0)},[],{_json(params)},
                    {_text(digest)},{eid},now());
            INSERT INTO lake.dataset_files
            SELECT uuid()::VARCHAR, version_id, role, path, ordinal,
                   CASE WHEN role='source' THEN {_split_sql("path")} END,
                   num_rows, ducklake_file_import('lake',source_path)
            FROM (VALUES {",".join(parts)}) AS input(version_id,role,path,ordinal,num_rows,source_path);
            UPDATE lake.datasets SET default_version_id={vid}, name={_text(dataset.name)}
            WHERE id={did} AND {int(version.version)}=(
                SELECT max(version) FROM lake.dataset_versions WHERE dataset_id={did});
            INSERT INTO lake.experiments
                (id,kind,project_id,task_id,attempt_id,outcome,inputs,outputs,parameters,
                 environment,snapshots,summary,identity,created_at)
            VALUES ({eid},'data_import',{_text(dataset.project_id)},{_text(task.id)},{eid},
                'success',[],[{{'family':'D','version_id':{vid},'role':'dataset','ordinal':0,
                'original_ref':NULL,'missing':false}}],'{{}}','{{}}',[],'{{}}',{eid},now());
            COMMIT;
            """)
    version.source_snapshot = {**(version.source_snapshot or {}), "ducklake_v2": {"digest": digest}}


def resolve_viewer_files(version_id, dataset_id, digest, split=""):
    """Resolve managed paths for an authorized, immutable dataset version."""
    split_filter = f"AND part.split={_text(split)}" if split else ""
    rows = lake.read(f"""
        SELECT to_json(struct_pack(name := part.path, role := part.role,
            location := ducklake_file_path('lake', part.payload)))::VARCHAR
        FROM lake.dataset_files part JOIN lake.dataset_versions v
          ON part.dataset_version_id=v.id
        WHERE part.dataset_version_id={_text(version_id)} AND v.dataset_id={_text(dataset_id)}
          AND v.digest={_text(digest)} AND v.state='ready'
          AND (part.role='record_manifest' OR (part.role='source' {split_filter}))
        ORDER BY part.ordinal;
    """)
    sources = {}
    manifest = None
    for raw in rows:
        part = json.loads(raw)
        path = (lake.directory / part["location"]).resolve(strict=True)
        if not path.is_relative_to(lake.directory / "objects") or not path.is_file():
            raise ValueError("Invalid managed location")
        if part["role"] == "source" and part["name"] not in sources:
            sources[part["name"]] = str(path)
        elif part["role"] == "record_manifest" and manifest is None:
            manifest = str(path)
        else:
            raise ValueError("Unexpected dataset file")
    if not sources:
        if split:
            raise HTTPException(422, "Unknown dataset split")
        raise ValueError("No readable dataset files")
    return {"sources": sources, "manifest": manifest}


def ensure_viewer_cache(session, dataset, version, snapshot):
    """Materialize missing registered cache files before scheduling the existing viewer."""
    from ..models import Artifact
    from .artifacts import artifact_storage
    from .storage_relocation import guard_writes

    row = read_version(version)
    if row is None or row["layout"] != "snapshot":
        return
    if row["digest"] != snapshot.content_hash:
        raise HTTPException(409, "Snapshot identity mismatch")
    artifacts = [snapshot]
    if version.record_manifest_artifact_id:
        artifacts.append(session.get(Artifact, version.record_manifest_artifact_id))
    for role, artifact in zip(("snapshot", "record_manifest"), artifacts, strict=False):
        if not artifact or (role == "record_manifest" and row["manifest_digest"] != artifact.content_hash):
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
                            'lake',payload,{offset},{length}))
                        FROM lake.dataset_files WHERE dataset_version_id={_text(version.id)}
                          AND role='{role}';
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

def delete_versions(dataset_id, versions, target_ids, *, whole):
    """Remove only logical rows. Shared objects and snapshots belong to DuckLake."""
    expected = {
        v.id: (v.version, v.source_snapshot["ducklake_v2"]["digest"])
        for v in versions if (v.source_snapshot or {}).get("ducklake_v2")
    }
    selected = target_ids.intersection(expected)
    if not selected:
        return
    delete_checked(dataset_id, expected, selected, whole=whole)


def delete_checked(dataset_id, expected, selected, *, whole):
    if not selected or not selected.issubset(expected):
        raise HTTPException(409, "Invalid deletion scope")
    did = _text(dataset_id)
    ids = ", ".join(_text(key) for key in sorted(selected))
    with lake.lock:
        try:
            rows = lake.query(f"""
                BEGIN;
                SELECT hex(to_json(struct_pack(id := id, version := version, digest := digest))::VARCHAR)
                FROM lake.dataset_versions WHERE dataset_id={did};
            """)
            actual = [json.loads(bytes.fromhex(raw)) for raw in rows]
            if (len(actual) != len(expected)
                    or {v["id"]: (v["version"], v["digest"]) for v in actual} != expected
                    or lake.query(f"SELECT count(*) FROM lake.datasets WHERE id={did};") != ["1"]):
                raise HTTPException(409, "DuckLake 数据集版本或摘要不匹配，已停止删除")
            dependent = lake.query(f"""
                SELECT hex(id) FROM lake.dataset_versions v
                WHERE v.id NOT IN ({ids}) AND EXISTS (
                    SELECT 1 FROM unnest(v.sources) AS src(member)
                    WHERE member.dataset_version_id IN ({ids})
                ) LIMIT 1;
            """)
            if dependent:
                reason = "仍有派生数据集引用该版本：" + bytes.fromhex(dependent[0]).decode()
                raise HTTPException(409, {
                    "code": "dataset_in_use" if whole else "dataset_version_in_use",
                    "message": reason, "blockers": [reason],
                })
            # A dataset may also have SQLite-only versions. The next lake import
            # recreates its lake identity if the last managed version was removed.
            update = (
                f"DELETE FROM lake.datasets WHERE id={did};" if selected == set(expected) else
                f"""UPDATE lake.datasets SET default_version_id=(
                    SELECT id FROM lake.dataset_versions WHERE dataset_id={did}
                    ORDER BY version DESC LIMIT 1
                ) WHERE id={did} AND default_version_id IN ({ids});"""
            )
            lake.query(f"""
                DELETE FROM lake.dataset_files WHERE dataset_version_id IN ({ids});
                DELETE FROM lake.dataset_versions WHERE dataset_id={did} AND id IN ({ids});
                {update}
                COMMIT;
            """)
        except HTTPException:
            lake.query("ROLLBACK;")
            raise
        except ValueError as exc:
            # Lake.query rolls back failed native statements.
            raise HTTPException(503, "DuckLake 删除失败，请检查湖目录与运行状态") from exc
