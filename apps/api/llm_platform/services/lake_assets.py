"""Native files for model, code and experiment records in the v2 catalog.

Only logical names and IDs leave the service. Input filenames are never used as
local staging paths. Published files are never unlinked by the control plane.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import uuid4

from fastapi import HTTPException

from ..config import get_settings
from .dataset_lake import _json, _path, _text, lake

_MEMBERS = {
    "M": ("model_files", "model_version_id"),
    "C": ("code_files", "code_version_id"),
    "E": ("experiment_files", "experiment_id"),
}


def enabled():
    return bool(get_settings().ducklake_root)


def _records(sql):
    rows = lake.query(f"SELECT hex(to_json(r)::VARCHAR) FROM ({sql}) r;")
    return [json.loads(bytes.fromhex(value)) for value in rows]


def members(family, owner_id):
    table, key = _MEMBERS[family]
    return _records(f"""
        SELECT id, role, path, ordinal, ducklake_file_version(payload) AS file_version
        FROM lake.{table} WHERE {key}={_text(owner_id)} ORDER BY ordinal
    """)


def _stage(directory, entries):
    seen = set()
    digest = hashlib.sha256()
    rows = []
    for ordinal, (role, upload) in enumerate(entries):
        name = (upload.filename or "").replace(chr(92), "/")
        logical = PurePosixPath(name)
        if (
            not logical.name
            or logical.is_absolute()
            or ".." in logical.parts
            or ":" in name
            or logical.as_posix() != name
            or (role, name) in seen
        ):
            raise HTTPException(422, "文件名重复或路径无效")
        seen.add((role, name))
        path = Path(directory) / str(ordinal)
        sha = hashlib.sha256()
        upload.file.seek(0)
        with path.open("xb") as target:
            while chunk := upload.file.read(1024 * 1024):
                target.write(chunk)
                sha.update(chunk)
        digest.update(json.dumps([role, name, sha.hexdigest()]).encode())
        rows.append((role, name, ordinal, _path(path)))
    return rows, digest.hexdigest()


def _insert(family, owner_id, rows):
    if not rows:
        return ""
    table, key = _MEMBERS[family]
    values = ",".join(
        f"({_text(role)},{_text(name)},{ordinal},{_text(path)})"
        for role, name, ordinal, path in rows
    )
    return f"""
        INSERT INTO lake.{table} (id,{key},role,path,ordinal,payload)
        SELECT uuid()::VARCHAR,{_text(owner_id)},role,path,ordinal,ducklake_file_import('lake',src)
        FROM (VALUES {values}) AS files(role,path,ordinal,src);
    """


def publish_upload(
    *, family, name, entries, project_id=None, source_id=None, metadata=None, reports=()
):
    """Publish a version, the import fact and their files in one DuckLake transaction."""
    if not enabled():
        raise HTTPException(404, "未启用 DuckLake")
    if family not in ("M", "C") or not entries or not name.strip():
        raise HTTPException(422, "缺少资产名称或文件")
    is_model = family == "M"
    parent, versions, key = (
        ("models", "model_versions", "model_id")
        if is_model
        else ("code_sources", "code_versions", "source_id")
    )
    name = name.strip()
    project = _text(project_id) if project_id else "NULL"
    scope = "project" if project_id else "global"
    folder = Path(get_settings().ducklake_root).resolve().parent
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder, prefix="upload-") as directory:
        rows, digest = _stage(directory, entries)
        if is_model:
            metadata = {"size_bytes": sum(p.stat().st_size for p in Path(directory).iterdir())}
        evidence = []
        if reports:
            subdir = Path(directory) / "reports"
            subdir.mkdir()
            evidence, _ = _stage(subdir, [("report", item) for item in reports])
        with lake.lock:
            condition = f"id={_text(source_id)}" if source_id else f"name={_text(name)}"
            owners = _records(f"""
                SELECT id FROM lake.{parent} WHERE {condition}
                  AND origin_project_id IS NOT DISTINCT FROM {project} AND NOT archived
            """)
            if source_id and not owners:
                raise HTTPException(404, "来源不存在")
            if len(owners) > 1 or (owners and not source_id and not is_model):
                raise HTTPException(409, "资产名称重复")
            owner_id = owners[0]["id"] if owners else str(uuid4())
            version_id, experiment_id = str(uuid4()), str(uuid4())
            pid, vid, eid = map(_text, (owner_id, version_id, experiment_id))
            number = int(
                lake.query(
                    f"SELECT coalesce(max(version),0)+1 FROM lake.{versions} WHERE {key}={pid};"
                )[0]
            )
            if is_model:
                kind = "weights"
                fields = "parent_ids,capabilities,config,is_best,is_candidate,is_official"
                data = f"[],[],{_json(metadata or {})},false,false,false"
            else:
                kind = "source"
                fields = "manifest"
                data = _json(metadata or {})
            lake.query(f"""
                BEGIN;
                INSERT INTO lake.{parent}
                SELECT {pid},{_text(name)},NULL,{project},NULL,false,now()
                WHERE NOT EXISTS (SELECT 1 FROM lake.{parent} WHERE id={pid});
                INSERT INTO lake.{versions}
                  (id,{key},version,kind,scope,state,{fields},digest,producer_id,created_at)
                VALUES ({vid},{pid},{number},'{kind}','{scope}','ready',{data},{_text(digest)},{eid},now());
                {_insert(family, version_id, rows)}
                UPDATE lake.{parent} SET default_version_id={vid} WHERE id={pid};
                INSERT INTO lake.experiments
                  (id,kind,project_id,outcome,inputs,outputs,parameters,environment,
                   snapshots,summary,identity,created_at)
                VALUES ({eid},'{kind}_import',{project},'success',[],
                    [{{'family':'{family}','version_id':{vid},'role':'{kind}','ordinal':0,
                       'original_ref':NULL,'missing':false}}],
                    '{{}}','{{}}',[],'{{}}',{eid},now());
                {_insert("E", experiment_id, evidence)}
                COMMIT;
            """)
            return owner_id, version_id


def code_sources(*, project_id=None, source_id=None):
    if not enabled():
        return []
    where = f"id={_text(source_id)}" if source_id else f"origin_project_id={_text(project_id)}"
    sources = _records(f"""
        SELECT id,name,description,origin_project_id AS project_id,default_version_id AS current_version_id,
               created_at FROM lake.code_sources WHERE {where} AND NOT archived
    """)
    for item in sources:
        versions = _records(f"""
            SELECT * FROM lake.code_versions WHERE source_id={_text(item["id"])} ORDER BY version DESC
        """)
        for version in versions:
            meta = version["manifest"] or {}
            for field in ("entrypoints", "config_schema", "training_contract", "dependency_spec"):
                version[field] = meta.get(field, "" if field == "dependency_spec" else {})
        current = next((v for v in versions if v["id"] == item["current_version_id"]), None)
        item.update(
            versions=versions,
            current_version=current,
            source_type="upload",
            source_uri="upload://" + (current["digest"] or "") if current else None,
            status="ready" if current else "registered",
        )
    return sources


def weights(version_id=None):
    if not enabled():
        return []
    where = f"AND v.id={_text(version_id)}" if version_id else ""
    rows = _records(f"""
        SELECT v.*,m.name,v.model_id AS asset_id FROM lake.model_versions v
        JOIN lake.models m ON m.id=v.model_id WHERE v.kind='weights'
          AND v.scope='global' AND NOT m.archived {where} ORDER BY v.created_at DESC
    """)
    for row in rows:
        row.update(
            asset={"id": row["model_id"], "name": row["name"], "source_provider": "upload"},
            status=row["state"],
            locations=[],
            project_model_count=0,
            storage_backend="ducklake",
            identity_hash=row["digest"],
            size_bytes=(row["config"] or {}).get("size_bytes"),
        )
    return rows


def resolve_member(family, owner_id, member_id):
    """Resolve only a member of this exact owner, never a caller-provided path."""
    if not enabled():
        raise HTTPException(404, "未启用 DuckLake")
    table, key = _MEMBERS[family]
    rows = _records(f"""
        SELECT path, ducklake_file_path('lake',payload) AS location
        FROM lake.{table} WHERE {key}={_text(owner_id)} AND id={_text(member_id)}
    """)
    if len(rows) != 1:
        raise HTTPException(404, "文件成员不存在")
    path = (lake.directory / rows[0]["location"]).resolve()
    if not path.is_relative_to(lake.directory / "objects") or not path.is_file():
        raise HTTPException(409, "文件对象不可用")
    return path, PurePosixPath(rows[0]["path"]).name
