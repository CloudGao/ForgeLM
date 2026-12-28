from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ..services.dataset_lake import _text, delete_checked, lake
from ..services.lake_assets import _records
from .control import insert

Family = Literal["D", "M", "C"]
TABLES = {
    "D": ("datasets", "dataset_versions", "dataset_id", "dataset_files", "dataset_version_id"),
    "M": ("models", "model_versions", "model_id", "model_files", "model_version_id"),
    "C": ("code_sources", "code_versions", "source_id", "code_files", "code_version_id"),
}


class Project(BaseModel):
    name: str = Field(min_length=1)
    workspace_uri: str = Field(min_length=1)
    storage_policy: dict = Field(default_factory=dict)
    settings: dict = Field(default_factory=dict)


class ModelLabel(BaseModel):
    label: str = Field(max_length=80)


class Binding(BaseModel):
    family: Family
    version_id: str
    purpose: str = Field(min_length=1)
    alias: str | None = None
    config: dict = Field(default_factory=dict)


def exact(family, key, project=None):
    roots, versions, parent, _, _ = TABLES[family]
    rows = _records(f"""SELECT v.*, p.origin_project_id, p.archived FROM lake.{versions} v
        JOIN lake.{roots} p ON v.{parent}=p.id WHERE v.id={_text(key)}""")
    if len(rows) != 1:
        raise HTTPException(404 if not rows else 409, "版本不存在或主键冲突")
    v = rows[0]
    if project and v["scope"] != "global" and v["origin_project_id"] != project:
        raise HTTPException(403, "版本不属于当前项目")
    return v


def blockers(db, dataset_id, ids, family="D"):
    found = []
    marks = ",".join("?" for _ in ids)
    owners = {
        "D": [("annotation_edits", "dataset_version_id", "1")],
        "M": [("sessions", "model_version_id", "state='active'")],
        "C": [
            ("deployments", "code_version_id", "observed NOT IN ('removed','failed')"),
            ("extensions", "code_version_id", "enabled OR trusted"),
            ("installations", "code_version_id", "state='ready'"),
            ("sessions", "json_extract(settings,'$.code_version_id')", "state='active'"),
        ],
    }
    for table, field, predicate in [
        ("bindings", "version_id", f"family='{family}'"),
        *owners[family],
    ]:
        found.extend(
            f"{table}/{row[0]}"
            for row in db.execute(
                f"SELECT DISTINCT {field} FROM {table} WHERE {predicate} AND {field} IN ({marks})",
                ids,
            )
        )
    found.extend(
        f"node_runs/{r[0]}"
        for r in db.execute(
            f"""SELECT n.id FROM node_runs n JOIN runs r ON r.id=n.run_id
        WHERE r.state IN ('queued','running','paused') AND EXISTS
        (SELECT 1 FROM json_tree(n.outputs) WHERE key='version_id' AND atom IN ({marks}))""",
            ids,
        )
    )
    # Only current, editable or active references pin a version.
    for table, field, predicate in [
        ("tasks", "payload", "observed NOT IN ('succeeded','failed','cancelled','canceled')"),
        ("runs", "config", "state NOT IN ('succeeded','failed','cancelled','canceled')"),
        ("instances", "graph", "state != 'archived'"),
        (
            "revisions",
            "spec",
            "id IN (SELECT current_revision_id FROM definitions WHERE enabled UNION SELECT draft_revision_id FROM definitions WHERE enabled)",
        ),
    ]:
        found.extend(
            f"{table}/{row[0]}"
            for row in db.execute(
                f"""SELECT id FROM {table} WHERE {predicate} AND EXISTS (
            SELECT 1 FROM json_tree({table}.{field}) j WHERE j.atom IN ({marks})
            OR (j.key IN ('dataset_id','owner_id') AND j.atom=?))""",
                [*ids, dataset_id],
            )
        )
    return found


def router(store):
    api = APIRouter(prefix="/api")

    @api.get("/projects")
    def projects():
        with store.transaction(write=False) as db:
            return db.execute("SELECT * FROM projects ORDER BY created_at").fetchall()

    @api.post("/projects")
    def create(project: Project):
        with store.transaction() as db:
            return {"id": insert(db, "projects", **project.model_dump())}

    @api.delete("/projects/{project}")
    def delete_project(project: str):
        from .control import now

        with store.transaction() as db:
            if not db.execute("SELECT 1 FROM projects WHERE id=?", (project,)).fetchone():
                raise HTTPException(404, "项目不存在")
            reasons = []
            for table, condition in (
                ("definitions", "1"),
                ("instances", "1"),
                ("gates", "1"),
                ("annotation_edits", "1"),
                ("sessions", "1"),
                ("tasks", "observed NOT IN ('failed','cancelled','succeeded')"),
                ("runs", "state NOT IN ('failed','cancelled','succeeded')"),
            ):
                if db.execute(
                    f"SELECT 1 FROM {table} WHERE project_id=? AND {condition}", (project,)
                ).fetchone():
                    reasons.append(table)
            if reasons:
                raise HTTPException(409, {"code": "project_in_use", "blockers": reasons})
            db.execute("DELETE FROM bindings WHERE project_id=?", (project,))
            for table in ("worker_cache", "runs", "tasks"):
                db.execute(
                    f"UPDATE {table} SET project_id=NULL,updated_at=? WHERE project_id=?",
                    (now(), project),
                )
            db.execute("DELETE FROM projects WHERE id=?", (project,))
            insert(
                db,
                "audit",
                action="delete",
                subject_kind="project",
                subject_id=project,
                actor="local",
                detail={},
                occurred_at=now(),
            )
            return {"id": project}

    @api.get("/catalog/{family}")
    def catalog(
        family: Family,
        project_id: str | None = None,
        limit: int = Query(50, ge=1, le=100),
        cursor: str = Query("", max_length=512),
        q: str = Query("", max_length=256),
    ):
        roots, versions, parent, *_ = TABLES[family]
        predicates = ["TRUE"]
        if project_id:
            predicates.append(f"(v.scope='global' OR p.origin_project_id={_text(project_id)})")
        if q:
            predicates.append(f"contains(lower(p.name),lower({_text(q)}))")
        if cursor:
            stamp, _, key = cursor.partition(":")
            if (
                not key
                or not stamp.isascii()
                or not stamp.removeprefix("-").isdigit()
                or not -(2**63) <= int(stamp) < 2**63
            ):
                raise HTTPException(422, "无效目录游标")
            predicates.append(f"(epoch_us(v.created_at),v.id)<({int(stamp)},{_text(key)})")
        rows = _records(f"""SELECT v.*, p AS catalog_root, epoch_us(v.created_at) AS page_stamp
            FROM lake.{versions} v JOIN lake.{roots} p ON v.{parent}=p.id
            WHERE {" AND ".join(predicates)}
            ORDER BY v.created_at DESC,v.id DESC LIMIT {limit + 1}""")
        page = rows[:limit]
        following = f"{page[-1]['page_stamp']}:{page[-1]['id']}" if len(rows) > limit else None
        items = {}
        for row in page:
            row.pop("page_stamp")
            items[row[parent]] = row.pop("catalog_root")
        return {"items": list(items.values()), "versions": page, "next_cursor": following}

    @api.get("/catalog/{family}/{version_id}")
    def detail(family: Family, version_id: str):
        *_, files, owner = TABLES[family]
        with lake.snapshot():
            version = exact(family, version_id)
            columns = "split,row_count," if family == "D" else ""
            version["files"] = _records(f"""SELECT id,role,path,ordinal,{columns}
                ducklake_file_version(payload) AS file_version FROM lake.{files}
                WHERE {owner}={_text(version_id)} ORDER BY ordinal""")
            return version

    @api.get("/projects/{project}/bindings")
    def bindings(project: str, include_asset: bool = False):
        with store.transaction(write=False) as db:
            rows = [
                dict(r) for r in db.execute("SELECT * FROM bindings WHERE project_id=?", (project,))
            ]
        if not include_asset:
            return rows
        for family, (roots, versions, parent, *_) in TABLES.items():
            group = [r for r in rows if r["family"] == family]
            title = "coalesce(v.label,p.name)" if family == "M" else "p.name"
            for start in range(0, len(group), 100):
                batch = group[start : start + 100]
                ids = ",".join(_text(r["version_id"]) for r in batch)
                info = _records(f"""SELECT v.id,{title} AS name,v.version,v.kind FROM lake.{versions} v
                    JOIN lake.{roots} p ON v.{parent}=p.id WHERE v.id IN ({ids})
                    AND (v.scope='global' OR p.origin_project_id={_text(project)})""")
                by_id = {v["id"]: v for v in info}
                for binding in batch:
                    binding["asset"] = by_id.get(binding["version_id"])
        return rows

    @api.post("/projects/{project}/bindings")
    def bind(project: str, body: Binding):
        with store.transaction() as db:
            if not db.execute("SELECT 1 FROM projects WHERE id=?", (project,)).fetchone():
                raise HTTPException(404, "项目不存在")
            version = exact(body.family, body.version_id, project)
            if version["archived"]:
                raise HTTPException(409, "资产已归档")
            return {"id": insert(db, "bindings", project_id=project, **body.model_dump())}

    @api.delete("/projects/{project}/bindings/{key}")
    def unbind(project: str, key: str):
        with store.transaction() as db:
            if not db.execute(
                "DELETE FROM bindings WHERE id=? AND project_id=?", (key, project)
            ).rowcount:
                raise HTTPException(404, "绑定不存在")
            return {"id": key}

    def remove(key, whole):
        with store.transaction() as db, lake.lock:
            did = key if whole else exact("D", key)["dataset_id"]
            rows = _records(
                f"SELECT id,version,digest FROM lake.dataset_versions WHERE dataset_id={_text(did)}"
            )
            expected = {v["id"]: (v["version"], v["digest"]) for v in rows}
            if not expected:
                raise HTTPException(404, "数据集不存在")
            if not whole and len(expected) == 1:
                raise HTTPException(409, "最后一个版本请通过删除整个数据集移除")
            targets = set(expected) if whole else {key}
            reasons = blockers(db, did, sorted(targets))
            if reasons:
                raise HTTPException(409, {"code": "dataset_in_use", "blockers": reasons})
            delete_checked(did, expected, targets, whole=whole)
            return {"deleted": sorted(targets)}

    @api.delete("/datasets/{dataset_id}")
    def delete_dataset(dataset_id: str):
        return remove(dataset_id, True)

    @api.delete("/dataset-versions/{version_id}")
    def delete_version(version_id: str):
        return remove(version_id, False)

    @api.patch("/model-versions/{version_id}/label")
    def label_model(version_id: str, body: ModelLabel):
        from .publication import transaction

        label = " ".join(body.label.split())
        if not label:
            raise HTTPException(422, "请输入权重显示名")
        with store.transaction(), transaction():
            exact("M", version_id)
            lake.query(
                f"UPDATE lake.model_versions SET label={_text(label)} WHERE id={_text(version_id)};"
            )
        return {"id": version_id, "label": label}

    @api.patch("/model-versions/{version_id}/flags")
    def flags(version_id: str, body: dict[Literal["is_best", "is_official", "is_candidate"], bool]):
        from .publication import transaction

        if not body:
            raise HTTPException(422, "请选择标记")
        with store.transaction(), transaction():
            exact("M", version_id)
            columns = ",".join(f"{key}={str(value).lower()}" for key, value in body.items())
            lake.query(f"UPDATE lake.model_versions SET {columns} WHERE id={_text(version_id)};")
        return {"id": version_id, **body}

    def retire(family, key, whole):
        from .publication import transaction

        roots, versions, parent, files, owner = TABLES[family]
        with store.transaction() as db, transaction():
            identity = key if whole else exact(family, key)[parent]
            root = _text(identity)
            rows = _records(f"SELECT * FROM lake.{versions} WHERE {parent}={root}")
            if not rows or lake.query(f"SELECT count(*) FROM lake.{roots} WHERE id={root};") != [
                "1"
            ]:
                raise HTTPException(404, "身份或版本不存在")
            if not whole and len(rows) == 1:
                raise HTTPException(409, "最后一个版本请通过删除整个资产移除")
            targets = [v["id"] for v in rows if whole or v["id"] == key]
            if len(set(targets)) != len(targets) or not targets:
                raise HTTPException(409, "版本主键冲突")
            reasons = blockers(db, identity, targets, family)
            ids = ",".join(map(_text, targets))
            if family == "M":
                if any(
                    v["id"] in targets
                    and (
                        v["is_best"]
                        or v["is_candidate"]
                        or v["is_official"]
                        or v["config"].get("protected")
                    )
                    for v in rows
                ):
                    reasons.append("模型标记或恢复点保护")
                dependent = _records(f"""SELECT id FROM lake.dataset_versions WHERE tokenizer_version_id IN ({ids})
                    UNION ALL SELECT id FROM lake.model_versions v WHERE v.id NOT IN ({ids})
                    AND (v.weight_version_id IN ({ids}) OR v.tokenizer_version_id IN ({ids})
                    OR EXISTS (SELECT 1 FROM unnest(v.parent_ids) p(pid) WHERE pid IN ({ids})))""")
                reasons.extend("下游版本/" + r["id"] for r in dependent)
            if reasons:
                raise HTTPException(409, {"code": "asset_in_use", "blockers": reasons})
            lake.query(
                f"DELETE FROM lake.{files} WHERE {owner} IN ({ids}); DELETE FROM lake.{versions} WHERE {parent}={root} AND id IN ({ids});"
            )
            if whole:
                lake.query(f"DELETE FROM lake.{roots} WHERE id={root};")
            else:
                lake.query(f"""UPDATE lake.{roots} SET default_version_id=(SELECT id FROM lake.{versions}
                    WHERE {parent}={root} ORDER BY version DESC LIMIT 1) WHERE id={root} AND default_version_id IN ({ids});""")
            return {"deleted": targets}

    @api.delete("/models/{model_id}")
    def remove_model(model_id: str):
        return retire("M", model_id, True)

    @api.delete("/model-versions/{version_id}")
    def remove_model_version(version_id: str):
        return retire("M", version_id, False)

    @api.delete("/code-sources/{source_id}")
    def remove_code(source_id: str):
        return retire("C", source_id, True)

    @api.delete("/code-versions/{version_id}")
    def remove_code_version(version_id: str):
        return retire("C", version_id, False)

    return api
