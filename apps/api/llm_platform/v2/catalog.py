from typing import Literal

from fastapi import APIRouter, HTTPException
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


def blockers(db, dataset_id, ids):
    found = []
    marks = ",".join("?" for _ in ids)
    for table, field, predicate in [
        ("bindings", "version_id", "family='D'"),
        ("annotation_edits", "dataset_version_id", "1"),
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
            "id IN (SELECT current_revision_id FROM definitions UNION SELECT draft_revision_id FROM definitions)",
        ),
    ]:
        found.extend(
            f"{table}/{row[0]}"
            for row in db.execute(
                f"""SELECT id FROM {table} WHERE {predicate} AND EXISTS (
            SELECT 1 FROM json_tree({table}.{field}) j WHERE j.atom IN ({marks})
            OR (j.key='dataset_id' AND j.atom=?))""",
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

    @api.get("/catalog/{family}")
    def catalog(family: Family):
        roots, versions, *_ = TABLES[family]
        with lake.lock:
            return {
                "items": _records(f"SELECT * FROM lake.{roots} ORDER BY created_at DESC"),
                "versions": _records(f"SELECT * FROM lake.{versions} ORDER BY version DESC"),
            }

    @api.get("/catalog/{family}/{version_id}")
    def detail(family: Family, version_id: str):
        *_, files, owner = TABLES[family]
        with lake.lock:
            version = exact(family, version_id)
            columns = "split,row_count," if family == "D" else ""
            version["files"] = _records(f"""SELECT id,role,path,ordinal,{columns}
                ducklake_file_version(payload) AS file_version FROM lake.{files}
                WHERE {owner}={_text(version_id)} ORDER BY ordinal""")
            return version

    @api.get("/projects/{project}/bindings")
    def bindings(project: str):
        with store.transaction(write=False) as db:
            return db.execute("SELECT * FROM bindings WHERE project_id=?", (project,)).fetchall()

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

    return api
