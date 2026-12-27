"""Append-only workspace edits; sealing publishes a D and an E."""

import json
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..services.dataset_lake import _text, lake
from ..services.lake_assets import _records
from .control import insert
from .flows import revision
from .publication import ref
from .runtime import submit, validate


def snapshot(key):
    rows = _records(f"""SELECT ducklake_file_path('lake',payload) AS location FROM lake.dataset_files
        WHERE dataset_version_id={_text(key)} AND role='annotations'""")
    if not rows:
        return None
    path = (lake.directory / rows[0]["location"]).resolve(strict=True)
    if len(rows) != 1 or not path.is_relative_to(lake.directory / "objects") or not path.is_file():
        raise ValueError("Invalid annotation snapshot")
    return str(path)


class Scope(BaseModel):
    project_id: str
    scheme_revision_id: str


class Edit(Scope):
    preview_task_id: str
    sample_key: str
    label_key: str = Field(min_length=1)
    action: Literal["set", "remove", "rollback"]
    value: dict = Field(default_factory=dict)
    previous_seq: int = Field(ge=0)


class Seal(Scope):
    name: str = Field(min_length=1)


def changes(db, version, params):
    rows = db.execute(
        """SELECT * FROM annotation_edits WHERE dataset_version_id=? AND project_id=?
        AND scheme_revision_id=? AND rowid<=? ORDER BY rowid""",
        (version, params["project_id"], params["scheme_revision_id"], params["through"]),
    )
    latest = {}
    for row in rows:
        latest[(row["sample_key"], row["label_key"])] = dict(row)
    return list(latest.values())


def router(store):
    api = APIRouter(prefix="/api/dataset-versions/{version_id}/annotations")

    @api.post("")
    def edit(version_id: str, body: Edit):
        with store.transaction() as db:
            validate(db, {"inputs": [ref("D", version_id, "dataset", 0)]}, body.project_id)
            schema = revision(db, body.scheme_revision_id, body.project_id, "labels")
            if body.label_key not in schema.get("labels", {}):
                raise HTTPException(422, "标签不属于方案修订")
            preview = db.execute(
                """SELECT payload,result FROM tasks WHERE id=? AND kind='preview' AND observed='succeeded'
                AND (project_id IS NULL OR project_id=?)""",
                (body.preview_task_id, body.project_id),
            ).fetchone()
            if (
                not preview
                or json.loads(preview["payload"])["inputs"][0]["version_id"] != version_id
                or not any(
                    r["record_id"] == body.sample_key
                    for r in json.loads(preview["result"])["row_identities"]
                )
            ):
                raise HTTPException(409, "标注对象与预览版本不符")
            key = (version_id, body.scheme_revision_id, body.sample_key, body.label_key)
            rows = db.execute(
                """SELECT * FROM annotation_edits WHERE dataset_version_id=? AND scheme_revision_id=?
                AND sample_key=? AND label_key=? ORDER BY seq DESC""",
                key,
            ).fetchall()
            history = [r for r in rows if r["project_id"] == body.project_id]
            if (history[0]["seq"] if history else 0) != body.previous_seq:
                raise HTTPException(409, "标注已被修改")
            if body.action == "rollback":
                target = next((r for r in history if r["seq"] == body.value.get("seq")), None)
                if not target:
                    raise HTTPException(422, "指定修订不存在")
                value = {
                    "reverted_to": target["seq"],
                    "effective": json.loads(target["value"])["effective"],
                }
            else:
                value = {"effective": body.value if body.action == "set" else None}
            seq = 1 + (rows[0]["seq"] if rows else 0)
            insert(
                db,
                "annotation_edits",
                dataset_version_id=version_id,
                scheme_revision_id=body.scheme_revision_id,
                project_id=body.project_id,
                sample_key=body.sample_key,
                label_key=body.label_key,
                seq=seq,
                action=body.action,
                value=value,
                actor="local",
            )
            return {"seq": seq, "value": value}

    @api.get("")
    def history(version_id: str, project_id: str, scheme_revision_id: str):
        with store.transaction(write=False) as db:
            return db.execute(
                """SELECT * FROM annotation_edits WHERE dataset_version_id=? AND project_id=?
                AND scheme_revision_id=? ORDER BY rowid""",
                (version_id, project_id, scheme_revision_id),
            ).fetchall()

    @api.post("/seal", status_code=202)
    def seal(version_id: str, body: Seal):
        with store.transaction() as db:
            scheme = revision(db, body.scheme_revision_id, body.project_id, "labels")
            through = db.execute(
                """SELECT max(rowid) FROM annotation_edits WHERE dataset_version_id=? AND
                project_id=? AND scheme_revision_id=?""",
                (version_id, body.project_id, body.scheme_revision_id),
            ).fetchone()[0]
            if not through:
                raise HTTPException(409, "没有编辑记录")
            return submit(
                db,
                "annotate",
                {
                    "inputs": [ref("D", version_id, "source", 0)],
                    "name": body.name,
                    "parameters": {**body.model_dump(), "scheme": scheme, "through": through},
                },
                body.project_id,
            )

    return api
