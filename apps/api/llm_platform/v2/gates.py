"""Release checks apply only to the exact model and rule set reviewed."""

import json
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..services.dataset_lake import _text
from ..services.lake_assets import _records
from .catalog import exact
from .control import insert, now
from .publication import ref
from .runtime import validate

RULE = "native-content-v1"


class Check(BaseModel):
    project_id: str
    subject_kind: Literal["model_version", "quantization_run"] = "model_version"
    subject_id: str


def require_gate(db, project, refs, params):
    models = [item["version_id"] for item in refs if item["family"] == "M"]
    if len(models) != 1:
        raise HTTPException(422, "发布需要唯一模型版本")
    key = models[0]
    v = exact("M", key, project)
    run_id = params.get("quantization_run_id")
    scope = "quantization_run" if run_id else "model_version"
    subject = run_id or key
    if run_id and not _records(f"""SELECT e.id FROM lake.experiments e,unnest(e.outputs) t(o)
        WHERE e.project_id={_text(project)} AND e.run_id={_text(run_id)} AND e.kind='quantize'
        AND o.family='M' AND o.version_id={_text(key)}"""):
        raise HTTPException(409, "模型与量化运行不匹配")
    if reason := str(params.get("waiver_reason") or "").strip():
        gate = insert(
            db,
            "gates",
            project_id=project,
            subject_kind=scope,
            subject_id=subject,
            gate_kind="release",
            rule_version=RULE,
            state="waived",
            issues=[],
            waiver={"reason": reason},
            inputs={"version_id": key, "digest": v["digest"]},
        )
    else:
        row = db.execute(
            """SELECT * FROM gates WHERE project_id=? AND gate_kind='release' AND rule_version=?
            AND subject_kind=? AND subject_id=? AND json_extract(inputs,'$.version_id')=? ORDER BY created_at DESC LIMIT 1""",
            (project, RULE, scope, subject, key),
        ).fetchone()
        if (
            not row
            or row["state"] != "passed"
            or json.loads(row["inputs"])["digest"] != v["digest"]
            or params.get("gate_id", row["id"]) != row["id"]
        ):
            raise HTTPException(409, "当前模型版本缺少有效发布检查")
        gate = row["id"]
    insert(
        db,
        "audit",
        action="release",
        actor="local",
        subject_kind="model_version",
        subject_id=key,
        detail={"gate_id": gate, "waiver": reason},
        occurred_at=now(),
    )
    params["gate_id"] = gate


def router(store):
    api = APIRouter(prefix="/api")

    @api.post("/gates")
    def check(body: Check):
        with store.transaction() as db:
            key = body.subject_id
            if body.subject_kind == "quantization_run":
                run = db.execute(
                    "SELECT id FROM runs WHERE id=? AND project_id=? AND state='succeeded'",
                    (key, body.project_id),
                ).fetchone()
                matches = _records(f"""SELECT o.version_id FROM lake.experiments e,unnest(e.outputs) t(o)
                    WHERE e.kind='quantize' AND e.run_id={_text(key)} AND e.outcome='success' AND o.family='M'""")
                if not run or len(matches) != 1:
                    raise HTTPException(409, "找不到唯一量化输出")
                key = matches[0]["version_id"]
            else:
                validate(db, {"inputs": [ref("M", key, "model", 0)]}, body.project_id)
            model = exact("M", key, body.project_id)
            issues = []
            if model["kind"] == "tokenizer" or model["archived"] or model["state"] != "ready":
                issues.append("模型状态或类型不适合发布")
            versions = [key]
            if model.get("weight_version_id"):
                versions.append(model["weight_version_id"])
            for vid in versions:
                files = _records(f"""SELECT role,ducklake_file_verify('lake',payload) AS valid
                    FROM lake.model_files WHERE model_version_id={_text(vid)}""")
                if not all(row["valid"] for row in files):
                    issues.append("文件验证失败")
                if vid == versions[-1] and not any(
                    r["role"] in ("weight", "package") for r in files
                ):
                    issues.append("缺少权重或交付包")
            state = "failed" if issues else "passed"
            gate = insert(
                db,
                "gates",
                **body.model_dump(),
                gate_kind="release",
                rule_version=RULE,
                state=state,
                issues=issues,
                inputs={"version_id": key, "digest": model["digest"]},
            )
            insert(
                db,
                "audit",
                action="check",
                actor="local",
                subject_kind=body.subject_kind,
                subject_id=body.subject_id,
                detail={"gate_id": gate, "state": state},
                occurred_at=now(),
            )
            return {"id": gate, "state": state, "issues": issues}

    @api.get("/gates")
    def gates(project_id: str):
        with store.transaction(write=False) as db:
            return db.execute(
                "SELECT * FROM gates WHERE project_id=? ORDER BY created_at DESC", (project_id,)
            ).fetchall()

    return api
