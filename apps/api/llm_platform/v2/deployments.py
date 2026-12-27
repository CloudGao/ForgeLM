"""Generational installation of trusted local code. Installation never publishes an asset."""

import json
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .catalog import exact
from .control import encode, insert, now
from .publication import ref
from .runtime import WORKER, submit


class Operation(BaseModel):
    extension_id: str
    deployment_id: str | None = None
    idempotency_key: str = Field(min_length=1)
    action: Literal["install", "remove"] = "install"


def installed(db, extension):
    row = db.execute(
        """SELECT i.id FROM deployments d JOIN installations i
        ON i.deployment_id=d.id AND i.generation=d.generation
        WHERE json_extract(d.settings,'$.extension_id')=? AND d.worker_id=?
        AND d.observed='ready' AND d.desired='ready' AND i.state='ready'
        ORDER BY i.created_at DESC LIMIT 1""",
        (extension, WORKER),
    ).fetchone()
    return row[0] if row else None


def reconcile(db, task, state, result):
    payload = json.loads(task["payload"])
    key = payload["deployment_id"]
    generation = payload["generation"]
    op = payload["operation_id"]
    stamp = now()
    target = "ready" if payload["action"] == "install" else "removed"
    if state != "succeeded":
        target = "failed"
    if not db.execute(
        "UPDATE deployments SET observed=?,updated_at=? WHERE id=? AND generation=?",
        (target, stamp, key, generation),
    ).rowcount:
        raise ValueError("Stale deployment")
    if target != "failed":
        db.execute(
            "UPDATE installations SET state='retired',updated_at=? WHERE deployment_id=? AND state='ready'",
            (stamp, key),
        )
    if target == "ready":
        code = payload["inputs"][0]["version_id"]
        insert(
            db,
            "installations",
            deployment_id=key,
            code_version_id=code,
            generation=generation,
            state="ready",
            receipt=result,
        )
    for table, column, match, value in [
        ("operations", "results", "id", op),
        ("operation_items", "result", "operation_id", op),
        ("maintenance", "summary", "id", payload["plan_id"]),
        ("maintenance_items", "detail", "maintenance_id", payload["plan_id"]),
    ]:
        db.execute(
            f"UPDATE {table} SET state=?,{column}=?,updated_at=? WHERE {match}=?",
            (state, encode(result), stamp, value),
        )
    insert(
        db,
        "audit",
        action=payload["action"],
        actor=WORKER,
        subject_kind="deployment",
        subject_id=key,
        detail={"generation": generation, "state": state},
        occurred_at=stamp,
    )


def router(store):
    api = APIRouter(prefix="/api")

    @api.post("/deployments", status_code=202)
    def deploy(body: Operation):
        with store.transaction() as db:
            prior = db.execute(
                """SELECT o.id,o.spec,i.task_id,i.deployment_id,i.generation FROM operations o
                 JOIN operation_items i ON i.operation_id=o.id WHERE o.idempotency_key=?""",
                (body.idempotency_key,),
            ).fetchone()
            if prior:
                if json.loads(prior["spec"]) != body.model_dump():
                    raise HTTPException(409, "幂等键与操作不匹配")
                return {k: prior[k] for k in ("id", "task_id", "deployment_id", "generation")}
            ext = db.execute("SELECT * FROM extensions WHERE id=?", (body.extension_id,)).fetchone()
            if not ext or (body.action == "install" and not (ext["trusted"] and ext["enabled"])):
                raise HTTPException(409, "扩展未获信任或未启用")
            code = ext["code_version_id"]
            version = exact("C", code)
            desired = "ready" if body.action == "install" else "removed"
            settings = {"extension_id": body.extension_id}
            if body.deployment_id:
                key = body.deployment_id
                old = db.execute(
                    "SELECT * FROM deployments WHERE id=? AND worker_id=?", (key, WORKER)
                ).fetchone()
                if not old or old["observed"] == "pending":
                    raise HTTPException(409, "部署不存在或正在变更")
                if body.action == "remove" and json.loads(old["settings"]) != settings:
                    raise HTTPException(409, "扩展与目标部署不匹配")
                if db.execute(
                    """SELECT 1 FROM leases l JOIN installations i ON l.installation_id=i.id
                    WHERE i.deployment_id=? AND l.state='active'""",
                    (key,),
                ).fetchone():
                    raise HTTPException(409, "安装正在使用")
                generation = old["generation"] + 1
                db.execute(
                    """UPDATE deployments SET generation=?,desired=?,observed='pending',settings=?,
                    code_version_id=?,updated_at=? WHERE id=?""",
                    (generation, desired, encode(settings), code, now(), key),
                )
            else:
                if body.action != "install":
                    raise HTTPException(422, "移除需要指定部署")
                generation = 1
                key = insert(
                    db,
                    "deployments",
                    worker_id=WORKER,
                    code_version_id=code,
                    kind=version["kind"],
                    desired=desired,
                    observed="pending",
                    generation=generation,
                    settings=settings,
                )
            plan = insert(
                db,
                "maintenance",
                kind="deployment",
                scope=settings,
                state="queued",
                policy={},
                summary={},
            )
            insert(
                db,
                "maintenance_items",
                maintenance_id=plan,
                kind="deployment",
                subject_id=key,
                state="queued",
                detail={},
            )
            op = insert(
                db,
                "operations",
                plan_id=plan,
                idempotency_key=body.idempotency_key,
                action=body.action,
                state="queued",
                spec=body.model_dump(),
                results={},
            )
            job = submit(
                db,
                "deployment",
                {
                    "inputs": [ref("C", code, "code", 0)],
                    "deployment_id": key,
                    "generation": generation,
                    "operation_id": op,
                    "action": body.action,
                    "plan_id": plan,
                    "extension_id": body.extension_id,
                    "entrypoint": ext["entrypoint"],
                },
            )
            insert(
                db,
                "operation_items",
                operation_id=op,
                deployment_id=key,
                task_id=job["task_id"],
                generation=generation,
                state="queued",
                result={},
            )
            return {
                "id": op,
                "task_id": job["task_id"],
                "deployment_id": key,
                "generation": generation,
            }

    @api.get("/deployments")
    def deployments():
        with store.transaction(write=False) as db:
            return db.execute("SELECT * FROM deployments ORDER BY updated_at DESC").fetchall()

    @api.get("/maintenance")
    def plans():
        with store.transaction(write=False) as db:
            return db.execute("SELECT * FROM maintenance ORDER BY created_at DESC").fetchall()

    @api.get("/audit")
    def audit():
        with store.transaction(write=False) as db:
            return db.execute("SELECT * FROM audit ORDER BY occurred_at DESC LIMIT 500").fetchall()

    return api
