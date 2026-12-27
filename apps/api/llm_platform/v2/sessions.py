"""Project inference. Only explicit archival or approved feedback enters the lake."""

import json
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .control import insert, now
from .extensions import program
from .publication import ref
from .runtime import submit, validate


class Session(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    project_id: str
    model_version_id: str
    code_version_id: str
    archive: bool = False


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class Generate(BaseModel):
    messages: list[Message] = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=256, ge=1, le=131072)


class Review(BaseModel):
    approve: bool
    correction: str | None = None


def inputs(model, code):
    return [ref("M", model, "model", 0), ref("C", code, "executor", 1)]


def prepare(db, payload):
    row = db.execute("SELECT * FROM requests WHERE id=?", (payload["request_id"],)).fetchone()
    request = json.loads(row["payload"])
    if "feedback_id" not in payload:
        return {**payload, "parameters": request}
    feedback = db.execute("SELECT * FROM feedback WHERE id=?", (payload["feedback_id"],)).fetchone()
    answer = json.loads(feedback["decision"])["correction"] or "".join(json.loads(row["chunks"]))
    messages = request["messages"] + [{"role": "assistant", "content": answer}]
    return {
        **payload,
        "sample": {
            "messages": messages,
            "mask": [int(m["role"] == "assistant") for m in messages],
            "request_id": row["id"],
            "feedback_id": feedback["id"],
        },
    }


def router(store):
    api = APIRouter(prefix="/api")

    @api.post("/sessions")
    def create(body: Session):
        with store.transaction() as db:
            refs = inputs(body.model_version_id, body.code_version_id)
            validate(db, {"inputs": refs}, body.project_id)
            program(db, "inference", refs)
            return {
                "id": insert(
                    db,
                    "sessions",
                    project_id=body.project_id,
                    model_version_id=body.model_version_id,
                    state="active",
                    settings={"code_version_id": body.code_version_id, "archive": body.archive},
                )
            }

    @api.post("/sessions/{key}/requests", status_code=202)
    def generate(key: str, body: Generate):
        with store.transaction() as db:
            session = db.execute(
                "SELECT * FROM sessions WHERE id=? AND state='active'", (key,)
            ).fetchone()
            if not session:
                raise HTTPException(409, "会话不可用")
            settings = json.loads(session["settings"])
            refs = inputs(session["model_version_id"], settings["code_version_id"])
            rid = uuid4().hex
            payload = {
                "inputs": refs,
                "program": program(db, "inference", refs),
                "request_id": rid,
                "archive": settings["archive"],
                "parameters": body.model_dump(exclude={"messages"}),
            }
            job = submit(db, "inference", payload, session["project_id"])
            insert(
                db,
                "requests",
                id=rid,
                kind="inference",
                session_id=key,
                task_id=job["task_id"],
                state="queued",
                cancel_requested=0,
                payload=body.model_dump(),
            )
            return {**job, "request_id": rid}

    @api.get("/requests/{key}")
    def request(key: str):
        with store.transaction(write=False) as db:
            row = db.execute("SELECT * FROM requests WHERE id=?", (key,)).fetchone()
            if not row:
                raise HTTPException(404, "请求不存在")
            return {
                **dict(row),
                "chunks": json.loads(row["chunks"] or "[]"),
                "payload": json.loads(row["payload"]),
            }

    @api.post("/requests/{key}/feedback", status_code=202)
    def review(key: str, body: Review):
        with store.transaction() as db:
            row = db.execute(
                """SELECT r.*,t.project_id,t.payload AS frozen FROM requests r JOIN tasks t ON r.task_id=t.id
                WHERE r.id=? AND r.state='succeeded'""",
                (key,),
            ).fetchone()
            if (
                not row
                or db.execute(
                    "SELECT 1 FROM feedback WHERE request_id=? AND state IN ('queued','succeeded')",
                    (key,),
                ).fetchone()
            ):
                raise HTTPException(409, "没有可供审核的回复")
            fid = insert(
                db,
                "feedback",
                request_id=key,
                state="queued" if body.approve else "rejected",
                decision=body.model_dump(),
            )
            if not body.approve:
                return {"feedback_id": fid}
            job = submit(
                db,
                "feedback",
                {
                    "inputs": json.loads(row["frozen"])["inputs"],
                    "request_id": key,
                    "feedback_id": fid,
                    "parameters": {"request_id": key, "feedback_id": fid},
                },
                row["project_id"],
            )
            return {**job, "feedback_id": fid}

    @api.delete("/sessions/{key}")
    def close(key: str):
        with store.transaction() as db:
            if db.execute(
                "SELECT 1 FROM requests WHERE session_id=? AND state IN ('queued','running')",
                (key,),
            ).fetchone():
                raise HTTPException(409, "会话仍有活动请求")
            db.execute("UPDATE sessions SET state='closed',updated_at=? WHERE id=?", (now(), key))
            return {"id": key}

    return api
