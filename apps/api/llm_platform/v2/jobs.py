import json
import shutil
from pathlib import PurePosixPath
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from llm_platform_worker.v2 import fingerprint
from pydantic import BaseModel, Field

from ..services.dataset_lake import _text
from ..services.lake_assets import _records
from .catalog import TABLES, Family
from .publication import ref
from .runtime import submit


class GitSource(BaseModel):
    name: str = Field(min_length=1)
    directory: str
    revision: str = Field(default="HEAD", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._/-]*$")
    owner_id: str | None = None


class Preview(BaseModel):
    sql: str = Field("", max_length=20000)
    split: str = ""
    offset: int = Field(0, ge=0)
    limit: int = Field(50, ge=1, le=500)
    search: str = ""


def router(runtime):
    api = APIRouter(prefix="/api")
    store = runtime.store

    @api.post("/imports/git", status_code=202)
    def import_git(body: GitSource):
        import subprocess

        from llm_platform_worker.adapters.code_import import CodeImportAdapter

        try:
            root = CodeImportAdapter._local_path(body.directory)
            if not (root / ".git").exists():
                raise ValueError("Select repository root")
            commit = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(root),
                    "rev-parse",
                    "--verify",
                    "--end-of-options",
                    body.revision + "^{commit}",
                ],
                timeout=15,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            raise HTTPException(422, "无法解析本机 Git 仓库或提交") from exc
        with store.transaction() as db:
            if body.owner_id and not _records(
                f"SELECT id FROM lake.code_sources WHERE id={_text(body.owner_id)} AND NOT archived"
            ):
                raise HTTPException(404, "目标代码来源不存在")
            return submit(
                db,
                "git_import",
                {
                    "repository_path": str(root),
                    "parameters": {"repository": root.name, "commit_ref": commit},
                    "output": {
                        "family": "C",
                        "role": "code",
                        "kind": "git",
                        "name": body.name,
                        "owner_id": body.owner_id,
                    },
                },
            )

    @api.post("/imports", status_code=202)
    def upload(
        family: Annotated[Family, Form()],
        name: Annotated[str, Form(min_length=1)],
        files: Annotated[list[UploadFile], File()],
        roles: Annotated[list[str] | None, Form()] = None,
        owner_id: Annotated[str | None, Form()] = None,
        kind: Annotated[str | None, Form()] = None,
    ):
        defaults = {"D": ("raw", "source"), "M": ("weights", "weight"), "C": ("source", "source")}
        kinds = {
            "D": {"raw", "validation", "supervised"},
            "M": {"weights", "tokenizer", "model"},
            "C": {"source", "plugin", "suite"},
        }
        allowed = {"D": {"source"}, "M": {"weight", "tokenizer", "config"}, "C": {"source", "lock"}}
        kind = kind or defaults[family][0]
        roles = roles or [("tokenizer" if kind == "tokenizer" else defaults[family][1])] * len(
            files
        )
        if kind not in kinds[family] or len(roles) != len(files) or set(roles) - allowed[family]:
            raise HTTPException(422, "文件角色或版本类型不匹配")
        key = uuid4().hex
        work = runtime.root / key
        work.mkdir(parents=True)
        try:
            parts = []
            for role, file in zip(roles, files, strict=True):
                logical = (file.filename or "").replace(chr(92), "/")
                path = PurePosixPath(logical)
                if (
                    not path.name
                    or path.is_absolute()
                    or ":" in logical
                    or ".." in path.parts
                    or path.as_posix() != logical
                ):
                    raise HTTPException(422, "无效文件名")
                target = work / "input" / role / logical
                if target.exists():
                    raise HTTPException(422, "重复文件名")
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    shutil.copyfileobj(file.file, stream)
                parts.append(dict(role=role, name=logical, source=target))
            checksum = fingerprint(sorted(parts, key=lambda p: p["source"]))
            payload = {
                "source_digest": checksum,
                "output": {
                    "family": family,
                    "name": name,
                    "kind": kind,
                    "role": {"D": "dataset", "M": "model", "C": "code"}[family],
                    "owner_id": owner_id,
                },
            }
            if family == "D" and owner_id:
                payload["dataset_id"] = owner_id
            with store.transaction() as db:
                if owner_id and not _records(
                    f"SELECT id FROM lake.{TABLES[family][0]} WHERE id={_text(owner_id)} AND NOT archived"
                ):
                    raise HTTPException(404, "目标不存在")
                return submit(db, "import", payload, key=key)
        except BaseException as exc:
            import errno

            shutil.rmtree(work)
            if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                raise HTTPException(507, "导入暂存空间不足") from exc
            raise

    @api.post("/dataset-versions/{version_id}/preview", status_code=202)
    def preview(version_id: str, body: Preview, project_id: str | None = None):
        with store.transaction() as db:
            return submit(
                db,
                "preview",
                {"inputs": [ref("D", version_id, "dataset", 0)], "parameters": body.model_dump()},
                project_id,
            )

    @api.get("/tasks")
    def tasks():
        with store.transaction(write=False) as db:
            return db.execute(
                "SELECT id,kind,observed,run_id,progress,created_at,updated_at FROM tasks ORDER BY created_at DESC LIMIT 200"
            ).fetchall()

    @api.delete("/tasks/{key}")
    def delete_task(key: str):
        from .control import now

        with store.transaction() as db:
            row = db.execute("SELECT * FROM tasks WHERE id=?", (key,)).fetchone()
            if not row:
                raise HTTPException(404, "任务不存在")
            if row["observed"] not in ("failed", "cancelled", "succeeded"):
                raise HTTPException(409, "当前任务仍在运行")
            db.execute("UPDATE tasks SET active_attempt_id=NULL WHERE id=?", (key,))
            db.execute("UPDATE requests SET task_id=NULL,attempt_id=NULL WHERE task_id=?", (key,))
            db.execute("UPDATE operation_items SET task_id=NULL WHERE task_id=?", (key,))
            for table in ("events", "leases", "attempts"):
                db.execute(f"DELETE FROM {table} WHERE task_id=?", (key,))
            db.execute("DELETE FROM outbox WHERE aggregate_id=? AND topic='task.state'", (key,))
            db.execute("DELETE FROM tasks WHERE id=?", (key,))
            from .control import insert

            insert(
                db,
                "audit",
                action="delete",
                subject_kind="task",
                subject_id=key,
                actor="local",
                detail={},
                occurred_at=now(),
            )
            return {"id": key}

    @api.get("/tasks/{key}")
    def task(key: str):
        with store.transaction(write=False) as db:
            row = db.execute("SELECT * FROM tasks WHERE id=?", (key,)).fetchone()
            if not row:
                raise HTTPException(404, "任务不存在")
            data = dict(row)
            for column in ("payload", "result", "error"):
                if data[column]:
                    data[column] = json.loads(data[column])
            return data

    @api.post("/tasks/{key}/cancel", status_code=202)
    def cancel(key: str):
        from .control import now
        from .runtime import event

        with store.transaction() as db:
            task = db.execute("SELECT * FROM tasks WHERE id=?", (key,)).fetchone()
            if (
                not task
                or task["observed"] not in ("queued", "running")
                or task["kind"] == "deployment"
            ):
                raise HTTPException(409, "当前任务不可取消")
            if task["desired"] != "cancelled":
                db.execute(
                    "UPDATE tasks SET desired='cancelled',state_version=state_version+1,updated_at=? WHERE id=?",
                    (now(), key),
                )
                db.execute(
                    "UPDATE requests SET cancel_requested=1,updated_at=? WHERE task_id=?",
                    (now(), key),
                )
                event(db, key, task["active_attempt_id"], "cancel_requested")
            if task["active_attempt_id"] and task["kind"] != "import":
                work = runtime.root / key / task["active_attempt_id"]
                if not work.resolve().is_relative_to(runtime.root.resolve()):
                    raise HTTPException(409, "无效任务工作区")
                work.mkdir(parents=True, exist_ok=True)
                (work / ".cancel").touch()
            return {"task_id": key, "desired": "cancelled"}

    @api.get("/tasks/{key}/events")
    def events(key: str, after: int = 0):
        with store.transaction(write=False) as db:
            return [
                json.loads(row[0])
                for row in db.execute(
                    "SELECT payload FROM events WHERE task_id=? AND seq>? ORDER BY seq",
                    (key, after),
                )
            ]

    @api.get("/tasks/{key}/stream")
    def stream(key: str, after: int = 0):
        import asyncio

        from fastapi.responses import StreamingResponse

        from .control import encode, now

        async def generate():
            cursor = after
            while True:
                with store.transaction(write=False) as db:
                    task = db.execute("SELECT observed FROM tasks WHERE id=?", (key,)).fetchone()
                    rows = db.execute(
                        "SELECT seq,payload FROM events WHERE task_id=? AND seq>? ORDER BY seq",
                        (key, cursor),
                    ).fetchall()
                for row in rows:
                    cursor = row["seq"]
                    yield f"id: {cursor}\ndata: {encode(json.loads(row['payload']))}\n\n"
                if rows:
                    with store.transaction() as db:
                        db.execute(
                            "UPDATE outbox SET published_at=?,updated_at=? WHERE aggregate_id=? AND topic='task.state' AND published_at IS NULL AND json_extract(payload,'$.seq')<=?",
                            (now(), now(), key, cursor),
                        )
                if not task or task["observed"] in ("failed", "cancelled", "succeeded"):
                    return
                await asyncio.sleep(0.5)

        return StreamingResponse(generate(), media_type="text/event-stream")

    @api.post("/tasks/{key}/retry", status_code=202)
    def retry(key: str):
        from .control import now
        from .runtime import event, validate

        with store.transaction() as db:
            row = db.execute(
                "SELECT * FROM tasks WHERE id=? AND observed='failed'", (key,)
            ).fetchone()
            if not row or row["kind"] in ("import", "deployment", "feedback", "release"):
                raise HTTPException(409, "当前任务不可重试，导入需重新提供源文件")
            payload = json.loads(row["payload"])
            validate(db, payload, None if row["node_run_id"] else row["project_id"])
            stamp = now()
            db.execute(
                """UPDATE tasks SET active_attempt_id=NULL,observed='queued',desired='running',
                started_at=NULL,ended_at=NULL,result=NULL,error=NULL,state_version=state_version+1,updated_at=? WHERE id=?""",
                (stamp, key),
            )
            db.execute(
                "UPDATE runs SET state='queued',error=NULL,ended_at=NULL,updated_at=? WHERE id=?",
                (stamp, row["run_id"]),
            )
            db.execute(
                "UPDATE node_runs SET state='queued',error=NULL,ended_at=NULL,updated_at=? WHERE id=?",
                (stamp, row["node_run_id"]),
            )
            event(db, key, None, "queued")
            return {"task_id": key, "run_id": row["run_id"]}

    @api.get("/tasks/{key}/attempts")
    def attempts(key: str):
        with store.transaction(write=False) as db:
            return db.execute(
                "SELECT * FROM attempts WHERE task_id=? ORDER BY attempt_no", (key,)
            ).fetchall()

    @api.get("/experiments/{key}/files/{member}")
    def evidence(key: str, member: str):
        from fastapi.responses import FileResponse

        from ..services.lake_assets import resolve_member

        path, name = resolve_member("E", key, member)
        return FileResponse(path, filename=name, media_type="application/octet-stream")

    @api.get("/experiments/{key}")
    def experiment(key: str):
        from ..services.lake_assets import members

        rows = _records(f"SELECT * FROM lake.experiments WHERE id={_text(key)}")
        if len(rows) != 1:
            raise HTTPException(404, "实验不存在")
        record = rows[0]
        record["files"] = members("E", key)
        table = record["detail_relation"]
        if table in ("details.training_metrics", "details.evaluations"):
            record["details"] = _records(
                f"SELECT * FROM lake.{table} WHERE experiment_id={_text(key)} ORDER BY 2"
            )
        return record

    @api.get("/experiments")
    def experiments():
        return _records("SELECT * FROM lake.experiments ORDER BY created_at DESC")

    @api.get("/workers")
    def workers():
        with store.transaction(write=False) as db:
            return db.execute(
                "SELECT id,name,hostname,state,heartbeat_at,capabilities FROM workers"
            ).fetchall()

    return api
