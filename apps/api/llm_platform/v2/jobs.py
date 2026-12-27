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


class Preview(BaseModel):
    sql: str = Field("", max_length=20000)
    split: str = ""
    offset: int = Field(0, ge=0)
    limit: int = Field(50, ge=1, le=500)
    search: str = ""


def router(runtime):
    api = APIRouter(prefix="/api")
    store = runtime.store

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
        except BaseException:
            shutil.rmtree(work)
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
