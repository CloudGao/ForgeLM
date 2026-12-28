import json

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, StrictBool

from ..services.dataset_lake import _text
from ..services.lake_assets import _records
from .catalog import exact
from .control import insert, now

PROGRAMS = {
    "initialize",
    "merge",
    "inference",
    "train",
    "evaluate",
    "tokenizer",
    "encode",
    "quantize",
    "release",
    "generate",
}


class Registration(BaseModel):
    code_version_id: str
    name: str = Field(min_length=1)
    entrypoint: str
    capabilities: list[str] = Field(min_length=1)
    trusted: StrictBool


def program(db, kind, inputs, params=None):
    ids = [i["version_id"] for i in inputs if i["family"] == "C"]
    if len(ids) != 1:
        raise HTTPException(422, "需要指定一个已信任的代码版本")
    rows = db.execute(
        "SELECT * FROM extensions WHERE code_version_id=? AND kind='executor' AND trusted AND enabled",
        (ids[0],),
    ).fetchall()
    rows = [r for r in rows if kind in json.loads(r["capabilities"])]
    if len(rows) != 1:
        raise HTTPException(409, "当前代码版本没有唯一可用的受信任执行器")
    if kind == "train":
        mode = (params or {}).get("performance_mode", "auto")
        if mode not in ("auto", "off"):
            raise HTTPException(422, "训练性能调优只支持 auto 或 off")
        if mode == "auto" and "autotune" not in json.loads(rows[0]["capabilities"]):
            raise HTTPException(422, "自动调优需要具备 autotune 能力的训练入口")
    return {
        "extension_id": rows[0]["id"],
        "entrypoint": rows[0]["entrypoint"],
        "protocol": rows[0]["protocol"],
    }


def router(store):
    api = APIRouter(prefix="/api")

    @api.post("/extensions")
    def register(body: Registration):
        if not set(body.capabilities) <= PROGRAMS | {"autotune"} or not body.entrypoint.endswith(".py"):
            raise HTTPException(422, "不支持的执行器")
        with store.transaction() as db:
            exact("C", body.code_version_id)
            if not _records(f"""SELECT id FROM lake.code_files WHERE code_version_id={_text(body.code_version_id)}
                         AND role='source' AND path={_text(body.entrypoint)}"""):
                raise HTTPException(422, "入口文件不存在")
            key = insert(
                db,
                "extensions",
                kind="executor",
                external_key=body.name,
                code_version_id=body.code_version_id,
                protocol="forgelm.v2.json",
                entrypoint=body.entrypoint,
                components=[],
                config_schema={},
                capabilities=body.capabilities,
                trusted=int(body.trusted),
                enabled=int(body.trusted),
            )
            insert(
                db,
                "audit",
                action="register",
                actor="local",
                subject_kind="extension",
                subject_id=key,
                detail=body.model_dump(),
                occurred_at=now(),
            )
            return {"id": key}

    @api.get("/extensions")
    def extensions():
        with store.transaction(write=False) as db:
            return db.execute("SELECT * FROM extensions").fetchall()

    @api.delete("/extensions/{key}")
    def disable(key: str):
        with store.transaction() as db:
            db.execute(
                "UPDATE extensions SET trusted=0,enabled=0,updated_at=? WHERE id=?", (now(), key)
            )
            insert(
                db,
                "audit",
                action="revoke",
                actor="local",
                subject_kind="extension",
                subject_id=key,
                detail={},
                occurred_at=now(),
            )
            return {"id": key}

    return api
