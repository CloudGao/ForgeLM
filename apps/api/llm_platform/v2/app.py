import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from ..config import get_settings
from ..services.control_plane import control_plane_status, submit_restart_request
from ..services.dataset_lake import SCHEMA, lake
from . import (
    annotations,
    catalog,
    deployments,
    extensions,
    flows,
    gates,
    jobs,
    lineage,
    maintenance,
    sessions,
)
from .control import Control
from .runtime import Runtime


def check_lake():
    # Let the same native engine normalize nested types and column nullability.
    ddl = SCHEMA.read_text(encoding="utf-8-sig").replace(
        "CREATE TABLE lake.", "CREATE TABLE contract."
    )
    with lake.lock:
        try:
            differences = lake.query(f"""
                BEGIN;
                CREATE SCHEMA contract;
                {ddl}
                WITH cols AS (
                    SELECT database_name,table_name,column_name,data_type,is_nullable
                    FROM duckdb_columns()
                    WHERE (database_name='lake' AND schema_name='main')
                       OR (database_name=current_database() AND schema_name='contract')
                )
                SELECT table_name,column_name FROM cols GROUP BY table_name,column_name,data_type,is_nullable
                    HAVING count(DISTINCT database_name)<>2;
                """)
        finally:
            lake.rollback()
    if differences:
        raise ValueError(f"Unexpected DuckLake schema: {differences[:5]}")


def create_app():
    root = get_settings().ducklake_root
    if not root or not Path(root).is_absolute():
        raise ValueError("Set LLM_PLATFORM_DUCKLAKE_ROOT to an absolute V2 lake directory")
    store = Control(Path(root).parent / "control.db")

    runtime = Runtime(store)

    @asynccontextmanager
    async def lifespan(app):
        try:
            check_lake()
            runtime.start()
            try:
                yield
            finally:
                runtime.close()
        finally:
            lake.close()

    app = FastAPI(title="ForgeLM 2.0", version="2.0.0", lifespan=lifespan)
    app.state.control = store
    app.include_router(catalog.router(store))
    app.include_router(deployments.router(store))
    app.include_router(annotations.router(store))
    app.include_router(jobs.router(runtime))
    app.include_router(maintenance.router(store))
    app.include_router(lineage.router(store))
    app.include_router(gates.router(store))
    app.include_router(sessions.router(store))
    app.include_router(flows.router(store))
    app.include_router(extensions.router(store))

    @app.exception_handler(sqlite3.IntegrityError)
    async def conflict(request, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.get("/api/control-plane")
    def status(request: Request):
        return control_plane_status(
            server_attached=hasattr(request.app.state, "control_plane_server")
        )

    @app.post("/api/control-plane/restart", status_code=202)
    def restart(request: Request, body: dict, background: BackgroundTasks):
        if not request.client or request.client.host not in ("127.0.0.1", "::1", "testclient"):
            raise HTTPException(403, "仅允许本机重启")
        if not status(request)["restart_supported"]:
            raise HTTPException(409, "当前实例不受 Supervisor 管理")
        with store.transaction() as db:
            if db.execute("SELECT 1 FROM tasks WHERE observed IN ('running','queued')").fetchone():
                raise HTTPException(409, "请等待活动任务结束")
            result = submit_restart_request(str(body.get("reason", "requested")))
        background.add_task(setattr, request.app.state.control_plane_server, "should_exit", True)
        return {"accepted": True, **result}

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": "2.0.0", "worker": runtime.thread.is_alive()}

    web = Path(__file__).resolve().parents[3] / "web" / "dist-v2"
    if web.is_dir():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app
