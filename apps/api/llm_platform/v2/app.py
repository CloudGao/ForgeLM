import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from ..config import get_settings
from ..services.dataset_lake import lake
from . import annotations, catalog, deployments, extensions, flows, gates, jobs, lineage, sessions
from .control import Control
from .runtime import Runtime


def create_app():
    root = get_settings().ducklake_root
    if not root or not Path(root).is_absolute():
        raise ValueError("Set LLM_PLATFORM_DUCKLAKE_ROOT to an absolute V2 lake directory")
    store = Control(Path(root).parent / "control.db")

    runtime = Runtime(store)

    @asynccontextmanager
    async def lifespan(app):
        try:
            lake.query("SELECT 1;")
            runtime.start()
            try:
                yield
            finally:
                runtime.close()
        finally:
            lake.close()

    app = FastAPI(title="ForgeLM 2.0", lifespan=lifespan)
    app.state.control = store
    app.include_router(catalog.router(store))
    app.include_router(deployments.router(store))
    app.include_router(annotations.router(store))
    app.include_router(jobs.router(runtime))
    app.include_router(lineage.router(store))
    app.include_router(gates.router(store))
    app.include_router(sessions.router(store))
    app.include_router(flows.router(store))
    app.include_router(extensions.router(store))

    @app.exception_handler(sqlite3.IntegrityError)
    async def conflict(request, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": "2.0", "worker": runtime.thread.is_alive()}

    web = Path(__file__).resolve().parents[3] / "web" / "dist-v2"
    if web.is_dir():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app
