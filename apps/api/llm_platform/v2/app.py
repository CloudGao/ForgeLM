import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from ..config import get_settings
from ..services.dataset_lake import lake
from . import catalog
from .control import Control


def create_app():
    root = get_settings().ducklake_root
    if not root or not Path(root).is_absolute():
        raise ValueError("Set LLM_PLATFORM_DUCKLAKE_ROOT to an absolute V2 lake directory")
    store = Control(Path(root).parent / "control.db")

    @asynccontextmanager
    async def lifespan(app):
        try:
            lake.query("SELECT 1;")
            yield
        finally:
            lake.close()

    app = FastAPI(title="ForgeLM 2.0", lifespan=lifespan)
    app.state.control = store
    app.include_router(catalog.router(store))

    @app.exception_handler(sqlite3.IntegrityError)
    async def conflict(request, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    return app
