"""Local consistency checks and quiescent backups. No object-level deletion."""

import json
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from ..config import get_settings
from ..services.dataset_lake import lake
from ..services.lake_assets import _records
from ..services.native_lake import checked_extensions, extension_directory
from .catalog import TABLES
from .control import insert, now


def inventory():
    results = []
    for family, (_, versions, _, members, owner) in TABLES.items():
        rows = _records(f"""SELECT m.{owner} AS id,count(*) AS parts,
                count(*) FILTER(WHERE NOT ducklake_file_verify('lake',m.payload) OR v.id IS NULL) AS broken
                FROM lake.{members} m LEFT JOIN lake.{versions} v ON m.{owner}=v.id GROUP BY m.{owner}""")
        results.extend({"family": family, **r} for r in rows)
    results.extend(
        {"family": "E", **r}
        for r in _records("""SELECT f.experiment_id AS id,count(*) AS parts,
        count(*) FILTER(WHERE NOT ducklake_file_verify('lake',f.payload) OR e.id IS NULL) AS broken
        FROM lake.experiment_files f LEFT JOIN lake.experiments e ON f.experiment_id=e.id GROUP BY f.experiment_id""")
    )
    return results


def backup(store, destination):
    settings = get_settings()
    source = Path(settings.ducklake_root).resolve()
    if destination.resolve().is_relative_to(source) or destination.parent.is_symlink():
        raise ValueError("Invalid backup root")
    lake.close()
    destination.mkdir(parents=True, exist_ok=False)
    try:
        with (
            closing(sqlite3.connect(store.path)) as src,
            closing(sqlite3.connect(destination / "control.db")) as dst,
        ):
            src.backup(dst)
            if dst.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("SQLite backup verification failed")
        shutil.copytree(source, destination / "lake")
        runtime = destination / "runtime"
        runtime.mkdir()
        config = {"lake": "lake"}
        if os.name == "nt":
            folder = extension_directory()
            for path in checked_extensions(folder):
                shutil.copy2(path, runtime / path.name)
            for license_path in folder.glob("LICENSE*.txt"):
                shutil.copy2(license_path, runtime / license_path.name)
            checked_extensions(runtime.resolve())
            config["extensions"] = "runtime"
        else:
            from ..services.linux_lake import library_path

            library = library_path()
            shutil.copy2(library, runtime / library.name)
            config["library"] = "runtime/" + library.name
        (destination / "configuration.json").write_text(json.dumps(config), encoding="utf-8")
        (destination / "COMPLETE").write_text(now(), encoding="utf-8")
    except BaseException:
        if (
            destination.resolve().parent == destination.parent.resolve()
            and not destination.is_symlink()
        ):
            shutil.rmtree(destination)
        raise


def router(store):
    api = APIRouter(prefix="/api/maintenance")

    @api.post("/verify")
    def verify():
        with store.transaction() as db, lake.lock:
            rows = inventory()
            broken = sum(row["broken"] for row in rows)
            summary = {"versions": len(rows), "broken": broken}
            key = insert(
                db,
                "maintenance",
                kind="verify",
                state="failed" if broken else "succeeded",
                scope={},
                policy={},
                summary=summary,
            )
            for row in rows:
                if row["broken"]:
                    insert(
                        db,
                        "maintenance_items",
                        maintenance_id=key,
                        kind=row["family"],
                        subject_id=row["id"],
                        state="failed",
                        detail=row,
                    )
            insert(
                db,
                "audit",
                action="verify",
                actor="local",
                subject_kind="maintenance",
                subject_id=key,
                detail=summary,
                occurred_at=now(),
            )
            return {"id": key, **summary}

    @api.post("/backup")
    def create():
        key = uuid4().hex
        with store.transaction() as db, lake.exclusive():
            if db.execute(
                "SELECT id FROM tasks WHERE observed IN ('running','queued','paused')"
            ).fetchone():
                raise HTTPException(409, "备份前请等待所有活动任务结束")
            directory = store.path.parent / "backups" / key
            try:
                backup(store, directory)
            except (OSError, ValueError, sqlite3.Error) as exc:
                raise HTTPException(503, "无法完成备份") from exc
            summary = {"directory": str(directory)}
            insert(
                db,
                "maintenance",
                id=key,
                kind="backup",
                scope={},
                policy={},
                state="succeeded",
                summary=summary,
            )
            insert(
                db,
                "audit",
                action="backup",
                actor="local",
                subject_kind="maintenance",
                subject_id=key,
                detail=summary,
                occurred_at=now(),
            )
            return {"id": key, **summary}

    return api
