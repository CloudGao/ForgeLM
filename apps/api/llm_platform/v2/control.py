"""Control-plane transactions. Never attach a lake or run ORM migrations here."""

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

DDL = Path(__file__).with_name("control.sql").read_text(encoding="utf-8")


def now():
    return datetime.now(UTC).isoformat()


def encode(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def insert(db, table, **values):
    # Table and column names are supplied only by domain services.
    stamp = now()
    values.update(created_at=stamp, updated_at=stamp)
    if table != "outbox":
        values.setdefault("id", uuid4().hex)
    args = [encode(v) if isinstance(v, (dict, list)) else v for v in values.values()]
    cur = db.execute(
        f"INSERT INTO {table} ({','.join(values)}) VALUES ({','.join('?' for _ in args)})",
        args,
    )
    return values.get("id", cur.lastrowid)


def schema(db):
    return db.execute(
        "SELECT name,sql FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()


class Control:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(":memory:")) as expected, closing(sqlite3.connect(path)) as db:
            expected.executescript(DDL)
            if not schema(db):
                db.executescript("BEGIN IMMEDIATE;\n" + DDL + "\nCOMMIT;")
            if schema(db) != schema(expected):
                raise ValueError("Incompatible control database, select an empty V2 database")
            if db.execute("PRAGMA foreign_key_check").fetchone():
                raise ValueError("Invalid control database references")
            db.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def transaction(self, *, write=True):
        with closing(sqlite3.connect(self.path, timeout=60)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            if not write:
                db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
