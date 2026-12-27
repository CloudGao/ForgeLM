import re
import sqlite3
from pathlib import Path

import pytest
from llm_platform.v2.control import Control, insert


def test_control_dictionary(tmp_path):
    design = (Path(__file__).parents[2] / "docs/changes/2026-12-26-ducklake-assets.md").read_text(
        encoding="utf-8"
    )
    fields = dict(
        re.findall(
            r"^\| `(\w+)` \| (.*?) \|", design.split("## 2. SQLite")[1].split("### 2.1")[0], re.M
        )
    )
    store = Control(tmp_path / "control.db")
    with store.transaction() as db:
        assert len(fields) == 28
        assert set(fields) == {
            r[0]
            for r in db.execute(
                "SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        for name, spec in fields.items():
            assert [
                (r["name"], r["type"], bool(r["notnull"]), bool(r["pk"]))
                for r in db.execute(f"PRAGMA table_info({name})")
            ] == [
                (key, kind.rstrip("?").replace("JSON", "TEXT"), not kind.endswith("?"), key == "id")
                for key, kind in (col.split() for col in spec.split(", "))
            ]
        a, b = [insert(db, "definitions", kind="workflow", name=n, enabled=1) for n in "ab"]
        rev = insert(
            db,
            "revisions",
            definition_id=a,
            revision=1,
            state="published",
            spec={},
            digest="abc",
            locked=1,
        )
        db.execute("UPDATE definitions SET current_revision_id=? WHERE id=?", (rev, a))
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE definitions SET current_revision_id=? WHERE id=?", (rev, b))
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE revisions SET spec='{}'")
    Control(store.path)


def test_refuse_other_database(tmp_path):
    file = tmp_path / "other.db"
    with sqlite3.connect(file) as db:
        db.execute("CREATE TABLE artifacts(id TEXT)")
    with pytest.raises(ValueError):
        Control(file)
    with sqlite3.connect(file) as db:
        assert db.execute("SELECT name FROM sqlite_schema").fetchall() == [("artifacts",)]
