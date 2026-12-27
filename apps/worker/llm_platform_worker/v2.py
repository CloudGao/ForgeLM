"""Local V2 executor. It receives resolved inputs and never opens a catalog."""

import hashlib
import json
import os
from pathlib import Path

from .adapters.dataset_viewer import _format_family, _source_expression, execute_dataset_query


def fingerprint(files):
    sha = hashlib.sha256()
    for part in files:
        with Path(part["source"]).open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        sha.update(json.dumps([part["role"], part["name"], checksum]).encode())
    return sha.hexdigest()


def inspect_data(parts):
    import duckdb

    count = 0
    schema = {}
    complete = True
    with duckdb.connect() as db:
        for part in parts:
            path = Path(part["source"])
            family = _format_family(Path(part["name"]))
            if not family:
                complete = False
                continue
            expr = _source_expression(family, [Path(part["name"])], [path])
            part["rows"] = db.execute(f"SELECT count(*) FROM {expr}").fetchone()[0]
            count += part["rows"]
            for name, kind, *_ in db.execute(f"DESCRIBE SELECT * FROM {expr}").fetchall():
                schema.setdefault(name, kind)
    return {"schema_spec": schema, "row_count": count if complete else None}


def execute(kind, payload, workspace, resolved):
    work = Path(workspace)
    if kind == "preview":
        return execute_dataset_query(
            input_path=work,
            temp_dir=work,
            lake_paths=resolved["sources"],
            native_identity=True,
            get_desired_state=lambda: "cancelled" if (work / ".cancel").exists() else "running",
            label_snapshot_path=Path(resolved["labels"]) if resolved.get("labels") else None,
            logical_files=list(resolved["sources"]),
            record_manifest_path=Path(resolved["manifest"]) if resolved["manifest"] else None,
            timeout_seconds=30,
            **payload["parameters"],
        )
    if kind == "git_import":
        from .v2_git import materialize

        return materialize(payload, work)
    if kind == "import":
        out = payload["output"].copy()
        files = []
        for path in sorted((work / "input").rglob("*")):
            if path.is_file():
                role, *name = path.relative_to(work / "input").parts
                files.append(dict(source=str(path), name="/".join(name), role=role))
        if not files or fingerprint(files) != payload["source_digest"]:
            raise ValueError("Frozen import changed")
        if out["family"] == "D":
            out["meta"] = inspect_data(files)
        out.update(files=files, digest=payload["source_digest"])
        return {"outputs": [out], "environment": {"pid": os.getpid()}}
    if kind == "deployment":
        from .v2_program import deployment

        return deployment(payload, work, resolved)
    if kind == "feedback":
        work.mkdir(parents=True, exist_ok=True)
        path = work / "feedback.jsonl"
        path.write_text(json.dumps(payload["sample"], ensure_ascii=False) + "\n", encoding="utf-8")
        files = [dict(name=path.name, source=str(path), role="source", rows=1)]
        return {
            "outputs": [
                dict(
                    family="D",
                    kind="supervised",
                    name="Feedback",
                    role="dataset",
                    files=files,
                    digest=fingerprint(files),
                    meta=inspect_data(files),
                )
            ]
        }
    if "program" in payload:
        from .v2_program import run

        work.mkdir(parents=True, exist_ok=True)
        return run(kind, payload, work, resolved)
    from .v2_nodes import run_node

    work.mkdir(parents=True, exist_ok=True)
    return run_node(kind, payload, work, resolved)
