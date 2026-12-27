"""One serialized native lake transaction per execution phase."""

import hashlib
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from ..services.dataset_lake import _json, _path, _split_sql, _text, lake
from ..services.lake_assets import _records
from .catalog import TABLES, exact
from .control import encode, now


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def literal(value):
    if value is None:
        return "NULL"
    return _text(value) if isinstance(value, str) else _json(value)


def add(table, fields):
    # All identifiers here come from internal dictionaries.
    columns = ",".join(f'"{c}"' for c in fields)
    values = ",".join(map(literal, fields.values()))
    lake.query(f"INSERT INTO lake.{table} ({columns}) VALUES ({values});")


@contextmanager
def transaction():
    with lake.lock:
        lake.query("BEGIN;")
        try:
            yield
            lake.query("COMMIT;")
        except BaseException:
            if lake.process and lake.process.poll() is None:
                lake.query("ROLLBACK;")
            raise


def members(family, key, files):
    if not files:
        return
    table, column = ("experiment_files", "experiment_id") if family == "E" else TABLES[family][-2:]
    values = []
    seen = set()
    for i, part in enumerate(files):
        role, name, path = part["role"], part["name"], Path(part["source"])
        if (
            (role, name) in seen
            or not name
            or name.startswith("/")
            or ".." in name.split("/")
            or ":" in name
            or chr(92) in name
        ):
            raise ValueError("Invalid or duplicate file member")
        seen.add((role, name))
        rows = int(part["rows"]) if part.get("rows") is not None else "NULL"
        values.append(f"({_text(role)},{_text(name)},{i},{rows},{_text(_path(path))})")
    split = (
        f"CASE WHEN role='source' THEN {_split_sql('path')} END,num_rows," if family == "D" else ""
    )
    lake.query(f"""INSERT INTO lake.{table}
        SELECT uuid()::VARCHAR,{_text(key)},role,path,ordinal,{split}ducklake_file_import('lake',src)
        FROM (VALUES {",".join(values)}) AS parts(role,path,ordinal,num_rows,src);""")


def ref(family, key, role, ordinal):
    return dict(
        family=family, version_id=key, role=role, ordinal=ordinal, original_ref=None, missing=False
    )


def version(out, inputs, producer, project):
    family = out["family"]
    roots, versions, parent, _, _ = TABLES[family]
    root = out.get("owner_id")
    if root:
        rows = _records(f"SELECT * FROM lake.{roots} WHERE id={_text(root)}")
        if len(rows) != 1 or rows[0]["archived"]:
            raise ValueError("Invalid target identity")
    else:
        root = uuid4().hex
        add(
            roots,
            dict(
                id=root,
                name=out["name"],
                description=out.get("description"),
                origin_project_id=project,
                archived=False,
                created_at=now(),
            ),
        )
    number = int(
        lake.query(
            f"SELECT coalesce(max(version),0)+1 FROM lake.{versions} WHERE {parent}={_text(root)};"
        )[0]
    )
    key = uuid4().hex
    meta = out.get("meta", {})
    scoped = project and (family in {"M", "C"} or out["kind"] in {"corpus", "view"})
    if scoped and out.get("owner_id") and rows[0]["origin_project_id"] != project:
        raise ValueError("Invalid project scope")
    fields = {
        "id": key,
        parent: root,
        "version": number,
        "label": out.get("label"),
        "kind": out["kind"],
        "scope": "project" if scoped else "global",
        "state": "ready",
        "digest": out["digest"],
        "producer_id": producer,
        "created_at": now(),
    }
    if family == "D":
        sources = [
            dict(dataset_version_id=r["version_id"], ordinal=i, weight=None, selection={})
            for i, r in enumerate(inputs)
            if r["family"] == "D"
        ]
        fields.update(schema_spec={}, sources=sources, params={})
        allowed = "sources schema_spec row_count token_count tokenizer_version_id template_revision_id encoding_key seq_len seed params"
    elif family == "M":
        fields.update(
            tokenizer_version_id=next(
                (
                    r["version_id"]
                    for r in inputs
                    if r["family"] == "M" and r["role"] == "tokenizer"
                ),
                None,
            ),
            parent_ids=[
                r["version_id"] for r in inputs if r["family"] == "M" and r["role"] != "tokenizer"
            ],
            capabilities=[],
            config={},
            is_best=False,
            is_candidate=False,
            is_official=False,
        )
        allowed = "tokenizer_version_id weight_version_id architecture parameter_count precision step capabilities config"
    else:
        fields.update(manifest={})
        allowed = "repository commit_ref entrypoint protocol manifest"
    if set(meta) - set(allowed.split()):
        raise ValueError("Unknown version attributes")
    fields.update(meta)
    for attr in ("tokenizer_version_id", "weight_version_id"):
        if target := fields.get(attr):
            model = exact("M", target, project)
            if attr == "tokenizer_version_id" and model["kind"] != "tokenizer":
                raise ValueError("Expected tokenizer")
            if attr == "weight_version_id" and any(p["role"] == "weight" for p in out["files"]):
                raise ValueError("Cannot duplicate weights")
    if family == "D" and [s["dataset_version_id"] for s in fields["sources"]] != [
        r["version_id"] for r in inputs if r["family"] == "D"
    ]:
        raise ValueError("Dataset sources disagree with frozen inputs")
    add(versions, fields)
    members(family, key, out["files"])
    if family == "D" and out.get("reuse"):
        if (out["files"] and out["kind"] != "annotated") or out["reuse"] not in [
            s["dataset_version_id"] for s in fields["sources"]
        ]:
            raise ValueError("Invalid shared file source")
        exclude = "AND role!='annotations'" if out["kind"] == "annotated" else ""
        lake.query(f"""INSERT INTO lake.dataset_files
            SELECT uuid()::VARCHAR,{_text(key)},role,path,ordinal+{len(out["files"])},split,row_count,payload
            FROM lake.dataset_files WHERE dataset_version_id={_text(out["reuse"])} {exclude};""")
    lake.query(f"UPDATE lake.{roots} SET default_version_id={_text(key)} WHERE id={_text(root)};")
    return key


def identity(task, phase="final"):
    return encode([task["kind"], task["id"], task["active_attempt_id"], task["node_run_id"], phase])


def committed(task, phase="final"):
    rows = _records(f"SELECT * FROM lake.experiments WHERE identity={_text(identity(task, phase))}")
    if len(rows) > 1:
        raise ValueError("Conflicting execution identities")
    return rows[0] if rows else None


def details(eid, result):
    metrics = result.get("metrics", [])
    answers = result.get("answers", [])
    if not metrics and not answers:
        return None
    if metrics and answers:
        raise ValueError("Mixed experiment detail types")
    lake.query("CREATE SCHEMA IF NOT EXISTS lake.details;")
    if metrics:
        relation = "details.training_metrics"
        lake.query(f"""CREATE TABLE IF NOT EXISTS lake.{relation} (
            experiment_id VARCHAR, seq BIGINT, step BIGINT, name VARCHAR, value DOUBLE, recorded_at TIMESTAMPTZ);""")
        rows = [
            (eid, i, int(m["step"]), str(m["name"]), float(m["value"]), m.get("recorded_at", now()))
            for i, m in enumerate(metrics)
        ]
    else:
        relation = "details.evaluations"
        lake.query(f"""CREATE TABLE IF NOT EXISTS lake.{relation} (
            experiment_id VARCHAR,ordinal BIGINT,sample_key VARCHAR,answer JSON,score DOUBLE,evidence_file_id VARCHAR);""")
        rows = [
            (eid, i, str(a["sample_key"]), encode(a["answer"]), a.get("score"), None)
            for i, a in enumerate(answers)
        ]
    for start in range(0, len(rows), 500):
        values = ",".join(
            "(" + ",".join(map(literal, row)) + ")" for row in rows[start : start + 500]
        )
        lake.query(f"INSERT INTO lake.{relation} VALUES {values};")
    return relation


def publish(task, payload, result, phase="final"):
    outputs = result.get("outputs", [])
    inputs = payload.get("inputs", [])
    outcome = result.get("outcome", "success")
    signatures = [(o["family"], o["role"], i, o["digest"]) for i, o in enumerate(outputs)]
    signature = digest(
        [
            outcome,
            inputs,
            signatures,
            result.get("summary", {}),
            result.get("report_digest"),
            result.get("metrics"),
            result.get("answers"),
        ]
    )
    with transaction():
        existing = committed(task, phase)
        if existing:
            if existing["digest"] != signature:
                raise ValueError("Conflicting replay")
            return existing
        eid = uuid4().hex
        for item in inputs:
            exact(item["family"], item["version_id"], task["project_id"])
        refs = [
            ref(o["family"], version(o, inputs, eid, task["project_id"]), o["role"], i)
            for i, o in enumerate(outputs)
        ]
        params = payload.get("parameters", {})
        snapshot_body = {
            "parameters": params,
            "revision_id": payload.get("revision_id"),
            "outputs": signatures,
        }
        snap = dict(
            id=eid,
            attempt_id=task["active_attempt_id"],
            phase=phase,
            digest=digest(snapshot_body),
            body=snapshot_body,
        )
        add(
            "experiments",
            dict(
                id=eid,
                kind=task["kind"],
                project_id=task["project_id"],
                run_id=task["run_id"],
                node_run_id=task["node_run_id"],
                task_id=task["id"],
                attempt_id=task["active_attempt_id"],
                outcome=outcome,
                started_at=task["started_at"],
                ended_at=now(),
                inputs=inputs,
                outputs=refs,
                parameters=params,
                environment=result.get("environment", {}),
                snapshots=[snap],
                detail_relation=details(eid, result),
                summary=result.get("summary", {}),
                identity=identity(task, phase),
                digest=signature,
                created_at=now(),
            ),
        )
        members("E", eid, result.get("reports", []))
        return committed(task, phase)
