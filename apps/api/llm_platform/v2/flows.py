"""Revision, instance and DAG control. Edges select a precise node output."""

import json
import math
from graphlib import CycleError, TopologicalSorter
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from .catalog import Family
from .control import encode, insert, now
from .extensions import PROGRAMS, program
from .publication import digest, ref


class Input(BaseModel):
    family: Family
    role: str = Field(min_length=1)
    version_id: str | None = None
    node: str | None = None
    ordinal: int = Field(0, ge=0)

    @model_validator(mode="after")
    def check(self):
        if bool(self.version_id) == bool(self.node):
            raise ValueError("Select exactly one version or upstream node")
        return self


class Node(BaseModel):
    key: str = Field(min_length=1)
    kind: Literal[
        "clean",
        "convert",
        "split",
        "mixture",
        "view",
        "train",
        "evaluate",
        "encode",
        "quantize",
        "tokenizer",
        "generate",
        "release",
        "analyze",
        "compare",
        "initialize",
        "merge",
    ]
    inputs: list[Input] = Field(min_length=1)
    parameters: dict = Field(default_factory=dict)
    revision_id: str | None = None


class Graph(BaseModel):
    nodes: list[Node] = Field(min_length=1)
    variables: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def check(self):
        edges = {n.key: {i.node for i in n.inputs if i.node} for n in self.nodes}
        if len(edges) != len(self.nodes) or any(
            set(deps) - edges.keys() for deps in edges.values()
        ):
            raise ValueError("Missing or repeated node")
        try:
            list(TopologicalSorter(edges).static_order())
        except CycleError as exc:
            raise ValueError("Cyclic workflow") from exc
        return self


class Definition(BaseModel):
    name: str = Field(min_length=1)
    kind: Literal[
        "workflow",
        "clean",
        "convert",
        "split",
        "mixture",
        "train",
        "evaluate",
        "encode",
        "quantize",
        "tokenizer",
        "generate",
        "release",
        "analyze",
        "compare",
        "initialize",
        "merge",
        "labels",
        "template",
        "view",
    ]
    project_id: str | None = None


class Revision(BaseModel):
    spec: dict
    publish: bool = True


class Instance(BaseModel):
    project_id: str
    revision_id: str
    name: str = Field(min_length=1)


def revision(db, key, project, kind):
    row = db.execute(
        """SELECT r.* FROM revisions r JOIN definitions d ON r.definition_id=d.id
        WHERE r.id=? AND d.enabled AND r.locked AND d.kind=? AND (d.project_id IS NULL OR d.project_id=?)""",
        (key, kind, project),
    ).fetchone()
    if not row:
        raise HTTPException(409, "修订不可用或项目不匹配")
    return json.loads(row["spec"])


def validate_mixture(node):
    params = node.parameters
    count = len(node.inputs)
    weights = params.get("weights")
    ranges = params.get("selections", [{}] * count)

    def integer(value):
        return type(value) is int and -(2**63) <= value < 2**63

    if (
        any(i.family != "D" for i in node.inputs)
        or not isinstance(weights, list)
        or len(weights) != count
        or not all((integer(x) or type(x) is float) and math.isfinite(x) and x > 0 for x in weights)
        or not math.isfinite(sum(weights))
        or not integer(params.get("seed"))
        or not isinstance(ranges, list)
        or len(ranges) != count
        or not all(isinstance(r, dict) for r in ranges)
        or any(type(params.get(k, False)) is not bool for k in ("materialize", "supervised"))
    ):
        raise HTTPException(422, "混合需要逐项对应的数据来源、正权重、选区和整数种子")
    if params.get("materialize"):
        rows = params.get("row_count")
        if (
            not integer(rows)
            or rows <= 0
            or any(
                set(r) - {"offset", "limit"}
                or not integer(r.get("offset", 0))
                or r.get("offset", 0) < 0
                or not integer(r.get("limit", 1))
                or r.get("limit", 1) <= 0
                for r in ranges
            )
        ):
            raise HTTPException(422, "物化混合需要正行数、非负偏移和正选区长度")


def freeze(db, graph, project):
    from .runtime import validate

    producers = {n.key: n.kind for n in graph.nodes}
    for node in graph.nodes:
        for i in node.inputs:
            if not i.node:
                continue
            upstream = producers[i.node]
            family = {
                "tokenizer": "M",
                "train": "M",
                "initialize": "M",
                "merge": "M",
                "compare": None,
                "quantize": "M",
                "release": "M",
                "evaluate": None,
                "analyze": None,
            }.get(upstream, "D")
            if i.family != family or i.ordinal >= (2 if upstream == "split" else 1):
                raise HTTPException(422, "上游输出类型或序号不匹配")
        if node.revision_id:
            node.parameters = revision(db, node.revision_id, project, node.kind)
        if node.kind == "encode" and (template := node.parameters.get("template_revision_id")):
            node.parameters["template"] = revision(db, template, project, "template")
        if node.kind == "mixture":
            validate_mixture(node)
        families = {i.family for i in node.inputs}
        required = {
            "clean": "D",
            "convert": "D",
            "split": "D",
            "mixture": "D",
            "view": "D",
            "train": "DC",
            "evaluate": "MDC",
            "encode": "DM",
            "quantize": "M",
            "tokenizer": "D",
            "generate": "M",
            "release": "M",
            "analyze": "D",
            "compare": "M",
            "initialize": "C",
            "merge": "MC",
        }
        if node.kind in ("merge", "compare") and sum(i.family == "M" for i in node.inputs) < 2:
            raise HTTPException(422, "合并或比较需要至少两个模型输入")
        if not set(required[node.kind]) <= families:
            raise HTTPException(422, f"{node.key} 缺少必需输入")
        direct = [
            ref(i.family, i.version_id, i.role, j)
            for j, i in enumerate(node.inputs)
            if i.version_id
        ]
        validate(db, {"inputs": direct}, project)
        if node.kind in PROGRAMS:
            program(db, node.kind, direct, node.parameters)
    return graph.model_dump()


def validate_training(refs, params, project):
    from ..services.lake_assets import members
    from .catalog import exact

    recovery = [r["version_id"] for r in refs if r["family"] == "M" and r["role"] == "recovery"]
    if not recovery and not params.get("resume"):
        return
    if len(recovery) != 1 or not params.get("resume") or not params.get("engine"):
        raise HTTPException(422, "续训需要指定引擎和唯一恢复点")
    model = exact("M", recovery[0], project)
    if (
        model["kind"] != "recovery"
        or model["config"].get("execution", {}).get("engine") != params["engine"]
    ):
        raise HTTPException(409, "恢复点与当前训练引擎不兼容")
    if not {"weight", "optimizer"} <= {m["role"] for m in members("M", recovery[0])}:
        raise HTTPException(409, "优化器状态不完整，只能加载权重")


def advance(db, run_id):
    from .runtime import submit

    run = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    nodes = {
        r["node_key"]: r for r in db.execute("SELECT * FROM node_runs WHERE run_id=?", (run_id,))
    }
    if any(n["state"] in ("running", "queued") for n in nodes.values()):
        return
    if any(n["state"] == "cancelled" for n in nodes.values()):
        db.execute(
            "UPDATE runs SET state='cancelled',ended_at=?,updated_at=? WHERE id=?",
            (now(), now(), run_id),
        )
        return
    if any(n["state"] == "failed" for n in nodes.values()):
        db.execute(
            "UPDATE runs SET state='failed',ended_at=?,updated_at=? WHERE id=?",
            (now(), now(), run_id),
        )
        return
    if all(n["state"] == "succeeded" for n in nodes.values()):
        summary = {k: json.loads(n["outputs"]) for k, n in nodes.items()}
        db.execute(
            "UPDATE runs SET state='succeeded',summary=?,ended_at=?,updated_at=? WHERE id=?",
            (encode(summary), now(), now(), run_id),
        )
        return
    for n in nodes.values():
        if n["state"] != "waiting":
            continue
        spec = json.loads(n["config"])
        if any(i["node"] and nodes[i["node"]]["state"] != "succeeded" for i in spec["inputs"]):
            continue
        refs = []
        for i in spec["inputs"]:
            key = i["version_id"]
            if i["node"]:
                outputs = json.loads(nodes[i["node"]]["outputs"])
                matches = [
                    o
                    for o in outputs
                    if o["ordinal"] == i["ordinal"] and o["family"] == i["family"]
                ]
                if len(matches) != 1:
                    raise HTTPException(409, "上游没有指定输出")
                key = matches[0]["version_id"]
            refs.append(ref(i["family"], key, i["role"], len(refs)))
        payload = {
            "inputs": refs,
            "parameters": spec["parameters"],
            "revision_id": spec["revision_id"],
            "name": n["node_key"],
        }
        if n["kind"] == "encode":
            from ..services.dataset_lake import _text
            from ..services.lake_assets import _records
            from .catalog import exact

            tokens = [i for i in refs if i["family"] == "M" and i["role"] == "tokenizer"]
            if (
                len(tokens) != 1
                or exact("M", tokens[0]["version_id"], run["project_id"])["kind"] != "tokenizer"
            ):
                raise HTTPException(422, "编码要求唯一分词器版本")
            encoding = digest([refs, payload["parameters"], run["project_id"]])
            payload["encoding_key"] = encoding
            matches = _records(f"""SELECT v.id FROM lake.dataset_versions v JOIN lake.datasets d ON d.id=v.dataset_id
                WHERE v.encoding_key={_text(encoding)} AND v.kind='corpus' AND v.state='ready' AND NOT d.archived
                AND EXISTS (SELECT 1 FROM lake.dataset_files f WHERE f.dataset_version_id=v.id AND f.role='tokens')
                ORDER BY v.created_at LIMIT 1""")
            if matches:
                output = ref("D", matches[0]["id"], "corpus", 0)
                db.execute(
                    "UPDATE node_runs SET state='succeeded',inputs=?,outputs=?,decision=?,updated_at=? WHERE id=?",
                    (
                        encode(refs),
                        encode([output]),
                        encode({"reused_version": matches[0]["id"]}),
                        now(),
                        n["id"],
                    ),
                )
                return advance(db, run_id)
        if n["kind"] == "train":
            validate_training(refs, payload["parameters"], run["project_id"])
        if n["kind"] == "release":
            from .gates import require_gate

            require_gate(db, run["project_id"], refs, payload["parameters"])
        if n["kind"] in PROGRAMS:
            payload["program"] = program(db, n["kind"], refs, payload["parameters"])
            payload["project_id"] = run["project_id"]
        submit(db, n["kind"], payload, run["project_id"], run=run_id, node=n["id"])
        db.execute(
            "UPDATE node_runs SET state='queued',inputs=?,updated_at=? WHERE id=?",
            (encode(refs), now(), n["id"]),
        )


def completed(db, task, state, result, error):
    run = task["run_id"]
    db.execute(
        "UPDATE node_runs SET state=?,outputs=?,error=?,ended_at=?,updated_at=? WHERE id=?",
        (state, encode(result.get("outputs", [])), error, now(), now(), task["node_run_id"]),
    )
    db.execute("SAVEPOINT next_nodes")
    try:
        advance(db, run)
        db.execute("RELEASE next_nodes")
    except HTTPException as exc:
        db.execute("ROLLBACK TO next_nodes")
        db.execute("RELEASE next_nodes")
        db.execute(
            "UPDATE runs SET state='failed',error=?,ended_at=?,updated_at=? WHERE id=?",
            (encode({"message": exc.detail}), now(), now(), run),
        )


def router(store):
    api = APIRouter(prefix="/api")

    @api.get("/definitions")
    def definitions(project_id: str, kind: str):
        with store.transaction(write=False) as db:
            rows = db.execute(
                """SELECT d.*,r.spec FROM definitions d LEFT JOIN revisions r ON r.id=d.current_revision_id
                WHERE (d.project_id=? OR d.project_id IS NULL) AND d.kind=? AND d.enabled ORDER BY d.created_at DESC""",
                (project_id, kind),
            )
            return [{**dict(row), "spec": json.loads(row["spec"] or "{}")} for row in rows]

    @api.get("/instances")
    def instances(project_id: str):
        with store.transaction(write=False) as db:
            return db.execute(
                "SELECT * FROM instances WHERE project_id=? ORDER BY created_at DESC", (project_id,)
            ).fetchall()

    @api.get("/runs")
    def runs(project_id: str):
        with store.transaction(write=False) as db:
            return db.execute(
                "SELECT * FROM runs WHERE project_id=? AND kind='workflow' ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()

    @api.put("/instances/{key}")
    def edit(key: str, graph: Graph):
        with store.transaction() as db:
            if db.execute(
                "SELECT 1 FROM runs WHERE instance_id=? AND state IN ('queued','running','paused')",
                (key,),
            ).fetchone():
                raise HTTPException(409, "当前实例仍在运行")
            spec = graph.model_dump()
            if not db.execute(
                "UPDATE instances SET graph=?,digest=?,updated_at=? WHERE id=? AND locked=0",
                (encode(spec), digest(spec), now(), key),
            ).rowcount:
                raise HTTPException(409, "实例不可编辑")
            return {"id": key}

    @api.post("/definitions")
    def define(body: Definition):
        with store.transaction() as db:
            return {"id": insert(db, "definitions", **body.model_dump(), enabled=1)}

    @api.post("/definitions/{key}/revisions")
    def revise(key: str, body: Revision):
        with store.transaction() as db:
            definition = db.execute("SELECT * FROM definitions WHERE id=?", (key,)).fetchone()
            if not definition:
                raise HTTPException(404, "定义不存在")
            if definition["kind"] == "workflow":
                try:
                    body.spec = Graph.model_validate(body.spec).model_dump()
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
            no = db.execute(
                "SELECT coalesce(max(revision),0)+1 FROM revisions WHERE definition_id=?", (key,)
            ).fetchone()[0]
            rid = insert(
                db,
                "revisions",
                definition_id=key,
                revision=no,
                previous_id=definition["draft_revision_id"] or definition["current_revision_id"],
                state="published" if body.publish else "draft",
                spec=body.spec,
                digest=digest(body.spec),
                locked=int(body.publish),
            )
            db.execute(
                "UPDATE definitions SET current_revision_id=?,draft_revision_id=?,updated_at=? WHERE id=?",
                (
                    rid if body.publish else definition["current_revision_id"],
                    None if body.publish else rid,
                    now(),
                    key,
                ),
            )
            return {"id": rid, "revision": no}

    @api.post("/instances")
    def instance(body: Instance):
        with store.transaction() as db:
            graph = revision(db, body.revision_id, body.project_id, "workflow")
            return {
                "id": insert(
                    db,
                    "instances",
                    **body.model_dump(),
                    graph=graph,
                    digest=digest(graph),
                    state="ready",
                    locked=0,
                )
            }

    @api.post("/instances/{key}/runs", status_code=202)
    def start(key: str):
        with store.transaction() as db:
            item = db.execute(
                "SELECT * FROM instances WHERE id=? AND state='ready'", (key,)
            ).fetchone()
            if not item:
                raise HTTPException(409, "实例不可用")
            graph = freeze(db, Graph.model_validate_json(item["graph"]), item["project_id"])
            no = db.execute(
                "SELECT coalesce(max(run_no),0)+1 FROM runs WHERE instance_id=?", (key,)
            ).fetchone()[0]
            run = insert(
                db,
                "runs",
                project_id=item["project_id"],
                kind="workflow",
                instance_id=key,
                revision_id=item["revision_id"],
                run_no=no,
                state="queued",
                config=graph,
                progress={},
                summary={},
            )
            for node in graph["nodes"]:
                insert(
                    db,
                    "node_runs",
                    run_id=run,
                    node_key=node["key"],
                    kind=node["kind"],
                    state="waiting",
                    config=node,
                    inputs=[],
                    outputs=[],
                )
            advance(db, run)
            return {"run_id": run}

    @api.get("/runs/{key}")
    def detail(key: str):
        with store.transaction(write=False) as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (key,)).fetchone()
            if not row:
                raise HTTPException(404, "运行不存在")
            return {
                "run": dict(row),
                "nodes": [
                    dict(n) for n in db.execute("SELECT * FROM node_runs WHERE run_id=?", (key,))
                ],
                "tasks": [
                    dict(t)
                    for t in db.execute(
                        "SELECT id,observed,error FROM tasks WHERE run_id=?", (key,)
                    )
                ],
            }

    return api
