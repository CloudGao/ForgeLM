"""Resolve edges from experiment references, keeping repeated input ordinals."""

import json
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from ..services.dataset_lake import _text, lake
from ..services.lake_assets import _records
from .catalog import TABLES, Family, exact
from .control import insert
from .flows import Graph, advance, freeze


class Rerun(BaseModel):
    from_nodes: list[str] | None = None


def trace(family, key, direction, limit):
    origin, target = ("outputs", "inputs") if direction == "upstream" else ("inputs", "outputs")
    nodes = {}
    edges = []
    expanded = set()

    def visit(f, k, path):
        identity = (f, k)
        if identity in path:
            return "cycle"
        if identity in expanded:
            return None
        if f not in TABLES or not k:
            return "missing"
        table = TABLES[f][1]
        rows = _records(f"SELECT id,kind,version FROM lake.{table} WHERE id={_text(k)}")
        nodes[identity] = {
            "family": f,
            "version_id": k,
            "missing": not rows,
            **(rows[0] if rows else {}),
        }
        if len(path) >= limit:
            return "depth"
        expanded.add(identity)
        facts = _records(f"""SELECT e.id,e.kind,e.{target} AS refs FROM lake.experiments e
            WHERE EXISTS(SELECT 1 FROM unnest(e.{origin}) t(r)
            WHERE r.family={_text(f)} AND r.version_id={_text(k)})""")
        for fact in facts:
            for item in fact["refs"]:
                edge = {"at": k, "experiment_id": fact["id"], "kind": fact["kind"], "ref": item}
                edges.append(edge)
                boundary = visit(item["family"], item["version_id"], path + (identity,))
                if boundary:
                    edge["boundary"] = boundary
        return "missing" if not rows else None

    with lake.snapshot():
        visit(family, key, ())
    return {"nodes": list(nodes.values()), "edges": edges, "direction": direction}


def router(store):
    api = APIRouter(prefix="/api")

    @api.get("/lineage/{family}/{version}")
    def lineage(
        family: Family,
        version: str,
        direction: Literal["upstream", "downstream"] = "upstream",
        depth: int = Query(8, ge=1, le=32),
    ):
        return trace(family, version, direction, depth)

    @api.post("/runs/{key}/rerun", status_code=202)
    def rerun(key: str, body: Rerun):
        with store.transaction() as db:
            prior = db.execute(
                "SELECT * FROM runs WHERE id=? AND kind='workflow' AND state IN ('succeeded','failed')",
                (key,),
            ).fetchone()
            if not prior:
                raise HTTPException(409, "只能重跑已结束的工作流")
            previous = {
                n["node_key"]: n
                for n in db.execute("SELECT * FROM node_runs WHERE run_id=?", (key,))
            }
            selected = set(previous if body.from_nodes is None else body.from_nodes)
            if not selected or not selected <= previous.keys():
                raise HTTPException(422, "请求的节点不存在")
            graph = Graph.model_validate_json(prior["config"])
            frozen = freeze(db, graph, prior["project_id"])
            selected.update(k for k, n in previous.items() if n["state"] != "succeeded")
            while True:
                downstream = {
                    n.key for n in graph.nodes if any(i.node in selected for i in n.inputs)
                }
                if downstream <= selected:
                    break
                selected.update(downstream)
            number = db.execute(
                "SELECT max(run_no)+1 FROM runs WHERE instance_id=?", (prior["instance_id"],)
            ).fetchone()[0]
            run = insert(
                db,
                "runs",
                project_id=prior["project_id"],
                kind="workflow",
                instance_id=prior["instance_id"],
                revision_id=prior["revision_id"],
                parent_run_id=key,
                run_no=number,
                state="queued",
                config=frozen,
                progress={},
                summary={},
            )
            for name, node in previous.items():
                reuse = name not in selected
                outputs = json.loads(node["outputs"]) if reuse else []
                for item in outputs:
                    exact(item["family"], item["version_id"], prior["project_id"])
                insert(
                    db,
                    "node_runs",
                    run_id=run,
                    node_key=name,
                    kind=node["kind"],
                    state="succeeded" if reuse else "waiting",
                    decision={"reused_from": node["id"]} if reuse else {},
                    config=json.loads(node["config"]),
                    inputs=json.loads(node["inputs"]) if reuse else [],
                    outputs=outputs,
                )
            advance(db, run)
            return {"run_id": run}

    return api
