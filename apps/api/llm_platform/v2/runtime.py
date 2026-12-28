"""Single local scheduler. Only the API process owns the native lake connection."""

import json
import logging
import secrets
import shutil
import socket
import threading
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from datetime import UTC, datetime, timedelta
from multiprocessing import get_context
from uuid import uuid4

from fastapi import HTTPException
from llm_platform_worker.v2 import execute

from ..services.dataset_lake import resolve_viewer_files
from ..services.owned_process import WorkerJob, join_worker_job
from .catalog import exact
from .control import encode, insert, now
from .publication import committed, digest, publish

log = logging.getLogger(__name__)
WORKER = "local-v2"
CAPABILITIES = [
    "import",
    "git_import",
    "preview",
    "clean",
    "convert",
    "split",
    "mixture",
    "analyze",
    "compare",
    "initialize",
    "merge",
    "annotate",
    "view",
    "deployment",
    "inference",
    "feedback",
    "tokenizer",
    "encode",
    "train",
    "evaluate",
    "quantize",
    "release",
    "generate",
]


def deadline():
    return (datetime.now(UTC) + timedelta(seconds=30)).isoformat()


def event(db, key, attempt, state):
    seq = db.execute(
        "SELECT coalesce(max(seq),0)+1 FROM events WHERE task_id=?", (key,)
    ).fetchone()[0]
    data = {"task_id": key, "attempt_id": attempt, "seq": seq, "state": state}
    insert(
        db,
        "events",
        task_id=key,
        attempt_id=attempt,
        seq=seq,
        kind="state",
        payload=data,
        occurred_at=now(),
    )
    insert(db, "outbox", topic="task.state", aggregate_id=key, payload=data)


def validate(db, payload, project):
    for item in payload.get("inputs", []):
        family, key = item["family"], item["version_id"]
        v = exact(family, key, project)
        if v["archived"] or v["state"] != "ready":
            raise HTTPException(409, "不可用的输入版本")
        if (
            project
            and not db.execute(
                "SELECT 1 FROM bindings WHERE project_id=? AND family=? AND version_id=?",
                (project, family, key),
            ).fetchone()
        ):
            raise HTTPException(409, "项目未绑定指定版本")


def submit(db, kind, payload, project=None, key=None, run=None, node=None):
    validate(db, payload, None if node else project)
    if not run:
        run = insert(
            db,
            "runs",
            project_id=project,
            kind=kind,
            run_no=1,
            state="queued",
            config=payload,
            progress={},
            summary={},
        )
    key = insert(
        db,
        "tasks",
        id=key or uuid4().hex,
        project_id=project,
        run_id=run,
        node_run_id=node,
        kind=kind,
        title=kind,
        desired="running",
        observed="queued",
        state_version=1,
        progress=0,
        payload=payload,
    )
    event(db, key, None, "queued")
    return {"task_id": key, "run_id": run}


def finish(db, task, result, error=None):
    key, attempt = task["id"], task["active_attempt_id"]
    state = "cancelled" if task["desired"] == "cancelled" else "failed" if error else "succeeded"
    stamp = now()
    error = encode(error) if error else None
    if not db.execute(
        """UPDATE tasks SET observed=?,progress=?,result=?,error=?,state_version=state_version+1,
        ended_at=?,updated_at=? WHERE id=? AND active_attempt_id=? AND observed='running'""",
        (state, 0 if error else 1, encode(result), error, stamp, stamp, key, attempt),
    ).rowcount:
        raise ValueError("Stale completion")
    db.execute(
        "UPDATE attempts SET state=?,exit_code=?,error=?,ended_at=?,updated_at=? WHERE id=?",
        (state, int(bool(error)), error, stamp, stamp, attempt),
    )
    db.execute(
        "UPDATE leases SET state='released',released_at=?,updated_at=? WHERE attempt_id=?",
        (stamp, stamp, attempt),
    )
    if task["kind"] == "deployment":
        from .deployments import reconcile

        reconcile(db, task, state, result)
    if task["kind"] == "feedback":
        fid = json.loads(task["payload"])["feedback_id"]
        target = None if error else result["outputs"][0]["version_id"]
        db.execute(
            "UPDATE feedback SET state=?,target_version_id=?,updated_at=? WHERE id=?",
            (state, target, stamp, fid),
        )
    if task["kind"] == "inference":
        db.execute(
            "UPDATE requests SET state=?,chunks=?,error=?,updated_at=? WHERE task_id=? AND attempt_id=?",
            (state, encode(result.pop("chunks", [])), error, stamp, key, attempt),
        )
        db.execute("UPDATE tasks SET result=? WHERE id=?", (encode(result), key))
    if task["node_run_id"]:
        from .flows import completed

        completed(db, task, state, result, error)
        event(db, key, attempt, state)
        return
    db.execute(
        "UPDATE runs SET state=?,summary=?,error=?,ended_at=?,updated_at=? WHERE id=?",
        (
            state,
            encode(result if task["kind"] != "preview" else {}),
            error,
            stamp,
            stamp,
            task["run_id"],
        ),
    )
    event(db, key, attempt, state)


def bind_outputs(db, task, fact):
    if not task["project_id"] or not task["node_run_id"]:
        return
    for output in fact["outputs"]:
        if not db.execute(
            "SELECT id FROM bindings WHERE project_id=? AND family=? AND version_id=?",
            (task["project_id"], output["family"], output["version_id"]),
        ).fetchone():
            insert(
                db,
                "bindings",
                project_id=task["project_id"],
                family=output["family"],
                version_id=output["version_id"],
                purpose="workflow",
                config={},
            )


def acknowledge(db, task, fact):
    bind_outputs(db, task, fact)
    finish(
        db,
        task,
        {
            "experiment_id": fact["id"],
            "outputs": fact["outputs"],
            **(
                {"chunks": fact["summary"].get("chunks", [])} if task["kind"] == "inference" else {}
            ),
        },
        fact["summary"] if fact["outcome"] == "failed" else None,
    )


class Runtime:
    def __init__(self, store):
        self.store = store
        self.root = store.path.parent / "work"
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.worker_job = WorkerJob()
        self.pool = ProcessPoolExecutor(
            max_workers=1,
            mp_context=get_context("spawn"),
            initializer=join_worker_job,
            initargs=(self.worker_job.name,),
        )

    def start(self):
        with self.store.transaction() as db:
            if not db.execute("SELECT 1 FROM workers WHERE id=?", (WORKER,)).fetchone():
                insert(
                    db,
                    "workers",
                    id=WORKER,
                    name="Local",
                    hostname=socket.gethostname(),
                    state="online",
                    labels=["local"],
                    resources={"slots": 1},
                    capabilities=CAPABILITIES,
                    heartbeat_at=now(),
                    token_hash=digest(secrets.token_hex(32)),
                )
                insert(
                    db, "environments", worker_id=WORKER, kind="native", config={}, state="ready"
                )
            db.execute(
                "UPDATE workers SET state='online',heartbeat_at=?,updated_at=?,capabilities=? WHERE id=?",
                (now(), now(), encode(CAPABILITIES), WORKER),
            )
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join()
        try:
            self.pool.shutdown(wait=True, cancel_futures=True)
        finally:
            self.worker_job.close()
        with self.store.transaction() as db:
            db.execute(
                "UPDATE workers SET state='offline',updated_at=? WHERE id=?", (now(), WORKER)
            )

    def claim(self):
        with self.store.transaction() as db:
            row = db.execute(
                "SELECT * FROM tasks WHERE observed IN ('running','queued') ORDER BY observed DESC,created_at LIMIT 1"
            ).fetchone()
            if not row:
                return None
            if row["observed"] == "running":
                return {**dict(row), "reconcile_only": True}
            key = row["id"]
            stamp = now()
            number = db.execute(
                "SELECT coalesce(max(attempt_no),0)+1 FROM attempts WHERE task_id=?", (key,)
            ).fetchone()[0]
            aid = insert(
                db,
                "attempts",
                task_id=key,
                attempt_no=number,
                worker_id=WORKER,
                state="running",
                environment={"kind": "native"},
                resources={"slots": 1},
                heartbeat_at=stamp,
                expires_at=deadline(),
                started_at=stamp,
            )
            insert(
                db,
                "leases",
                kind="resource",
                worker_id=WORKER,
                task_id=key,
                attempt_id=aid,
                resource_key="local:slot:0",
                allocation={"slots": 1},
                expires_at=deadline(),
                state="active",
            )
            db.execute(
                "UPDATE tasks SET active_attempt_id=?,observed='running',state_version=state_version+1,started_at=?,updated_at=? WHERE id=?",
                (aid, stamp, stamp, key),
            )
            db.execute(
                "UPDATE runs SET state='running',started_at=?,updated_at=? WHERE id=?",
                (stamp, stamp, row["run_id"]),
            )
            db.execute(
                "UPDATE node_runs SET state='running',started_at=?,updated_at=? WHERE id=?",
                (stamp, stamp, row["node_run_id"]),
            )
            db.execute(
                "UPDATE requests SET attempt_id=?,state='running',updated_at=? WHERE task_id=?",
                (aid, stamp, key),
            )
            event(db, key, aid, "running")
            return dict(db.execute("SELECT * FROM tasks WHERE id=?", (key,)).fetchone())

    def heartbeat(self):
        with self.store.transaction() as db:
            stamp = now()
            db.execute(
                "UPDATE workers SET heartbeat_at=?,updated_at=? WHERE id=?", (stamp, stamp, WORKER)
            )
            db.execute(
                "UPDATE attempts SET heartbeat_at=?,updated_at=?,expires_at=? WHERE state='running' AND worker_id=?",
                (stamp, stamp, deadline(), WORKER),
            )
            db.execute(
                "UPDATE leases SET expires_at=?,updated_at=? WHERE worker_id=? AND state='active'",
                (deadline(), stamp, WORKER),
            )

    def checkpoints(self, task, payload, work, seen):
        from llm_platform_worker.v2_program import collect

        for manifest in sorted((work / "checkpoints").glob("*.json")):
            if manifest.name in seen:
                continue
            spec = json.loads(manifest.read_text(encoding="utf-8"))
            kind = spec["kind"]
            if kind not in ("checkpoint", "recovery"):
                raise ValueError("Invalid training phase")
            result = collect(kind, payload, work, spec)
            with self.store.transaction() as db:
                if not db.execute(
                    "SELECT 1 FROM tasks WHERE id=? AND active_attempt_id=? AND observed='running'",
                    (task["id"], task["active_attempt_id"]),
                ).fetchone():
                    raise ValueError("Stale checkpoint")
                fact = publish(task, payload, result, "checkpoint/" + manifest.name)
                bind_outputs(db, task, fact)
                db.execute(
                    "UPDATE runs SET progress=?,updated_at=? WHERE id=?",
                    (
                        encode(
                            {
                                "checkpoint": fact["outputs"],
                                "step": spec.get("meta", {}).get("step"),
                            }
                        ),
                        now(),
                        task["run_id"],
                    ),
                )
            seen.add(manifest.name)

    def run(self, task):
        work = self.root / task["id"]
        if task["kind"] != "import":
            work = work / task["active_attempt_id"]
        payload = json.loads(task["payload"])
        preview = task["kind"] == "preview"
        local_inference = task["kind"] == "inference" and not payload["archive"]
        if (
            not preview
            and task["kind"] != "deployment"
            and not local_inference
            and (fact := committed(task))
        ):
            signatures = []
            for position, item in enumerate(fact["outputs"]):
                v = exact(item["family"], item["version_id"], task["project_id"])
                if v["producer_id"] != fact["id"] or item["ordinal"] != position or not v["digest"]:
                    raise ValueError("Invalid committed output")
                signatures.append([item["family"], item["role"], position, v["digest"]])
            snap = fact["snapshots"][0]
            if digest(snap["body"]) != snap["digest"] or snap["body"].get("outputs") != signatures:
                raise ValueError("Published output signature mismatch")
            with self.store.transaction() as db:
                acknowledge(db, task, fact)
            return
        if task.get("reconcile_only") and task["desired"] != "cancelled":
            # Never repeat a possibly side-effecting execution after losing the Worker.
            error = {"message": "Worker interrupted before durable completion"}
            with self.store.transaction() as db:
                if preview or local_inference or task["kind"] == "deployment":
                    finish(db, task, {}, error)
                else:
                    acknowledge(
                        db, task, publish(task, payload, {"outcome": "failed", "summary": error})
                    )
            return
        if task["desired"] == "cancelled":
            with self.store.transaction() as db:
                finish(db, task, {}, {"message": "Cancelled before execution"})
            return
        seen = set()
        try:
            resolved = {}
            if "program" in payload:
                from .extensions import program

                with self.store.transaction(write=False) as db:
                    if program(db, task["kind"], payload["inputs"], payload.get("parameters")) != payload["program"]:
                        raise ValueError("Executor trust changed")
            if preview:
                key = payload["inputs"][0]["version_id"]
                v = exact("D", key, task["project_id"])
                resolved = resolve_viewer_files(
                    key, v["dataset_id"], v["digest"], payload["parameters"]["split"]
                )
                from .annotations import snapshot

                resolved["labels"] = snapshot(key)
            elif task["node_run_id"] or task["kind"] in (
                "annotate",
                "inference",
                "feedback",
                "deployment",
            ):
                from .inputs import resolve

                resolved = resolve(payload["inputs"], task["project_id"])
            if task["kind"] == "annotate":
                from .annotations import changes

                with self.store.transaction(write=False) as db:
                    resolved[0]["changes"] = changes(
                        db, resolved[0]["version_id"], payload["parameters"]
                    )
            execution = payload.copy()
            if task["kind"] == "deployment" and payload["action"] == "install":
                with self.store.transaction(write=False) as db:
                    if not db.execute(
                        "SELECT 1 FROM extensions WHERE id=? AND trusted AND enabled",
                        (payload["extension_id"],),
                    ).fetchone():
                        raise ValueError("Extension trust revoked")
            if task["kind"] in ("inference", "feedback"):
                from .sessions import prepare

                with self.store.transaction(write=False) as db:
                    execution = prepare(db, payload)
            if "program" in payload:
                from .deployments import installed

                with self.store.transaction() as db:
                    installation = installed(db, payload["program"]["extension_id"])
                    if installation:
                        row = db.execute(
                            "SELECT * FROM installations WHERE id=?", (installation,)
                        ).fetchone()
                        execution["installed_root"] = str(
                            self.store.path.parent
                            / "installations"
                            / row["deployment_id"]
                            / str(row["generation"])
                        )
                        insert(
                            db,
                            "leases",
                            kind="installation",
                            task_id=task["id"],
                            attempt_id=task["active_attempt_id"],
                            worker_id=WORKER,
                            installation_id=installation,
                            expires_at=deadline(),
                            resource_key=installation,
                            allocation={},
                            state="active",
                        )
            job = self.pool.submit(execute, task["kind"], execution, str(work), resolved)
            while True:
                try:
                    output = job.result(timeout=3)
                    break
                except TimeoutError:
                    if job.done():
                        raise
                    try:
                        self.heartbeat()
                        if task["kind"] == "train":
                            self.checkpoints(task, payload, work, seen)
                    except Exception:
                        log.exception("Failed to process live progress, retry on completion")
        except Exception as exc:
            output = {"summary": {"message": str(exc)}, "outcome": "failed"}
        if task["kind"] == "train":
            try:
                self.checkpoints(task, payload, work, seen)
            except Exception as exc:
                output = {"summary": {"message": str(exc)}, "outcome": "failed"}
        with self.store.transaction() as db:
            current = db.execute(
                "SELECT active_attempt_id,observed FROM tasks WHERE id=?", (task["id"],)
            ).fetchone()
            if tuple(current) != (task["active_attempt_id"], "running"):
                raise ValueError("Stale worker attempt")
            task["desired"] = db.execute(
                "SELECT desired FROM tasks WHERE id=?", (task["id"],)
            ).fetchone()[0]
            if task["desired"] == "cancelled":
                result = {}
                if task["node_run_id"]:
                    fact = publish(
                        task, payload, {"outcome": "cancelled", "summary": {"cancelled": True}}
                    )
                    result["experiment_id"] = fact["id"]
                finish(db, task, result, {"message": "Cancelled"})
            elif local_inference:
                finish(
                    db,
                    task,
                    {"chunks": output["summary"].get("chunks", [])},
                    output["summary"] if output.get("outcome") == "failed" else None,
                )
            elif preview or task["kind"] == "deployment":
                finish(db, task, output, output.get("summary"))
            else:
                try:
                    fact = publish(task, payload, output)
                except (KeyError, TypeError, ValueError, HTTPException) as exc:
                    fact = committed(task)
                    if fact is None:
                        fact = publish(
                            task, payload, {"outcome": "failed", "summary": {"message": str(exc)}}
                        )
                acknowledge(db, task, fact)

    def loop(self):
        idle = 0
        while not self.stop.is_set():
            try:
                if idle % 20 == 0:
                    self.heartbeat()
                task = self.claim()
                if not task:
                    idle += 1
                    self.stop.wait(0.25)
                    continue
                self.run(task)
                work = self.root / task["id"]
                if len(task["id"]) != 32 or not all(c in "0123456789abcdef" for c in task["id"]):
                    raise ValueError("Invalid task workspace")
                if work.is_dir() and work.resolve().parent == self.root.resolve():
                    shutil.rmtree(work)
                idle = 0
            except Exception:
                log.exception("Local task reconciliation failed")
                self.stop.wait(2)
