import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from llm_platform.config import get_settings
from llm_platform.services.dataset_lake import lake
from llm_platform.v2.app import create_app

pytestmark = pytest.mark.skipif(
    os.getenv("FORGE_TEST_LAKE") != "1", reason="native DuckLake required"
)


def test_catalog_is_lake_owned(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    with TestClient(create_app()) as api:
        lake.query("""
          INSERT INTO lake.datasets VALUES ('d','demo',NULL,NULL,'b',false,now());
          INSERT INTO lake.dataset_versions(id,dataset_id,version,kind,scope,state,schema_spec,sources,params,created_at)
          VALUES ('a','d',1,'raw','global','ready','{}',[],'{}',now()),
                 ('b','d',2,'raw','global','ready','{}',[],'{}',now());
        """)
        pid = api.post(
            "/api/projects", json={"name": "demo", "workspace_uri": "local://demo"}
        ).json()["id"]
        url = f"/api/projects/{pid}/bindings"
        binding = {"family": "D", "version_id": "a", "purpose": "train"}
        key = api.post(url, json=binding).json()["id"]
        assert api.get(url).json()[0]["version_id"] == "a"
        assert api.delete("/api/datasets/d").status_code == 409
        assert api.delete("/api/dataset-versions/b").status_code == 200
        assert api.get("/api/catalog/D").json()["items"][0]["default_version_id"] == "a"
        assert api.delete("/api/dataset-versions/a").status_code == 409
        assert api.delete(url + "/" + key).status_code == 200
        lake.close()
        assert api.get("/api/catalog/D/a").json()["id"] == "a"
        with ThreadPoolExecutor(2) as pool:
            delete = pool.submit(api.delete, "/api/datasets/d")
            bind = pool.submit(api.post, url, json=binding)
            assert (delete.result().status_code, bind.result().status_code) in [
                (200, 404),
                (409, 200),
            ]
        assert bool(api.get(url).json()) == bool(api.get("/api/catalog/D").json()["items"])


def wait(api, submit):
    import time

    assert submit.status_code == 202, submit.text
    for _ in range(150):
        row = api.get("/api/tasks/" + submit.json()["task_id"]).json()
        if row["observed"] in ("failed", "succeeded"):
            assert row["observed"] == "succeeded", row["error"]
            return row["result"]
        time.sleep(0.1)
    raise AssertionError(row)


def test_native_worker(tmp_path, monkeypatch):
    import duckdb
    from llm_platform.v2 import runtime

    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    files = []
    with duckdb.connect() as db:
        for i in range(2):
            path = tmp_path / f"train-{i}.parquet"
            db.execute(
                f"copy (select i+{6 * i} as id from range(6) t(i)) to '{path.as_posix()}' (format parquet)"
            )
            files.append(("files", (path.name, path.read_bytes())))
    ack = runtime.acknowledge
    calls = []

    def interrupt(db, task, fact):
        calls.append(fact["id"])
        if len(calls) == 1:
            raise RuntimeError("Simulated interruption after lake commit")
        ack(db, task, fact)

    monkeypatch.setattr(runtime, "acknowledge", interrupt)
    with TestClient(create_app()) as api:
        result = wait(
            api, api.post("/api/imports", data={"family": "D", "name": "demo"}, files=files)
        )
        assert calls == [result["experiment_id"]] * 2
        key = result["outputs"][0]["version_id"]
        v = api.get("/api/catalog/D/" + key).json()
        assert v["row_count"] == 12 and len(v["files"]) == 2
        assert lake.query(
            "SELECT count(*) FROM lake.dataset_files WHERE ducklake_file_verify('lake',payload);"
        ) == ["2"]
        preview = wait(
            api,
            api.post(
                f"/api/dataset-versions/{key}/preview",
                json={"sql": "select * from dataset order by id", "split": "train"},
            ),
        )
        assert preview["rows"] == [[i] for i in range(12)]
        assert len(api.get("/api/experiments").json()) == 1
        for family in ("M", "C"):
            rv = wait(
                api,
                api.post(
                    "/api/imports",
                    data={"family": family, "name": "demo"},
                    files={"files": ("example.bin", b"123")},
                ),
            )
            assert (
                len(
                    api.get("/api/catalog/" + family + "/" + rv["outputs"][0]["version_id"]).json()[
                        "files"
                    ]
                )
                == 1
            )
        with api.app.state.control.transaction(write=False) as db:
            assert (
                db.execute("SELECT count(*) FROM attempts WHERE state='succeeded'").fetchone()[0]
                == 4
            )
            assert not db.execute("SELECT 1 FROM leases WHERE state='active'").fetchone()


def workflow(api, pid, nodes):
    import time

    def post(url, data):
        r = api.post("/api/" + url, json=data)
        assert r.is_success, r.text
        return r.json()

    key = post("definitions", {"kind": "workflow", "project_id": pid, "name": "test"})["id"]
    rid = post(f"definitions/{key}/revisions", {"spec": {"nodes": nodes}})["id"]
    instance = post("instances", {"name": "test", "project_id": pid, "revision_id": rid})["id"]
    run = post(f"instances/{instance}/runs", {})["run_id"]
    for _ in range(250):
        result = api.get("/api/runs/" + run).json()
        if result["run"]["state"] in ("failed", "succeeded"):
            assert result["run"]["state"] == "succeeded", result["tasks"]
            return result
        time.sleep(0.1)
    raise AssertionError(result)


def test_workflow(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    with TestClient(create_app()) as api:
        pid = api.post(
            "/api/projects", json={"name": "demo", "workspace_uri": "local://demo"}
        ).json()["id"]
        result = wait(
            api,
            api.post(
                "/api/imports",
                data={"family": "D", "name": "demo"},
                files={"files": ("a.jsonl", b'{"text":" a "}\n{"text":"a"}\n{"text":"b"}\n')},
            ),
        )
        version = result["outputs"][0]["version_id"]
        url = f"/api/projects/{pid}/bindings"
        assert api.post(
            url, json={"family": "D", "version_id": version, "purpose": "clean"}
        ).is_success
        graph = [
            dict(
                key="clean",
                kind="clean",
                inputs=[dict(family="D", version_id=version, role="source")],
                parameters={"rules": [{"op": "trim", "column": "text"}, {"op": "deduplicate"}]},
            ),
            dict(
                key="view",
                kind="view",
                inputs=[dict(family="D", node="clean", role="source")],
                parameters={"seq_len": 32},
            ),
            dict(
                key="mix",
                kind="mixture",
                inputs=[dict(family="D", node=k, role="source") for k in ("view", "clean")],
                parameters={"seed": 5, "weights": [1, 2]},
            ),
        ]
        graph.append(
            dict(
                key="analysis",
                kind="analyze",
                parameters={"index": True},
                inputs=[dict(family="D", node="clean", role="source")],
            )
        )
        run = workflow(api, pid, graph)
        fact = next(e for e in api.get("/api/experiments").json() if e["kind"] == "analyze")
        assert fact["summary"]["datasets"][0]["duplicate_rows"] == 0
        url = "/api/experiments/" + fact["id"]
        member = next(f for f in api.get(url).json()["files"] if f["role"] == "index")
        assert api.get(url + "/files/" + member["id"]).content.startswith(b"PAR1")
        outputs = json.loads(run["run"]["summary"])

        def version_for(k):
            return api.get("/api/catalog/D/" + outputs[k][0]["version_id"]).json()

        clean = version_for("clean")
        view = version_for("view")
        mix = version_for("mix")
        assert clean["row_count"] == 2
        assert view["files"][0]["file_version"] == clean["files"][0]["file_version"]
        assert mix["files"] == [] and [s["weight"] for s in mix["sources"]] == [1, 2]
        assert api.delete("/api/datasets/" + view["dataset_id"]).status_code == 409

        import time

        tree = api.get("/api/lineage/D/" + mix["id"]).json()
        assert {n["version_id"] for n in tree["nodes"]} == {
            version,
            clean["id"],
            view["id"],
            mix["id"],
        }
        assert len(tree["edges"]) == 4
        downstream = api.get("/api/lineage/D/" + version + "?direction=downstream").json()
        assert len(downstream["nodes"]) == 4
        old = run["run"]["id"]
        rerun = api.post(f"/api/runs/{old}/rerun", json={"from_nodes": ["mix"]}).json()["run_id"]
        for _ in range(120):
            more = api.get("/api/runs/" + rerun).json()
            if more["run"]["state"] == "succeeded":
                break
            time.sleep(0.1)
        assert len(more["tasks"]) == 1
        after = json.loads(more["run"]["summary"])
        assert after["mix"] != outputs["mix"] and after["clean"] == outputs["clean"]
        assert lake.query("SELECT count(*) FROM lake.experiment_files WHERE role='report';") == [
            "1"
        ]


def test_train_evaluate(tmp_path, monkeypatch):
    import json

    from llm_platform.services.lake_assets import _records

    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    code = b"""
import json,sys
from pathlib import Path
request=json.loads(Path(sys.argv[1]).read_text())
data=next(i for i in request['inputs'] if i['family']=='D')
samples=[json.loads(line) for line in Path(data['files'][0]['source']).read_text().splitlines()]
if request['kind']=='train':
    import runpy
    summary={}
    if request["performance"]["mode"]=="auto":
        assert request["runtime"]["sha256"]==json.loads(Path("runtime-report.json").read_text())["implementation_sha256"]
        tune=runpy.run_path(request["performance"]["module"])["tune_execution"]
        def probe(config,n):
            return dict(seconds=[config['t']]*n,peak_reserved_mb=2,gradient_cosine=1,
                        gradient_relative_l2=0,loss_absolute_difference=0)
        summary["performance_result"]=tune([dict(t=2),dict(t=1)],probe,tokens=8,limit_mb=10)
        assert summary["performance_result"]["chosen"]==dict(t=1)
    w=0.0
    start=0
    if request["parameters"].get("resume"):
        assert "runtime" not in request
        recovery=next(i for i in request["inputs"] if i["role"]=="recovery")
        files={f["role"]:Path(f["source"]) for f in recovery["files"]}
        w=float(files["weight"].read_text())
        start=int(files["optimizer"].read_text())
    metrics=[]
    for step in range(start,10):
        w-=.1*sum(2*(w*s['x']-s['y'])*s['x'] for s in samples)/len(samples)
        loss=sum((s['y']-s['x']*w)**2 for s in samples)
        metrics.append(dict(name='loss',step=step,value=loss))
        if step==4:
            Path('step4').write_text(str(w))
            Path('checkpoints/4.json').write_text(json.dumps(dict(kind='checkpoint',summary=summary,files=[dict(path='step4')],meta=dict(step=step))))
            Path("optimizer").write_text("5")
            Path("checkpoints/5.json").write_text(json.dumps(dict(kind="recovery",summary=summary,files=[dict(path="step4"),dict(path="optimizer",role="optimizer")],meta=dict(step=step))))
    Path('final').write_text(str(w))
    result=dict(files=[dict(path='final')],metrics=metrics,summary=summary)
else:
    model=next(i for i in request['inputs'] if i['family']=='M')
    w=float(Path(model['files'][0]['source']).read_text())
    result=dict(answers=[dict(sample_key=str(n),answer=w*s['x'],score=abs(s['y']-w*s['x'])) for n,s in enumerate(samples)])
Path('result.json').write_text(json.dumps(result))
"""
    with TestClient(create_app()) as api:
        pid = api.post(
            "/api/projects", json={"name": "train", "workspace_uri": "local://train"}
        ).json()["id"]
        inputs = []
        for family, name, content in [
            ("D", "sample.jsonl", b'{"x":1,"y":2}\n{"x":2,"y":4}\n'),
            ("C", "fit.py", code),
        ]:
            out = wait(
                api,
                api.post(
                    "/api/imports",
                    data={"family": family, "name": name},
                    files={"files": (name, content)},
                ),
            )
            vid = out["outputs"][0]["version_id"]
            assert api.post(
                f"/api/projects/{pid}/bindings",
                json=dict(family=family, version_id=vid, purpose="train"),
            ).is_success
            inputs.append(dict(family=family, version_id=vid, role=name))
        assert api.post(
            "/api/extensions",
            json=dict(
                code_version_id=vid,
                name="fit",
                entrypoint="fit.py",
                trusted=True,
                capabilities=["train", "autotune", "evaluate"],
            ),
        ).is_success
        run = workflow(
            api,
            pid,
            [
                dict(kind="train", key="fit", inputs=inputs, parameters={"engine": "cpu"}),
                dict(
                    kind="evaluate",
                    key="evaluate",
                    inputs=[*inputs, dict(family="M", node="fit", role="model")],
                ),
            ],
        )
        model = json.loads(run["run"]["summary"])["fit"][0]["version_id"]
        lake.close()
        assert api.get("/api/catalog/M/" + model).json()["kind"] == "model"
        original = api.get("/api/catalog/M/" + model).json()
        url = "/api/model-versions/" + model + "/label"
        assert api.patch(url, json={"label": "   "}).status_code == 422
        title = "50M·中文网页·7302万"
        assert api.patch(url, json={"label": title}).status_code == 200
        assert api.get("/api/catalog/M/" + model).json() == {**original, "label": title}
        assert lake.query("SELECT step FROM lake.model_versions WHERE kind='checkpoint';") == ["4"]
        metrics = _records("SELECT * FROM lake.details.training_metrics ORDER BY seq")
        assert len(metrics) == 10 and metrics[0]["value"] > metrics[-1]["value"]
        answers = _records("SELECT * FROM lake.details.evaluations")
        assert len(answers) == 2 and max(a["score"] for a in answers) < 0.01

        recovery = _records("SELECT id FROM lake.model_versions WHERE kind='recovery'")[0]["id"]
        assert api.post(
            f"/api/projects/{pid}/bindings",
            json=dict(family="M", version_id=recovery, purpose="resume"),
        ).is_success
        resume_inputs = inputs + [dict(family="M", version_id=recovery, role="recovery")]
        resumed = workflow(
            api,
            pid,
            [
                dict(
                    kind="train",
                    key="resume",
                    inputs=resume_inputs,
                    parameters=dict(engine="cpu", resume=True, performance_mode="off"),
                )
            ],
        )
        new_model = json.loads(resumed["run"]["summary"])["resume"][0]["version_id"]
        assert api.get("/api/catalog/M/" + new_model).json()["parent_ids"] == [recovery]
        assert lake.query("SELECT count(*) FROM lake.details.training_metrics;") == ["15"]


def test_failed_attempt_rollback_retry(tmp_path, monkeypatch):
    from llm_platform.v2 import publication

    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    with TestClient(create_app()) as api:
        result = wait(
            api,
            api.post(
                "/api/imports",
                data={"family": "D", "name": "demo"},
                files={"files": ("a.jsonl", b'{"text":"a"}\n')},
            ),
        )
        version = result["outputs"][0]["version_id"]
        old = publication.members

        def fail(family, key, files):
            old(family, key, files)
            if family == "D":
                raise ValueError("Simulated rollback after member insertion")

        monkeypatch.setattr(publication, "members", fail)
        import time

        pid = api.post(
            "/api/projects", json={"name": "train", "workspace_uri": "local://train"}
        ).json()["id"]
        assert api.post(
            f"/api/projects/{pid}/bindings",
            json=dict(family="D", version_id=version, purpose="clean"),
        ).is_success
        graph = [
            dict(
                key="trim",
                kind="clean",
                inputs=[dict(family="D", version_id=version, role="source")],
            )
        ]
        key = api.post(
            "/api/definitions", json=dict(name="flow", kind="workflow", project_id=pid)
        ).json()["id"]
        rid = api.post(f"/api/definitions/{key}/revisions", json={"spec": {"nodes": graph}}).json()[
            "id"
        ]
        instance = api.post(
            "/api/instances", json=dict(name="demo", project_id=pid, revision_id=rid)
        ).json()["id"]
        run = api.post(f"/api/instances/{instance}/runs").json()["run_id"]
        for _ in range(150):
            detail = api.get("/api/runs/" + run).json()
            if detail["run"]["state"] == "failed":
                break
            time.sleep(0.1)
        assert detail["run"]["state"] == "failed"
        assert lake.query("SELECT count(*) FROM lake.dataset_files;") == ["1"]
        assert lake.query("SELECT count(*) FROM lake.datasets;") == ["1"]
        monkeypatch.setattr(publication, "members", old)
        task = detail["tasks"][0]["id"]
        wait(api, api.post(f"/api/tasks/{task}/retry"))
        assert [r["state"] for r in api.get(f"/api/tasks/{task}/attempts").json()] == [
            "failed",
            "succeeded",
        ]
        assert lake.query("SELECT count(*) FROM lake.dataset_files;") == ["2"]
        assert lake.query("SELECT count(*) FROM lake.experiments WHERE kind='clean';") == ["2"]


def test_annotation_seal(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    with TestClient(create_app()) as api:
        pid = api.post(
            "/api/projects", json={"name": "annotation", "workspace_uri": "local://labels"}
        ).json()["id"]
        result = wait(
            api,
            api.post(
                "/api/imports",
                data={"family": "D", "name": "demo"},
                files={"files": ("a.jsonl", b'{"text":"a"}\n{"text":"b"}\n')},
            ),
        )
        v = result["outputs"][0]["version_id"]
        assert api.post(
            f"/api/projects/{pid}/bindings", json=dict(family="D", version_id=v, purpose="label")
        ).is_success
        key = api.post(
            "/api/definitions", json=dict(name="labels", kind="labels", project_id=pid)
        ).json()["id"]
        rid = api.post(
            f"/api/definitions/{key}/revisions", json={"spec": {"labels": {"ok": "Accepted"}}}
        ).json()["id"]
        preview = api.post(
            f"/api/dataset-versions/{v}/preview",
            json={"sql": "select * from dataset order by text desc"},
        )
        sample = wait(api, preview)["row_identities"][0]["record_id"]
        scope = dict(project_id=pid, scheme_revision_id=rid)
        body = dict(
            **scope,
            preview_task_id=preview.json()["task_id"],
            sample_key=sample,
            label_key="ok",
            action="set",
            previous_seq=0,
        )
        url = f"/api/dataset-versions/{v}/annotations"
        assert api.post(url, json=body).json()["seq"] == 1
        assert api.post(url, json=body).status_code == 409
        assert api.post(url, json={**body, "action": "remove", "previous_seq": 1}).is_success
        assert api.post(
            url, json={**body, "action": "rollback", "previous_seq": 2, "value": {"seq": 1}}
        ).is_success
        assert len(api.get("/api/experiments").json()) == 1
        result = wait(api, api.post(url + "/seal", json={**scope, "name": "tagged"}))
        target = result["outputs"][0]["version_id"]
        rows = wait(
            api,
            api.post(
                f"/api/dataset-versions/{target}/preview",
                json={"sql": "select * from dataset order by text"},
            ),
        )
        assert rows["rows"] == [["a", []], ["b", ["ok"]]]
        assert len(api.get("/api/catalog/D/" + v).json()["files"]) == 1


def test_sessions_and_feedback(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    with TestClient(create_app()) as api:
        pid = api.post(
            "/api/projects", json={"name": "chat", "workspace_uri": "local://chat"}
        ).json()["id"]
        code = b"""
import json,sys
from pathlib import Path
request=json.loads(Path(sys.argv[1]).read_text())
if request["parameters"]["messages"][-1]["content"]=="slow":
    import time
    time.sleep(20)
model=next(i for i in request['inputs'] if i['family']=='M')
prefix=Path(model['files'][0]['source']).read_text()
Path('result.json').write_text(json.dumps({'chunks':[prefix,request['parameters']['messages'][-1]['content']]}))
"""
        keys = {}
        for family, name, data in [("M", "m.txt", b"reply: "), ("C", "chat.py", code)]:
            out = wait(
                api,
                api.post(
                    "/api/imports",
                    data={"family": family, "name": name},
                    files={"files": (name, data)},
                ),
            )
            vid = keys[family] = out["outputs"][0]["version_id"]
            assert api.post(
                f"/api/projects/{pid}/bindings",
                json=dict(family=family, version_id=vid, purpose="chat"),
            ).is_success
        assert api.post(
            "/api/extensions",
            json=dict(
                code_version_id=keys["C"],
                name="chat",
                entrypoint="chat.py",
                trusted=True,
                capabilities=["inference"],
            ),
        ).is_success

        def generate(archive):
            sid = api.post(
                "/api/sessions",
                json=dict(
                    project_id=pid,
                    model_version_id=keys["M"],
                    code_version_id=keys["C"],
                    archive=archive,
                ),
            ).json()["id"]
            job = api.post(
                f"/api/sessions/{sid}/requests",
                json={"messages": [dict(role="user", content="hello")]},
            )
            wait(api, job)
            rid = job.json()["request_id"]
            assert api.get("/api/requests/" + rid).json()["chunks"] == ["reply: ", "hello"]
            return rid

        key = generate(False)
        assert len(api.get("/api/experiments").json()) == 2
        url = f"/api/requests/{key}/feedback"
        out = wait(api, api.post(url, json={"approve": True, "correction": "corrected"}))
        assert api.post(url, json={"approve": True}).status_code == 409
        vid = out["outputs"][0]["version_id"]
        data = wait(api, api.post(f"/api/dataset-versions/{vid}/preview", json={}))
        assert data["rows"][0][0][-1]["content"] == "corrected"
        assert data["rows"][0][1] == [0, 1]
        generate(True)
        assert len(api.get("/api/experiments").json()) == 4

        import time

        sid = api.post(
            "/api/sessions",
            json=dict(project_id=pid, model_version_id=keys["M"], code_version_id=keys["C"]),
        ).json()["id"]
        job = api.post(
            f"/api/sessions/{sid}/requests", json={"messages": [dict(role="user", content="slow")]}
        ).json()
        path = "/api/tasks/" + job["task_id"]
        for _ in range(60):
            if api.get(path).json()["observed"] == "running":
                break
            time.sleep(0.05)
        assert api.post(path + "/cancel").status_code == 202
        for _ in range(60):
            if api.get(path).json()["observed"] == "cancelled":
                break
            time.sleep(0.05)
        assert api.get("/api/requests/" + job["request_id"]).json()["state"] == "cancelled"
        assert [e["state"] for e in api.get(path + "/events?after=1").json()] == [
            "running",
            "cancel_requested",
            "cancelled",
        ]
        assert "id: 4" in api.get(path + "/stream?after=2").text
        assert len(api.get("/api/experiments").json()) == 4


def test_install_and_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    with TestClient(create_app()) as api:
        pid = api.post(
            "/api/projects", json={"name": "pack", "workspace_uri": "local://pack"}
        ).json()["id"]
        code = b"""
import json,sys
from pathlib import Path
assert "installations" in Path(__file__).parts
request=json.loads(Path(sys.argv[1]).read_text())
model=next(i for i in request['inputs'] if i['family']=='M')
Path('bundle').write_bytes(Path(model['files'][0]['source']).read_bytes())
Path('result.json').write_text(json.dumps({'files':[{'path':'bundle'}]}))
"""
        keys = {}
        for family, name, data in [("M", "m.bin", b"weight"), ("C", "pack.py", code)]:
            out = wait(
                api,
                api.post(
                    "/api/imports",
                    data={"family": family, "name": name},
                    files={"files": (name, data)},
                ),
            )
            vid = keys[family] = out["outputs"][0]["version_id"]
            assert api.post(
                f"/api/projects/{pid}/bindings",
                json=dict(family=family, version_id=vid, purpose="release"),
            ).is_success
        ext = api.post(
            "/api/extensions",
            json=dict(
                code_version_id=keys["C"],
                name="pack",
                entrypoint="pack.py",
                trusted=True,
                capabilities=["release"],
            ),
        ).json()["id"]
        args = dict(extension_id=ext, idempotency_key="install")
        job = api.post("/api/deployments", json=args)
        wait(api, job)
        assert api.post("/api/deployments", json=args).json() == job.json()
        assert len(api.get("/api/experiments").json()) == 2
        gate = api.post("/api/gates", json=dict(project_id=pid, subject_id=keys["M"])).json()
        assert gate["state"] == "passed"
        inputs = [dict(family=k, version_id=v, role=k) for k, v in keys.items()]
        workflow(
            api,
            pid,
            [dict(kind="release", key="pack", inputs=inputs, parameters={"gate_id": gate["id"]})],
        )
        assert lake.query("SELECT count(*) FROM lake.model_versions WHERE kind='release';") == ["1"]
        wait(
            api,
            api.post(
                "/api/deployments",
                json=dict(
                    extension_id=ext,
                    idempotency_key="uninstall",
                    deployment_id=job.json()["deployment_id"],
                    action="remove",
                ),
            ),
        )
        deployment = api.get("/api/deployments").json()[0]
        assert deployment["observed"] == "removed" and deployment["generation"] == 2
        assert len(api.get("/api/experiments").json()) == 3


def test_model_code_retirement(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    with TestClient(create_app()) as api:
        for family, path, parent in [
            ("M", "models", "model_id"),
            ("C", "code-sources", "source_id"),
        ]:
            result = wait(
                api,
                api.post(
                    "/api/imports",
                    data={"family": family, "name": "demo"},
                    files={"files": ("a.bin", b"data")},
                ),
            )
            key = result["outputs"][0]["version_id"]
            version = api.get("/api/catalog/" + family + "/" + key).json()
            url = "/api/" + path + "/" + version[parent]
            if family == "M":
                assert api.patch(
                    "/api/model-versions/" + key + "/flags", json={"is_best": True}
                ).is_success
                assert api.delete(url).status_code == 409
                assert api.patch(
                    "/api/model-versions/" + key + "/flags", json={"is_best": False}
                ).is_success
            assert api.delete(url).status_code == 200
            assert api.get("/api/catalog/" + family + "/" + key).status_code == 404
            assert api.get("/api/experiments/" + result["experiment_id"]).is_success


def test_backup_snapshot_restart(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    with TestClient(create_app()) as api:
        result = wait(
            api,
            api.post(
                "/api/imports",
                data={"family": "D", "name": "demo"},
                files={"files": ("a.jsonl", b'{"text":"a"}\n')},
            ),
        )
        key = result["outputs"][0]["version_id"]
        did = api.get("/api/catalog/D/" + key).json()["dataset_id"]
        assert api.post("/api/maintenance/verify").json()["broken"] == 0
        backup = Path(api.post("/api/maintenance/backup").json()["directory"])
        assert (backup / "COMPLETE").is_file()
        import json

        config = json.loads((backup / "configuration.json").read_text())
        if os.name == "nt":
            folder = backup / config["extensions"]
            assert {p.name for p in folder.glob("*.duckdb_extension")} == {
                "ducklake.duckdb_extension",
                "httpfs.duckdb_extension",
            }
            assert not list(folder.glob("*.dll"))
        else:
            assert (backup / config["library"]).is_file()
        assert not (backup / "runtime" / "duckdb").exists()
        version = int(lake.query("SELECT max(snapshot_id) FROM ducklake_snapshots('lake');")[0])
        assert api.delete("/api/datasets/" + did).is_success
        assert lake.query("SELECT count(*) FROM lake.dataset_files;") == ["0"]
        assert lake.query(
            f"SELECT count(*) FROM lake.dataset_files AT (VERSION => {version}) WHERE ducklake_file_verify('lake',payload);"
        ) == ["1"]
    # A loaded extension remains mapped on Windows until the process exits.
    # Restore in a fresh interpreter, so the backup can be removed afterwards.
    import subprocess
    import sys

    env = os.environ.copy()
    env["LLM_PLATFORM_DUCKLAKE_ROOT"] = str(backup / "lake")
    if os.name == "nt":
        env["LLM_PLATFORM_DUCKLAKE_EXTENSIONS"] = str(folder)
    else:
        env["LLM_PLATFORM_DUCKLAKE_LIBRARY"] = str(backup / config["library"])
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), key],
        env=env,
        check=True,
        timeout=90,
    )


def _verify_restored_preview(key):
    with TestClient(create_app()) as api:
        result = wait(api, api.post(f"/api/dataset-versions/{key}/preview", json={}))
        assert result["rows"] == [["a"]]


def test_git_freeze(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    git("init")
    (repo / "a.py").write_text("print(1)")
    (repo / "uv.lock").write_text("lock")
    git("add", "a.py", "uv.lock")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "fixture")
    (repo / "a.py").write_text("print(2)")
    with TestClient(create_app()) as api:
        out = wait(api, api.post("/api/imports/git", json=dict(directory=str(repo), name="code")))
        version = api.get("/api/catalog/C/" + out["outputs"][0]["version_id"]).json()
        assert version["commit_ref"] == git("rev-parse", "HEAD")
        assert [p["role"] for p in version["files"]] == ["source", "lock"]
        assert lake.query(
            "SELECT decode(ducklake_file_read_range('lake',payload,0,8)) FROM lake.code_files WHERE role='source';"
        ) == ["print(1)"]


def test_full_experiment_chain(tmp_path, monkeypatch):
    import json

    from llm_platform.services.lake_assets import _records

    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    code = b"""
import json,sys,random,collections
from pathlib import Path
request=json.loads(Path(sys.argv[1]).read_text())
items=request['inputs']
def find(role):
    return next(i for i in items if i['role']==role)
def read(item,role):
    return Path(next(f['source'] for f in item['files'] if f['role']==role)).read_bytes()
def texts(item):
    return [json.loads(line)['text'] for line in read(item,'source').splitlines()]
kind=request['kind']
if kind=='tokenizer':
    vocab=sorted({c for d in items if d['family']=='D' for s in texts(d) for c in s})
    Path('vocab').write_text(json.dumps(vocab))
    result=dict(files=[dict(path='vocab')])
elif kind=='encode':
    mix=find('mixture')
    vocab=json.loads(read(find('tokenizer'),'tokenizer'))
    rng=random.Random(mix['version']['seed'])
    parts=rng.choices(mix['parents'],weights=[p['weight'] for p in mix['version']['sources']],k=16)
    records=[texts(p)[0] for p in parts]
    tokens=bytes(vocab.index(c) for s in records for c in s)
    Path('tokens.bin').write_bytes(tokens)
    Path('index.json').write_text(json.dumps([len(s) for s in records]))
    result=dict(files=[dict(path='tokens.bin'),dict(path='index.json',role='index')],meta=dict(token_count=len(tokens)))
elif kind=='train':
    v=find('view')
    tokens=read(v,'tokens')
    size=v['version']['seq_len']
    counts=collections.Counter()
    for i in range(0,len(tokens),size):
        counts.update(tokens[i:i+size])
    Path('weights').write_text(json.dumps([counts[i]/len(tokens) for i in range(len(counts))]))
    result=dict(files=[dict(path='weights')])
elif kind=='quantize':
    weights=json.loads(read(find('model'),'weight'))
    Path('int8').write_bytes(bytes(round(127*x) for x in weights))
    result=dict(files=[dict(path='int8')],meta=dict(precision='int8'))
elif kind=='evaluate':
    weights=read(find('model'),'weight')
    answer=max(range(len(weights)),key=lambda i:weights[i])
    result=dict(answers=[dict(sample_key=str(i),answer=answer,score=float(answer==0)) for i,_ in enumerate(texts(find('test')))])
Path('result.json').write_text(json.dumps(result))
"""
    with TestClient(create_app()) as api:
        pid = api.post(
            "/api/projects", json={"name": "chain", "workspace_uri": "local://workflow"}
        ).json()["id"]

        def upload(family, name, data, role):
            out = wait(
                api,
                api.post(
                    "/api/imports",
                    data={"family": family, "name": name},
                    files={"files": (name, data)},
                ),
            )
            vid = out["outputs"][0]["version_id"]
            assert api.post(
                f"/api/projects/{pid}/bindings",
                json=dict(family=family, version_id=vid, purpose="chain"),
            ).is_success
            return dict(family=family, version_id=vid, role=role)

        a = upload("D", "a.jsonl", b'{"text":"aab"}\n', "source")
        b = upload("D", "b.jsonl", b'{"text":"abc"}\n', "source")
        c = upload("C", "fit.py", code, "executor")
        assert api.post(
            "/api/extensions",
            json=dict(
                code_version_id=c["version_id"],
                name="fit",
                entrypoint="fit.py",
                trusted=True,
                capabilities=["train", "evaluate", "quantize", "encode", "tokenizer"],
            ),
        ).is_success

        def edge(family, node, role):
            return dict(family=family, node=node, role=role)

        graph = [
            dict(
                key="mix", kind="mixture", inputs=[a, b], parameters={"weights": [2, 1], "seed": 12}
            ),
            dict(key="lex", kind="tokenizer", inputs=[a, b, c]),
            dict(
                key="packed",
                kind="encode",
                inputs=[edge("D", "mix", "mixture"), edge("M", "lex", "tokenizer"), c],
            ),
            *[
                dict(
                    key=f"v{n}",
                    kind="view",
                    inputs=[edge("D", "packed", "corpus")],
                    parameters={"seq_len": n},
                )
                for n in (4, 8)
            ],
            dict(key="fit", kind="train", inputs=[edge("D", "v4", "view"), c], parameters={"performance_mode": "off"}),
            dict(key="int8", kind="quantize", inputs=[edge("M", "fit", "model"), c]),
            dict(
                key="score",
                kind="evaluate",
                inputs=[edge("M", "int8", "model"), {**b, "role": "test"}, c],
            ),
        ]
        run = workflow(api, pid, graph)
        out = json.loads(run["run"]["summary"])

        assert len(api.get(f"/api/projects/{pid}/bindings").json()) == 10
        other = api.post(
            "/api/projects", json={"name": "other", "workspace_uri": "local://other"}
        ).json()["id"]
        assert (
            api.post(
                f"/api/projects/{other}/bindings",
                json={
                    "family": "D",
                    "version_id": out["packed"][0]["version_id"],
                    "purpose": "use",
                },
            ).status_code
            == 403
        )
        assert all(
            v["kind"] != "corpus"
            for v in api.get("/api/catalog/D?project_id=" + other).json()["versions"]
        )

        def vid(name):
            return out[name][0]["version_id"]

        files = [
            api.get("/api/catalog/D/" + vid(k)).json()["files"] for k in ("packed", "v4", "v8")
        ]
        assert [f["role"] for f in files[0]] == ["tokens", "index"]
        for i in range(2):
            assert len({version[i]["file_version"] for version in files}) == 1
        assert api.get("/api/catalog/M/" + vid("int8")).json()["precision"] == "int8"
        assert (
            api.post(
                "/api/gates",
                json={
                    "subject_kind": "quantization_run",
                    "subject_id": run["run"]["id"],
                    "project_id": pid,
                },
            ).json()["state"]
            == "passed"
        )
        tree = api.get("/api/lineage/M/" + vid("int8")).json()
        assert {n["version_id"] for n in tree["nodes"]} >= {
            a["version_id"],
            b["version_id"],
            vid("mix"),
            vid("packed"),
            vid("lex"),
            vid("v4"),
            vid("fit"),
        }
        assert len(_records("SELECT * FROM lake.details.evaluations")) == 1
        import time

        new = api.post(
            "/api/runs/" + run["run"]["id"] + "/rerun", json={"from_nodes": ["packed"]}
        ).json()["run_id"]
        for _ in range(200):
            result = api.get("/api/runs/" + new).json()
            if result["run"]["state"] in ("failed", "succeeded"):
                break
            time.sleep(0.1)
        assert result["run"]["state"] == "succeeded", result["tasks"]
        assert json.loads(result["run"]["summary"])["packed"] == out["packed"]
        assert lake.query("SELECT count(*) FROM lake.dataset_versions WHERE kind='corpus';") == [
            "1"
        ]


def test_pinned_bindings_and_control_cleanup(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    with TestClient(create_app()) as api:
        owner = None
        versions = []
        for i in range(2):
            pid = api.post(
                "/api/projects", json={"name": str(i), "workspace_uri": "local://" + str(i)}
            ).json()["id"]
            body = {"family": "D", "name": "shared"}
            if owner:
                body["owner_id"] = owner
            import_job = api.post(
                "/api/imports",
                data=body,
                files={"files": ("part.jsonl", (json.dumps({"n": i}) + "\n").encode())},
            )
            vid = wait(api, import_job)["outputs"][0]["version_id"]
            owner = api.get("/api/catalog/D/" + vid).json()["dataset_id"]
            assert api.post(
                f"/api/projects/{pid}/bindings",
                json=dict(family="D", version_id=vid, purpose="use"),
            ).is_success
            assert api.delete("/api/tasks/" + import_job.json()["task_id"]).is_success
            versions.append((pid, vid))
        for index, (pid, key) in enumerate(versions):
            assert api.get(f"/api/projects/{pid}/bindings").json()[0]["version_id"] == key
            assert api.delete(f"/api/projects/{pid}").is_success
            page = wait(api, api.post(f"/api/dataset-versions/{key}/preview", json={}))
            assert page["rows"] == [[index]]
        assert len(api.get("/api/experiments").json()) == 2
        assert api.delete("/api/datasets/" + owner).is_success


def test_conversion_split(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    with TestClient(create_app()) as api:
        pid = api.post(
            "/api/projects", json={"name": "split", "workspace_uri": "local://split"}
        ).json()["id"]
        result = wait(
            api,
            api.post(
                "/api/imports",
                data={"family": "D", "name": "demo"},
                files={"files": ("a.csv", b"n\n1\n2\n3\n4\n5\n")},
            ),
        )
        v = result["outputs"][0]["version_id"]
        assert api.post(
            f"/api/projects/{pid}/bindings", json=dict(family="D", version_id=v, purpose="train")
        ).is_success
        graph = [
            dict(
                kind="split",
                key="split",
                inputs=[dict(family="D", version_id=v, role="source")],
                parameters={"validation_ratio": 0.2, "seed": 5},
            ),
            dict(
                kind="convert",
                key="convert",
                inputs=[dict(family="D", node="split", role="validation", ordinal=1)],
                parameters={"format": "jsonl"},
            ),
        ]
        output = json.loads(workflow(api, pid, graph)["run"]["summary"])

        def values(item):
            vid = item["version_id"]
            rows = wait(api, api.post(f"/api/dataset-versions/{vid}/preview", json={}))["rows"]
            return {r[0] for r in rows}

        train, test = map(values, output["split"])
        assert len(train) == 4 and len(test) == 1 and not train & test
        assert values(output["convert"][0]) == test


def test_missing_input_and_full_staging_disk(tmp_path, monkeypatch):
    import errno

    from llm_platform.v2 import jobs

    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    with TestClient(create_app()) as api:
        with monkeypatch.context() as fault:

            def disk_full(*args, **kwargs):
                raise OSError(errno.ENOSPC, "No space left on device")

            fault.setattr(jobs.shutil, "copyfileobj", disk_full)
            response = api.post(
                "/api/imports",
                data={"family": "D", "name": "demo"},
                files={"files": ("a.jsonl", b'{"n":1}\n')},
            )
            assert response.status_code == 507
        assert api.get("/api/tasks").json() == []
        assert not list((tmp_path / "work").iterdir())
        assert not api.get("/api/catalog/D").json()["versions"]
        assert (
            api.post(
                "/api/imports/git",
                json={"directory": str(tmp_path / "unavailable"), "name": "gone"},
            ).status_code
            == 422
        )
        assert not api.get("/api/catalog/C").json()["versions"]
        assert api.get("/api/health").json()["worker"]


def test_initialize_merge_compare(tmp_path, monkeypatch):
    import json

    from llm_platform.services.lake_assets import _records

    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    code = b"""
import json,sys
from pathlib import Path
request=json.loads(Path(sys.argv[1]).read_text())
models=[float(Path(i["files"][0]["source"]).read_text()) for i in request["inputs"] if i["family"]=="M"]
if request.get('parameters',{}).get('sample'):
    Path("sample.jsonl").write_text(json.dumps({"messages":[str(models[0])],"mask":[1],"weight":models[0]}))
    Path("result.json").write_text(json.dumps({"files":[{"path":"sample.jsonl"}]}))
    sys.exit(0)
weight=sum(models)/len(models) if models else request["parameters"]["weight"]
Path("weight").write_text(str(weight))
Path("result.json").write_text(json.dumps({"files":[{"path":"weight"}]}))
"""
    with TestClient(create_app()) as api:
        pid = api.post(
            "/api/projects", json={"name": "merge", "workspace_uri": "local://merge"}
        ).json()["id"]
        job = wait(
            api,
            api.post(
                "/api/imports",
                data={"family": "C", "name": "code"},
                files={"files": ("merge.py", code)},
            ),
        )
        vid = job["outputs"][0]["version_id"]
        assert api.post(
            f"/api/projects/{pid}/bindings", json=dict(family="C", version_id=vid, purpose="merge")
        ).is_success
        assert api.post(
            "/api/extensions",
            json=dict(
                code_version_id=vid,
                name="merge",
                entrypoint="merge.py",
                trusted=True,
                capabilities=["initialize", "merge", "generate"],
            ),
        ).is_success
        c = dict(family="C", version_id=vid, role="executor")
        models = [dict(family="M", node=k, role="model") for k in ["a", "b"]]
        run = workflow(
            api,
            pid,
            [
                dict(kind="initialize", key="a", inputs=[c], parameters={"weight": 2}),
                dict(kind="initialize", key="b", inputs=[c], parameters={"weight": 4}),
                dict(kind="merge", key="merged", inputs=[*models, c]),
                dict(kind="compare", key="comparison", inputs=models),
                *[
                    dict(
                        kind="generate",
                        key="gen" + m["node"],
                        inputs=[m, c],
                        parameters={"sample": True},
                    )
                    for m in models
                ],
                dict(
                    kind="mixture",
                    key="mix",
                    inputs=[dict(family="D", node="gen" + n, role="source") for n in "ab"],
                    parameters=dict(
                        weights=[1, 2], seed=12, materialize=True, row_count=6, supervised=True
                    ),
                ),
            ],
        )
        versions = json.loads(run["run"]["summary"])
        merged = api.get("/api/catalog/M/" + versions["merged"][0]["version_id"]).json()
        assert merged["parent_ids"] == [versions[k][0]["version_id"] for k in ["a", "b"]]
        assert (
            len(
                _records("SELECT summary FROM lake.experiments WHERE kind='compare'")[0]["summary"][
                    "comparisons"
                ]
            )
            == 2
        )
        assert lake.query(
            "SELECT decode(ducklake_file_read_range('lake',payload,0,3)) FROM lake.model_files f JOIN lake.model_versions v ON f.model_version_id=v.id WHERE v.kind='merged';"
        ) == ["3.0"]
        key = versions["mix"][0]["version_id"]
        mixed = api.get("/api/catalog/D/" + key).json()
        assert mixed["row_count"] == 6 and len(mixed["files"]) == 1
        preview = wait(
            api,
            api.post(
                f"/api/dataset-versions/{key}/preview",
                json={"sql": "select weight,count(*) from dataset group by weight order by weight"},
            ),
        )
        assert preview["rows"] == [[2, 2], [4, 4]]


def test_mixture_preflight():
    from fastapi import HTTPException
    from llm_platform.v2.flows import Node, validate_mixture

    node = Node(
        key="mix",
        kind="mixture",
        inputs=[dict(family="D", role="source", version_id=i) for i in "ab"],
        parameters=dict(seed=0, weights=[1, 2], materialize=True, row_count=3),
    )
    validate_mixture(node)
    for invalid in [
        dict(weights=[1]),
        dict(weights=[True, 2]),
        dict(row_count=0),
        dict(selections=[{}, {"offset": -1}]),
        dict(seed="0"),
    ]:
        with pytest.raises(HTTPException) as error:
            validate_mixture(node.model_copy(update={"parameters": {**node.parameters, **invalid}}))
        assert error.value.status_code == 422


def test_catalog_cursor(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "lake"))
    with TestClient(create_app()) as api:
        lake.query("""
        INSERT INTO lake.datasets VALUES ('d','Test_100%',NULL,NULL,'101',false,now()),('e','星空',NULL,NULL,'old',false,now());
        INSERT INTO lake.dataset_versions(id,dataset_id,version,kind,scope,state,schema_spec,sources,params,created_at)
        SELECT i::VARCHAR,'d',i,'raw','global','ready','{}',[],'{}',now() FROM range(1,102) t(i);
        INSERT INTO lake.dataset_versions(id,dataset_id,version,kind,scope,state,schema_spec,sources,params,created_at)
        VALUES ('old','e',1,'raw','global','ready','{}',[],'{}',TIMESTAMPTZ '2020-01-01');
        """)
        url = "/api/catalog/D"
        page = api.get(url).json()
        assert len(page["versions"]) == 50 and [r["id"] for r in page["items"]] == ["d"]
        seen = []
        for _ in range(3):
            seen.extend(v["id"] for v in page["versions"])
            if not page["next_cursor"]:
                break
            page = api.get(url, params={"cursor": page["next_cursor"]}).json()
        assert not page["next_cursor"] and len(set(seen)) == len(seen) == 102
        assert api.get(url, params={"q": "星"}).json()["versions"][0]["id"] == "old"
        assert api.get(url, params={"q": "test_100%", "limit": 1}).json()["items"][0]["id"] == "d"
        for params in [{"limit": 0}, {"limit": 101}, {"cursor": "bad"}]:
            assert api.get(url, params=params).status_code == 422
        pid = api.post("/api/projects", json=dict(name="p", workspace_uri="local://p")).json()["id"]
        path = f"/api/projects/{pid}/bindings"
        assert api.post(path, json=dict(family="D", version_id="old", purpose="train")).is_success
        assert api.get(path + "?include_asset=true").json()[0]["asset"]["name"] == "星空"


def test_native_parallel_readers(tmp_path, monkeypatch):
    from threading import Barrier

    from llm_platform.v2.app import check_lake
    from llm_platform.v2.publication import transaction

    monkeypatch.setattr(get_settings(), "ducklake_root", str(tmp_path / "湖 ' native"))
    with TestClient(create_app()):
        barrier = Barrier(4, timeout=10)

        def read():
            with lake.reading():
                barrier.wait()
                return lake.read("SELECT count(*) FROM lake.datasets")

        with transaction():
            lake.query("INSERT INTO lake.datasets VALUES ('d','demo',NULL,NULL,NULL,false,now())")
            assert lake.read("SELECT count(*) FROM lake.datasets") == ["1"]
            with ThreadPoolExecutor(4) as pool:
                results = [pool.submit(read) for _ in range(4)]
                assert [r.result(timeout=15) for r in results] == [["0"]] * 4
        assert lake.read("SELECT count(*) FROM lake.datasets") == ["1"]
        lake.query("CREATE TABLE lake.unexpected (id INTEGER)")
        with pytest.raises(ValueError, match="Unexpected DuckLake schema"):
            check_lake()
        lake.query("DROP TABLE lake.unexpected")
        check_lake()


@pytest.mark.skipif(os.name != "nt", reason="Windows MSVC wheel")
def test_msvc_bundle_is_pinned_and_isolated(tmp_path, monkeypatch):
    import duckdb
    from llm_platform.services.native_lake import WheelLake

    host = WheelLake()
    try:
        for connection in [host.writer, *host.readers]:
            assert connection.execute(
                "select extension_name from duckdb_extensions() where loaded and extension_name in ('httpfs','ducklake') order by 1"
            ).fetchall() == [("ducklake",), ("httpfs",)]
            assert connection.execute(
                "select current_setting('autoinstall_known_extensions'), current_setting('autoload_known_extensions')"
            ).fetchone() == (False, False)
        with duckdb.connect() as viewer:
            assert viewer.execute(
                "select current_setting('allow_unsigned_extensions')"
            ).fetchone() == (False,)
            assert not viewer.execute(
                "select loaded from duckdb_extensions() where extension_name='ducklake'"
            ).fetchone()[0]
    finally:
        host.close()
    monkeypatch.setattr(get_settings(), "ducklake_extensions", str(tmp_path))
    (tmp_path / "httpfs.duckdb_extension").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Untrusted extension"):
        WheelLake()


if __name__ == "__main__":
    import sys

    _verify_restored_preview(sys.argv[1])
