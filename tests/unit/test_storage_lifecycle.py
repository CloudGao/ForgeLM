from datetime import timedelta

import pytest
from llm_platform.database import Base
from llm_platform.models import (
    Artifact,
    ArtifactLocation,
    Project,
    ResourceLease,
    Task,
    TaskAttempt,
    WorkerNode,
    utcnow,
)
from llm_platform.services.storage_lifecycle import (
    estimated_write_bytes,
    reconcile_storage_maintenance,
    replica_eligibility,
)
from llm_platform.services.tasks import _task_allocation
from sqlalchemy import create_engine
from sqlalchemy.orm import Session


@pytest.fixture
def session():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as value:
        yield value
    engine.dispose()


def test_replica_retention_keeps_one_copy_and_blocks_active_shared_consumers(session):
    old = utcnow() - timedelta(days=2)
    project = Project(name="p", target_model_name="m", storage_policy={"grace_hours": 0})
    artifact = Artifact(kind="tokenized_corpus", uri="file:///original", content_hash="a" * 64)
    session.add_all([project, artifact])
    session.flush()
    locations = [ArtifactLocation(id=str(i), artifact_id=artifact.id, project_id=project.id,
                 uri=f"file:///copy-{i}", availability_state="available", last_verified_at=old,
                 created_at=old, updated_at=old) for i in (1, 2)]
    session.add_all(locations)
    session.flush()
    assert not replica_eligibility(session, locations[0], artifact)[0]
    assert replica_eligibility(session, locations[1], artifact)[0]
    consumer = Task(project_id=project.id, kind="train", title="shared consumer", observed_state="queued",
                    payload={"input_artifact_id": artifact.id})
    session.add(consumer)
    session.flush()
    assert not replica_eligibility(session, locations[1], artifact)[0]
    consumer.observed_state = "succeeded"
    locations[1].metadata_json = {"retention": "retain"}
    session.flush()
    assert not replica_eligibility(session, locations[1], artifact)[0]
    locations[1].metadata_json = {}
    locations[0].availability_state = "missing"
    session.flush()
    assert not replica_eligibility(session, locations[1], artifact)[0]


def test_space_budget_waits_without_blocking_read_only_jobs(session):
    worker = WorkerNode(name="w", hostname="h", resources={"cpu_count": 8,
        "workspace": {"free_bytes": 10 * 1024**3}}, capabilities=["a", "builtin.local-process"])
    project = Project(name="p", target_model_name="m")
    session.add_all([worker, project])
    session.flush()
    task = Task(project_id=project.id, kind="train", title="writer", adapter_id="a",
                observed_state="queued", payload={"resource_request": {"disk_bytes": 20 * 1024**3}})
    session.add(task)
    session.flush()
    assert estimated_write_bytes(session, task) == 20 * 1024**3
    assert _task_allocation(session, worker, task) is None
    assert task.current_phase == "waiting_for_storage"
    task.payload = {"resource_request": {}}
    assert _task_allocation(session, worker, task)["disk_bytes"] == 0


def test_expired_automatic_inventory_is_rescanned(session, tmp_path):
    from sqlalchemy import select
    old = utcnow() - timedelta(hours=2)
    project = Project(name="p", target_model_name="m", workspace_uri=str(tmp_path))
    worker = WorkerNode(name="w", hostname="h", capabilities=["builtin.storage-maintenance", "storage.retention.v1"])
    session.add_all([project, worker])
    session.flush()
    producer = Task(project_id=project.id, kind="data_process", title="done", observed_state="succeeded",
                    adapter_id="builtin.data-juicer", ended_at=old, created_at=old)
    session.add(producer)
    session.flush()
    session.add(TaskAttempt(task_id=producer.id, worker_id=worker.id, status="succeeded", attempt_number=1))
    stale = Task(project_id=project.id, kind="storage_maintenance", title="old scan",
                 adapter_id="builtin.storage-maintenance", observed_state="succeeded", ended_at=old,
                 created_at=old, payload={"automatic": True, "resource_request": {
                     "worker_selector": {"worker_id": worker.id}}}, result={
                     "storage_action": "scan", "items": [{"id": "x", "reclaimable": True}]})
    session.add(stale)
    session.commit()
    reconcile_storage_maintenance(session)
    fresh = session.scalar(select(Task).where(Task.observed_state == "queued"))
    assert fresh is not None
    assert fresh.payload["storage_action"] == "scan"
    assert fresh.payload["automatic"] is True


def test_maintenance_excludes_sibling_worker_using_same_host(session):
    project = Project(name="p", target_model_name="m")
    workers = [WorkerNode(name=f"w{i}", hostname="shared-host", resources={"cpu_count": 8},
                          capabilities=["builtin.storage-maintenance", "a", "builtin.local-process"])
               for i in range(2)]
    session.add_all([project, *workers])
    session.flush()
    active = Task(project_id=project.id, title="writer", kind="data_process", adapter_id="a")
    session.add(active)
    session.flush()
    attempt = TaskAttempt(task_id=active.id, worker_id=workers[0].id, attempt_number=1, status="running")
    session.add(attempt)
    session.flush()
    lease = ResourceLease(worker_id=workers[0].id, task_attempt_id=attempt.id,
                          expires_at=utcnow() + timedelta(hours=1), allocation={"cpus": 2})
    session.add(lease)
    maintenance = Task(project_id=project.id, title="cleanup", kind="storage_maintenance",
                        adapter_id="builtin.storage-maintenance", payload={})
    session.add(maintenance)
    session.flush()
    assert _task_allocation(session, workers[1], maintenance) is None
    active.adapter_id = "builtin.storage-maintenance"
    maintenance.adapter_id = "a"
    session.flush()
    assert _task_allocation(session, workers[1], maintenance) is None
    lease.released_at = utcnow()
    session.flush()
    assert _task_allocation(session, workers[1], maintenance) is not None


def test_unrelated_paused_task_does_not_reset_grace_but_cross_project_reader_pins(session):
    old = utcnow() - timedelta(days=3)
    p = Project(name="owner", target_model_name="m", storage_policy={"grace_hours": 24})
    other = Project(name="consumer", target_model_name="m")
    artifact = Artifact(kind="tokenized_corpus", uri="file:///canonical", content_hash="b" * 64,
                        created_at=old, updated_at=old)
    session.add_all([p, other, artifact])
    session.flush()
    locations = [ArtifactLocation(id=str(i), artifact_id=artifact.id, project_id=p.id,
                 uri=f"file:///replicas/{i}", availability_state="available", last_verified_at=old,
                 created_at=old, updated_at=old) for i in (1, 2)]
    unrelated = Task(project_id=p.id, title="paused unrelated", kind="train", observed_state="paused")
    recent = Task(project_id=p.id, title="recent unrelated", kind="train", observed_state="succeeded",
                  ended_at=utcnow())
    session.add_all([*locations, unrelated, recent])
    session.flush()
    assert replica_eligibility(session, locations[1], artifact)[0]
    reader = Task(project_id=other.id, title="paused shared reader", kind="train", observed_state="paused",
                  payload={"input": {"artifact_id": artifact.id}})
    session.add(reader)
    session.flush()
    assert not replica_eligibility(session, locations[1], artifact)[0]
    reader.observed_state = "succeeded"
    reader.ended_at = utcnow()
    session.flush()
    assert "宽限期" in replica_eligibility(session, locations[1], artifact)[1]
    reader.ended_at = old
    session.flush()
    assert replica_eligibility(session, locations[1], artifact)[0]
    reader.observed_state = "paused"
    reader.payload = {"input": "file:///replicas"}
    session.flush()
    assert not replica_eligibility(session, locations[1], artifact)[0]


def test_paused_tasks_allow_idle_maintenance_but_sibling_lease_blocks(session, tmp_path):
    from sqlalchemy import select
    old = utcnow() - timedelta(hours=2)
    p = Project(name="project", target_model_name="m", workspace_uri=str(tmp_path))
    w = WorkerNode(name="worker", hostname="same", status="online", capabilities=["builtin.storage-maintenance", "storage.retention.v1"])
    sibling = WorkerNode(name="sibling", hostname="same", status="offline")
    session.add_all([p, w, sibling])
    session.flush()
    t = Task(project_id=p.id, title="paused", kind="train", observed_state="paused", created_at=old)
    session.add(t)
    session.flush()
    a = TaskAttempt(task_id=t.id, worker_id=w.id, status="paused", attempt_number=1, ended_at=old)
    session.add(a)
    session.flush()
    lease = ResourceLease(worker_id=sibling.id, task_attempt_id=a.id, expires_at=utcnow() + timedelta(hours=1))
    session.add(lease)
    session.commit()
    reconcile_storage_maintenance(session)
    assert session.scalar(select(Task.id).where(Task.adapter_id == "builtin.storage-maintenance")) is None
    lease.released_at = utcnow()
    session.commit()
    reconcile_storage_maintenance(session)
    job = session.scalar(select(Task).where(Task.adapter_id == "builtin.storage-maintenance"))
    assert job and job.payload["automatic"] and job.project_id == p.id
    assert t.observed_state == "paused"


def test_version_identity_resolves_transitive_input_references(session):
    from llm_platform import models as m
    from llm_platform.services.storage_lifecycle import StorageReferences
    p = Project(name="p", target_model_name="m")
    artifact = Artifact(kind="tokenized_corpus", uri="file:///corpus", content_hash="c" * 64)
    session.add_all([p, artifact])
    session.flush()
    # In-memory unit database has no FK enforcement; only dependency identities matter here.
    corpus = m.TokenizedCorpusVersion(project_id=p.id, dataset_version_id="dataset",
        tokenizer_version_id="tokenizer", identity_hash="h", artifact_id=artifact.id)
    session.add(corpus)
    session.flush()
    view = m.TrainingDataViewVersion(project_id=p.id, mixture_version_id="mixture",
        tokenizer_version_id="tokenizer", identity_hash="view", sequence_length=128,
        requested_tokens=128, config_snapshot={"corpora": [corpus.id]})
    session.add(view)
    session.flush()
    matches = StorageReferences(session).matcher(artifact)
    assert matches({"training_data_view_version_id": view.id})
    assert matches({"tokenized_corpus_version_id": corpus.id})
    assert not matches({"input": "unrelated"})


def test_old_worker_cannot_execute_new_or_legacy_cache_cleanup(session):
    p = Project(name="p", target_model_name="m")
    w = WorkerNode(name="old", hostname="old", capabilities=["builtin.storage-maintenance", "builtin.local-process"],
                   resources={"cpu_count": 8})
    session.add_all([p, w])
    session.flush()
    t = Task(project_id=p.id, title="legacy cleanup", kind="storage_maintenance",
             adapter_id="builtin.storage-maintenance", payload={"storage_action": "cleanup"})
    session.add(t)
    session.flush()
    assert _task_allocation(session, w, t) is None
    assert t.current_phase == "waiting_for_storage_worker_upgrade"


def test_two_path_aliases_are_not_two_recovery_copies(session):
    old = utcnow() - timedelta(days=2)
    p = Project(name="p", target_model_name="m", storage_policy={"grace_hours": 0})
    a = Artifact(kind="tokenized_corpus", uri="file:///canonical", content_hash="a")
    session.add_all([p, a])
    session.flush()
    locations = [ArtifactLocation(id=str(i), artifact_id=a.id, project_id=p.id, uri=uri,
                 availability_state="available", last_verified_at=old, created_at=old, updated_at=old)
                 for i, uri in enumerate(["file:///E:/ForgeLM/copy", "file:///mnt/e/ForgeLM/copy"])]
    session.add_all(locations)
    session.flush()
    assert not replica_eligibility(session, locations[1], a)[0]
