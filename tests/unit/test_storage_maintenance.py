from pathlib import Path

from llm_platform_worker.adapters.storage_maintenance import cleanup, inventory


def test_cache_cleanup_preserves_hub_and_registered_artifacts(tmp_path: Path):
    cache = tmp_path / ".cache/huggingface/datasets"
    cache.mkdir(parents=True)
    (cache / "cache.arrow").write_bytes(b"cache")
    hub = tmp_path / ".cache/huggingface/hub"
    hub.mkdir()
    (hub / "weights.bin").write_bytes(b"weights")
    payload = {"protected_uris": [], "locations": [], "terminal_attempts": []}
    scan = inventory(tmp_path, payload)
    candidate = next(x for x in scan["items"] if x["reclaimable"])
    blocked = cleanup(tmp_path, {**payload, "protected_uris": [cache.as_uri()],
                                 "candidates": [candidate]})
    assert blocked["items"][0]["status"] == "skipped"
    assert cache.exists()
    (cache / "changed.arrow").write_bytes(b"new")
    changed = cleanup(tmp_path, {**payload, "candidates": [candidate]})
    assert changed["items"][0]["status"] == "skipped"
    refreshed = next(x for x in inventory(tmp_path, payload)["items"] if x["reclaimable"])
    done = cleanup(tmp_path, {**payload, "candidates": [refreshed]})
    assert done["reclaimed_bytes"] == 8
    assert not cache.exists()
    assert (hub / "weights.bin").read_bytes() == b"weights"


def test_arbitrary_path_never_authorized_by_scan_payload(tmp_path: Path):
    data = tmp_path / "important"
    data.mkdir()
    (data / "checkpoint").write_bytes(b"keep")
    result = cleanup(tmp_path, {"candidates": [{"path": str(data)}]})
    assert result["items"][0]["status"] == "skipped"
    assert (data / "checkpoint").exists()


def test_shared_cache_budget_and_retention_change_block_stale_cleanup(tmp_path):
    cache = tmp_path / ".cache/huggingface/datasets"
    cache.mkdir(parents=True)
    (cache / "cache.arrow").write_bytes(b"12345")
    policy = {"shared_cache_cleanup": "auto", "shared_cache_max_age_hours": 168, "shared_cache_max_bytes": 10}
    payload = {"maintenance_policy": policy}
    candidate = inventory(tmp_path, payload)["items"][0]
    assert not candidate["reclaimable"]
    policy["shared_cache_max_bytes"] = 1
    candidate = inventory(tmp_path, payload)["items"][0]
    assert candidate["reclaimable"]
    policy["shared_cache_cleanup"] = "retain"
    result = cleanup(tmp_path, {**payload, "candidates": [candidate]})
    assert result["items"][0]["status"] == "skipped" and cache.exists()


def test_terminal_scratch_uses_current_project_policy(tmp_path):
    from uuid import uuid4
    p, t, a = (str(uuid4()) for _ in range(3))
    cache = tmp_path / "projects" / p / ".llm-platform/runs" / t / a / "analysis-shards"
    cache.mkdir(parents=True)
    (cache / "part").write_bytes(b"12345")
    owner = {"project_id": p, "task_id": t, "attempt_id": a,
             "storage_policy": {"cache_max_age_hours": 24, "cache_max_bytes": 10}}
    payload = {"terminal_attempts": [owner]}
    assert not inventory(tmp_path, payload)["items"][0]["reclaimable"]
    owner["storage_policy"]["cache_max_bytes"] = 1
    candidate = inventory(tmp_path, payload)["items"][0]
    assert candidate["reclaimable"]
    owner["storage_policy"]["cache_cleanup"] = "retain"
    assert cleanup(tmp_path, {**payload, "candidates": [candidate]})["items"][0]["status"] == "skipped"


def test_windows_wsl_aliases_and_paused_command_references_protect_cache(tmp_path):
    from llm_platform_core.storage_cleanup import storage_reference_overlaps
    assert storage_reference_overlaps("/mnt/e/ForgeLM/cache", "file:///E:/ForgeLM/cache/file")
    assert storage_reference_overlaps("E:/ForgeLM/cache", "/mnt/e/forgelm")
    assert storage_reference_overlaps("/mnt/e/ForgeLM/cache", 'python --input="E:\\FORGELM\\cache\\file"')
    assert not storage_reference_overlaps("/mnt/e/ForgeLM/cache", "file:///E:/ForgeLM/cache-other")
    cache = tmp_path / ".cache/huggingface/datasets"
    cache.mkdir(parents=True)
    (cache / "cached").write_bytes(b"keep")
    payload = {"protected_references": [str(cache.parent)]}
    assert not inventory(tmp_path, payload)["items"][0]["reclaimable"]
