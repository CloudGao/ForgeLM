import asyncio
import json
from types import SimpleNamespace

from llm_platform_worker.parent_dialogue_runtime import finalize, generate, parent_jobs


def test_each_parent_gets_all_children_once_and_variable_jsonl(tmp_path):
    (tmp_path / "nodes.csv").write_text("id,atlas_order,concept,dense_note\np,1,河流,母知识正文\n", encoding="utf8")
    children = [{"statement": str(n)} for n in range(52)]
    (tmp_path / "relations.jsonl").write_text(json.dumps(dict(primary_node_id="p", concept="河流", relations=children)), encoding="utf8")
    def binding(name):
        return {"runtime_path": str(tmp_path), "logical_files": [name]}
    jobs = parent_jobs(binding("relations.jsonl"), binding("nodes.csv"), SimpleNamespace(qa_primary_start=0, qa_primary_limit=1))
    row = dict(parent_id="p", subknowledge_ids=[], messages=[dict(role="user", content="你好"), dict(role="assistant", content="你好呀")])
    calls = []
    async def request(item, *, full_budget):
        calls.append(item)
        assert full_budget and "母知识正文" in item["prompt"] and len(item["child_ids"]) == 52
        record = {k: v for k, v in row.items() if k != "parent_id"}
        groups = {k: [record] for k in ("daily", "knowledge", "switches")}
        groups["followups"] = [{**record, "subknowledge_ids": item["child_ids"][:2], "messages": record["messages"] * 4} for _ in range(4)]
        return item, (json.dumps(groups), 10, False), True, 0
    partial = tmp_path / "data.partial"
    report = {}
    with partial.open("w", encoding="utf8") as stream:
        asyncio.run(generate(jobs, request, stream, {}, report, lambda *args, **kwargs: None))
    dest = tmp_path / "data.jsonl"
    finalize(partial, dest, report)
    assert len(calls) == 1 and report["output_records"] == 7
    assert json.loads(dest.read_text(encoding="utf8").splitlines()[0]) == row

def test_fixed_quota_preserves_all_turns_and_resolves_source_numbers():
    import pytest
    from llm_platform_worker.parent_dialogue_quota import QUOTAS, parse

    item = {"parent_id": "p", "child_ids": ["p:r01", "p:r02"]}
    groups = {kind: [{"sources": [2, 1], "turns": [["问题", "回答"]] * 3}
                     for _ in range(count)] for kind, count in QUOTAS.items()}
    groups["natural"][-1]["turns"] *= 3
    rows = parse(json.dumps(groups), item)
    assert len(rows) == 40
    assert len(rows[-1]["messages"]) == 18
    assert rows[-1]["subknowledge_ids"] == ["p:r02", "p:r01"]
    groups["daily"][0]["sources"] = []
    with pytest.raises(ValueError):
        parse(json.dumps(groups), item)
    groups["daily"].pop(0)
    with pytest.raises(ValueError):
        parse(json.dumps(groups), item)

def test_angle_batch_rejects_repeated_openings_and_invalid_citations():
    import pytest
    from llm_platform_worker import parent_dialogue_angles as angles

    plan = angles.plan([{"id": "p:r01", "statement": "河水从山地向海洋流动"}])
    data = {}
    for key, sources in plan.items():
        data[key] = {"opening": [key + "怎么讲？", key + "可以从这里开始。"],
                     "grounded1": {"user": key + "跟这有什么联系？", "before": "", "fact": sources[0][1][0], "after": "。"},
                     "closing": [[key + "还能怎么看？", key + "可以换个角度。"]]}
        if key.startswith("daily_"):
            data[key]["grounded1"] = {"situation": "书里说", "fact": sources[0][1][0], "concern": "怎么画？", "reply": "挑你喜欢的画。"}
    item = {"parent_id": "p", "angle_plan": plan}
    rows, audit = angles.parse(json.dumps(data), item)
    assert len(rows) == 40 and audit["pair_count"] == 780
    first, second = list(data)[:2]
    data[second]["opening"] = data[first]["opening"]
    with pytest.raises(ValueError, match="重复"):
        angles.parse(json.dumps(data), item)
    data[first]["grounded1"]["fact"] = "材料没有说过的话"
    with pytest.raises(ValueError, match="引用"):
        angles.parse(json.dumps(data), item)

def test_free_dialogue_review_sees_finished_lines_not_planned_ids():
    from llm_platform_worker import parent_dialogue_review as review

    sample = {key: [[key + "？", key + "。"], ["后来呢？", key], ["明白了。", key]] for key in review.KEYS}
    rows, audit = review.messages(json.dumps(sample), "p")
    original = [row["messages"].copy() for row in rows]
    checks = []

    async def verify(item, **options):
        checks.append(item["prompt"])
        raw = json.dumps({"facts": [{"turn": 1, "claim": "水从高处往下流", "source": 2}]})
        return item, (raw, 1, False), True, 1

    evidence = [{"id": "p:r01", "statement": "亚洲的纬度跨度很大"}, {"id": "p:r02", "statement": "河流自高地流出"}]
    receipts = asyncio.run(review.attribute(rows, {"reference_children": evidence}, verify))
    assert len(receipts) == len(checks) == 36 and audit["pair_count"] == 630
    assert [row["messages"] for row in rows] == original
    assert all(row["subknowledge_ids"] == ["p:r02"] for row in rows)

def test_fixed_turn_protocol_uses_a_single_request_and_keeps_model_lines(tmp_path):
    from collections import Counter
    from llm_platform_worker import parent_dialogue_once as protocol

    values = {key: {"turns": [[key + str(i), "回答"] for i in range(n)],
                    "facts": [{"turn": 1, "claim": "引用事实", "source": 1}]}
              for key, n in zip(protocol.KEYS, protocol.LENGTHS, strict=True)}
    calls = []
    async def once(item, *, full_budget):
        calls.append(item)
        assert full_budget and len(calls) == 1
        return item, (json.dumps(values), 1, False), True, 0
    report = {}
    item = {"style": "parent_dialogue_v5", "source_ordinal": 0, "parent_id": "p", "child_ids": ["p:r01"]}
    partial = tmp_path / "data.partial"
    with partial.open("w", encoding="utf8") as stream:
        asyncio.run(generate([item], once, stream, {}, report, lambda *a, **k: None, tmp_path))
    rows = json.loads(partial.read_text("utf8"))["dialogue_records"]
    assert Counter(len(row["messages"]) // 2 for row in rows) == {5: 12, 6: 12, 7: 8, 8: 2, 9: 1, 10: 1}
    assert len(calls) == report["raw_completed_requests"] == 1
    assert rows[-1]["messages"][0]["content"] == values[protocol.KEYS[-1]]["turns"][0][0]

def test_half_run_uses_the_same_turns_and_angles_as_the_full_run():
    from collections import Counter
    from llm_platform_worker.parent_dialogue_once import FULL_PLAN, HALF_PLAN, prepare

    assert Counter(key.split("_")[0] for key in HALF_PLAN) == {"knowledge": 10, "correction": 4, "everyday": 4}
    assert sum(HALF_PLAN.values()) == 112
    shapes = prepare([{}], HALF_PLAN)["properties"]
    for key, turns in HALF_PLAN.items():
        field = shapes[key]["properties"]["turns"]
        assert field["minItems"] == field["maxItems"] == FULL_PLAN[key] == turns


def test_single_pass_bounded_lines_and_partial_recovery():
    import re
    from llm_platform_worker.parent_dialogue_once import DECODE_PATTERN, recover_groups

    for n in range(162):
        assert bool(re.fullmatch(DECODE_PATTERN, "字" * n)) == (1 <= n <= 160)
    raw = json.dumps({"knowledge_01": {"turns": [["问题", "回答"]] * 5},
                      "knowledge_02": {"turns": []}})[:-1] + ', "knowledge_03": {"turns": ['
    recovered = recover_groups(raw, {"parent_id": "p", "child_ids": []})
    assert list(recovered) == ["knowledge_01"]
    assert len(recovered["knowledge_01"]["messages"]) == 10


def test_single_pass_scheduler():
    from llm_platform_worker.data_generation_runtime import single_pass_limits

    for batch, cap, count, expected in [
        ("auto", 8, 10, 2),
        ("auto", 1, 10, 1),
        ("auto", 8, 1, 1),
        (4, 8, 10, 4),
        (4, 8, 3, 3),
        (4, 128, 10, 4),
    ]:
        cfg = SimpleNamespace(batch_size=batch, max_batch_size=cap)
        limits = {"enforce_eager": True}
        report = {}
        source = iter(range(count))
        assert list(single_pass_limits(cfg, limits, source, report)) == list(range(count))
        assert limits["max_num_seqs"] == report["submission_window"] == expected
        assert report["enforce_eager"] is limits["enforce_eager"] is False
        assert report["decode_policy"] == "single_pass_decode_v1"
        assert limits["max_num_batched_tokens"] == 512
        assert report["selection"] == ("manual" if batch != "auto" else "bounded_auto")


def test_single_pass_does_not_accept_engine_overrides():
    import pytest
    from llm_platform_core.data_generation import DataGenerationCreate
    from pydantic import ValidationError

    params = dict(name="test", input_dataset_version_id="data", mother_dataset_version_id="mother",
                  model_weight_version_id="weight", prompt_version="parent-dialogue-v5",
                  engine="vllm", document_mode="whole", text_field="dense_note", styles=["textbook"])
    DataGenerationCreate(**params)
    assert DataGenerationCreate(**params, validation_retry_limit=0).validation_retry_limit == 0
    assert DataGenerationCreate(**params).single_pass_kv_dtype == "auto"
    assert DataGenerationCreate(**params, single_pass_kv_dtype="fp8").single_pass_kv_dtype == "fp8"
    for override in ({"fact_input_selection": "chinese_ready"}, {"single_pass_cuda_graphs": False}, {"enforce_eager": True},
                     {"engine": "transformers"}, {"compilation_config": {}}):
        with pytest.raises(ValidationError):
            DataGenerationCreate(**(params | override))


def test_single_pass_journals_loop_and_continues(tmp_path):
    from llm_platform_worker.parent_dialogue_once import FULL_PLAN

    items = [dict(style="parent_dialogue_v5", source_ordinal=i, parent_id=str(i), child_ids=["c"])
             for i in range(2)]
    valid = json.dumps({key: {"turns": [[key + str(i), "回答"] for i in range(n)]}
                        for key, n in FULL_PLAN.items()})

    async def request(job, *, full_budget):
        result = ("那" * 8, 8, "repetition") if job == items[0] else (valid, 50, False)
        return job, result, full_budget, 0

    report = {"validation_retry_limit": 0}
    with (tmp_path / "partial").open("w+", encoding="utf8") as stream, (tmp_path / "skip").open("w+", encoding="utf8") as skips:
        asyncio.run(generate(items, request, stream, {}, report, lambda *a, **k: None, tmp_path, skip_stream=skips))
        skips.seek(0)
        stream.seek(0)
        assert json.loads(skips.read())["metadata"]["parent_id"] == "0"
        assert json.loads(stream.read())["metadata"]["parent_id"] == "1"
        assert report["raw_completed_requests"] == 2


def test_zero_retry_recovers_invalid_raw_without_resampling(tmp_path):
    previous = tmp_path / "ad65a30f-1a93-414a-8834-6ad61e90b8bd"
    previous.mkdir()
    (previous / "one-pass-35.json").write_text("{}", encoding="utf8")
    current = tmp_path / "current"
    current.mkdir()
    report = {"validation_retry_limit": 0, "resumed_from": "dataset-" + previous.name}
    item = dict(style="parent_dialogue_v5", source_ordinal=35, parent_id="p", child_ids=["c"])
    with (current / "partial").open("w+") as stream, (current / "skip").open("w+", encoding="utf8") as skips:
        asyncio.run(generate([item], None, stream, {}, report, lambda *a, **k: None, current, skip_stream=skips))
        skips.seek(0)
        assert json.loads(skips.read())["reason"] == "dialogue_validation"
        assert stream.tell() == 0
        assert report["recovered_raw_records"] == 1


def test_single_pass_retry_keeps_only_valid_groups(tmp_path):
    import pytest
    from llm_platform_worker.parent_dialogue_once import FULL_PLAN

    valid = json.dumps({key: {"turns": [[key + str(i), "回答"] for i in range(n)]}
                        for key, n in FULL_PLAN.items()})
    item = {"style": "parent_dialogue_v5", "source_ordinal": 5, "parent_id": "p", "child_ids": ["c"]}
    for limit, truncated, recover in [(0, False, False), (1, True, True), (1, "repetition", True), (1, False, True), (1, False, False)]:
        calls = []
        report = {"validation_retry_limit": limit}

        async def request(job, *, full_budget, validation_retry=0):
            calls.append(validation_retry)
            good = validation_retry and recover
            broken = "那" * 8 if truncated == "repetition" else '{"incomplete":'
            if truncated == "repetition" and validation_retry:
                assert job["rejected_loop"] == "那" * 4
                assert "rejected_loop" not in item
            return job, (valid if good else broken, 50, truncated if not good else False), full_budget, validation_retry

        with (tmp_path / "partial").open("w+", encoding="utf8") as stream:
            run = generate([item], request, stream, {}, report, lambda *a, **k: None, tmp_path)
            if recover:
                asyncio.run(run)
                stream.seek(0)
                assert len(json.loads(stream.read())["dialogue_records"]) == 36
                assert (tmp_path / "one-pass-5-retry-1.json").read_text("utf8") == valid
            else:
                with pytest.raises(ValueError):
                    asyncio.run(run)
                assert stream.tell() == 0
            assert calls == list(range(limit + 1))
            assert report["raw_generated_tokens"] == 50 * len(calls)
            assert report["raw_completed_requests"] == len(calls)
            assert report.get("validation_retries", 0) == limit
            expected = "那" * 8 if truncated == "repetition" else '{"incomplete":'
            assert (tmp_path / "one-pass-5.json").read_text("utf8") == expected


def test_long_dialogue_cache_window_and_retry_filter():
    from llm_platform_worker.data_generation_runtime import single_pass_window
    from llm_platform_worker.parent_dialogue_runtime import rejected_loop

    cfg = SimpleNamespace(single_pass_group_count=36, max_new_tokens=20480)
    assert single_pass_window(cfg, 4, 39000, 1850) == 3
    assert single_pass_window(cfg, 4, 39000, 4800) == 2
    assert single_pass_window(cfg, 4, 100000, 4800) == 4
    assert single_pass_window(cfg, 4, None, 1000) == 2
    assert single_pass_window(cfg, 1, 2000, 1000) == 1
    assert rejected_loop("开头" + "那" * 8) == "那" * 4
    assert rejected_loop("14:00." * 8) == "14:00." * 4
    assert rejected_loop("正常对话") is None
