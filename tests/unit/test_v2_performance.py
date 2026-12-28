import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from llm_platform.v2.extensions import program
from llm_platform_core.training_performance import tune_execution
from llm_platform_worker.v2_program import collect


def measure(c, n):
    c = c["time"]
    if c == "oom":
        raise MemoryError
    return dict(seconds=[c] * n, peak_reserved_mb=30, gradient_relative_l2=0,
                gradient_cosine=1, loss_absolute_difference=0)


def test_select_and_protect(tmp_path):
    result = tune_execution([dict(time=t) for t in (1, 0.99, "oom", 0.8)], measure, tokens=32, limit_mb=100)
    assert result["chosen"] == dict(time=0.8)
    assert result["rows"][2]["status"] == "oom"
    assert tune_execution([dict(time=1), dict(time=0.99)], measure, tokens=32, limit_mb=100)["chosen"] == dict(time=1)
    with pytest.raises(ValueError, match="Unsafe"):
        tune_execution([dict(time=1), dict(time=2)], measure, tokens=32, limit_mb=10)
    for kind in ("train", "checkpoint", "recovery"):
        with pytest.raises(ValueError, match="probe"):
            collect(kind, {"parameters": {}}, tmp_path, {})
    result["rows"][3]["loss_absolute_difference"] = 1
    with pytest.raises(ValueError, match="probe"):
        collect("train", {"parameters": {}}, tmp_path, {"summary": {"performance_result": result}})


def test_preflight_auto():
    row = dict(id="x", entrypoint="train.py", capabilities=json.dumps(["train"]), protocol="test")
    db = SimpleNamespace(execute=lambda *args: SimpleNamespace(fetchall=lambda: [row]))
    inputs = [dict(family="C", version_id="v")]
    with pytest.raises(HTTPException):
        program(db, "train", inputs)
    assert program(db, "train", inputs, {"performance_mode": "off"})["extension_id"] == "x"
    row["capabilities"] = json.dumps(["train", "autotune"])
    assert program(db, "train", inputs)["extension_id"] == "x"
