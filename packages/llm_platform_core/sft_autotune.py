"""Stage-independent policy for SFT physical microbatch fusion."""

from .training_performance import automatic_performance_candidates

SFT_AUTOTUNE_PROTOCOL = "forgelm.sft-autotune.v1"


def sft_autotune_policy(payload):
    stages = payload.get("stages") or []
    if len(stages) != 1 or stages[0].get("type") != "sft":
        return None
    configured = (stages[0].get("performance") or {}).get("sft_autotune", {})
    if configured is False:
        return {"mode": "off"}
    if not isinstance(configured, dict):
        raise ValueError("performance.sft_autotune must be an object or false")
    mode = configured.get("mode", "off")
    if mode not in {"auto", "off"}:
        raise ValueError("SFT autotune mode must be auto or off")
    result = {"schema_version": SFT_AUTOTUNE_PROTOCOL, "mode": mode}
    for key, default, lower, upper in (("max_candidates", 6, 1, 12),
                                       ("warmup_batches", 1, 1, 3),
                                       ("measurement_batches", 2, 2, 6)):
        value = configured.get(key, default)
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"SFT autotune {key} must be an integer in [{lower}, {upper}]")
        result[key] = value
    return result


def sft_fusion_candidates(accumulation, checkpointing=True, interval=1):
    if type(accumulation) is not int or accumulation < 1:
        raise ValueError("SFT logical accumulation must be positive")
    rows = automatic_performance_candidates(
        {"micro_batch_size": 1, "activation_checkpointing": checkpointing,
         "checkpoint_every_n_layers": interval}, accumulation, 1)
    return [r for r in rows if r["activation_checkpointing"] == checkpointing
            and r["checkpoint_every_n_layers"] == interval]


def partial_fusion_candidates(accumulation, baseline):
    """One fused prefix plus singleton packs, without changing optimizer steps."""
    sizes = dict.fromkeys((accumulation * 3 // 4, accumulation // 2))
    return [{**baseline, "micro_batch_size": size, "fuse_prefix_only": True}
            for size in sizes if 1 < size < accumulation and size <= 64]
