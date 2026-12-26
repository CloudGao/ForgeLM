"""Packed causal Trainer adapter for the platform's logical-batch-preserving SFT tuner."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from llm_platform_core.sft_autotune import SFT_AUTOTUNE_PROTOCOL, partial_fusion_candidates, sft_fusion_candidates
from llm_platform_core.training_performance import (
    memory_dominated_candidate, performance_candidate_passes, performance_memory_headroom,
    projected_candidate_memory, projected_memory_dominated_candidate, select_performance_candidate,
)

GROUPS = "_forgelm_loss_groups"
SLOT = "_forgelm_runtime_slot"
EMPTY = "_forgelm_runtime_empty"


def emit(kind, **payload):
    print(json.dumps({"event": kind, **payload}), flush=True)


def rng_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3]:
        torch.cuda.set_rng_state_all(state[3])


def model_inputs(batch):
    return {k: v for k, v in batch.items() if not k.startswith("_forgelm")}


def fuse_batches(batches):
    """Preserve every document and original mean-loss boundary exactly."""
    if not batches:
        raise ValueError("Cannot fuse an empty SFT batch")
    device = batches[0]["input_ids"].device
    result = {}
    for key in ("input_ids", "labels", "position_ids"):
        if any(b[key].ndim != 2 or b[key].shape[0] != 1 for b in batches):
            raise ValueError("SFT fusion requires singleton packed streams")
        result[key] = torch.cat([b[key] for b in batches], dim=1)
    boundaries = [torch.zeros(1, dtype=torch.int32, device=device)]
    docs, loss_groups = [], []
    offset = next_doc = 0
    for b in batches:
        ids = b["document_ids"]
        docs.append(ids + next_doc)
        cu = b["cu_seqlens"].reshape(-1)
        # CPU-generated packed streams are isolated, without padding segments.
        next_doc += cu.numel() - 1
        boundaries.append(cu[1:] + offset)
        end = offset + b["input_ids"].shape[1]
        loss_groups.append((offset, end))
        offset = end
    result["document_ids"] = torch.cat(docs, dim=1)
    result["cu_seqlens"] = torch.cat(boundaries).reshape(1, -1)
    result["max_seqlen"] = max(int(b["max_seqlen"]) for b in batches)
    result[GROUPS] = loss_groups
    return result


def execution_slots(originals, factor, *, prefix_only=False):
    """Keep Trainer's original loop length and optimizer synchronization slots."""
    if factor < 1:
        raise ValueError("Fusion factor must be positive")
    slots = []
    starts = (0, *range(factor, len(originals))) if prefix_only else range(0, len(originals), factor)
    for start in starts:
        width = 1 if prefix_only and start else factor
        group = originals[start:start + width]
        first = dict(group[0]) if len(group) == 1 else fuse_batches(group)
        # The native callback observes logical cursors at their original slots.
        first.update({k: v for k, v in group[0].items() if k.startswith("_forgelm")})
        first[SLOT] = start
        slots.append(first)
        for index, batch in enumerate(group[1:], start + 1):
            slots.append({**{k: v for k, v in batch.items() if k.startswith("_forgelm")},
                          "input_ids": batch["input_ids"][:, :0], EMPTY: True, SLOT: index})
    return slots


class GroupedLinearLoss(torch.nn.Module):
    """Adapt a shifted linear CE provider without materializing full vocabulary logits."""
    def __init__(self, provider, groups):
        super().__init__()
        self.provider = provider
        self.groups = groups
        self.called = False

    def forward(self, hidden, targets, weight):
        if targets.shape[-1] != self.groups[-1][1] - 1:
            raise ValueError("Expected shifted causal targets")
        self.called = True
        return torch.stack([
            self.provider(hidden[..., start:end - 1, :], targets[..., start:end - 1], weight)
            for start, end in self.groups
        ]).sum()


def packed_group_loss(model, inputs):
    """Sum original pack means, rather than reweighting them by token length."""
    groups = inputs[GROUPS]
    values = model_inputs(inputs)
    labels = values["labels"]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=labels.is_cuda):
        # Scope the provider to this synchronous forward only. Keep the model's
        # original module tree for backward, state_dict and checkpoint writes.
        provider = getattr(model, "fused_linear_cross_entropy", None)
        if isinstance(provider, torch.nn.Module) and not getattr(model, "training_linear_cross_entropy", None):
            grouped = GroupedLinearLoss(provider, groups)
            try:
                model.fused_linear_cross_entropy = grouped
                result = model(**values)
                if grouped.called:
                    return result.loss
            finally:
                model.fused_linear_cross_entropy = provider
        values.pop("labels")
        logits = model(**values, use_cache=False).logits
        losses = []
        for start, end in groups:
            scores = logits[..., start:end - 1, :].reshape(-1, logits.size(-1))
            targets = labels[..., start + 1:end].reshape(-1)
            losses.append(torch.nn.functional.cross_entropy(scores.float(), targets, ignore_index=-100))
        return torch.stack(losses).sum()


def compatible_batches(batches):
    required = {"input_ids", "labels", "position_ids", "document_ids", "cu_seqlens", "max_seqlen"}
    return all(set(model_inputs(b)) == required and b["input_ids"].ndim == 2
               and b["input_ids"].shape[0] == 1 for b in batches)


def compare_gradients(reference, parameters):
    error = norm = other_norm = dot = 0.0
    for old, p in zip(reference, parameters, strict=True):
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise ValueError("SFT probe produced missing or non-finite gradients")
        value = p.grad.detach().float().cpu()
        delta = value - old
        error += delta.double().square().sum().item()
        norm += old.double().square().sum().item()
        other_norm += value.double().square().sum().item()
        dot += (old.double() * value.double()).sum().item()
    return {"gradient_relative_l2": (error / max(norm, 1e-30)) ** 0.5,
            "gradient_cosine": dot / max((norm * other_norm) ** 0.5, 1e-30)}


class ProbeMemoryLimit(RuntimeError):
    pass


class AdamProbeState:
    """Temporarily exercise the real optimizer, then restore every state tensor."""
    def __init__(self, model, optimizer):
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.values = [p.detach().cpu().clone() for p in self.parameters]
        self.optimizer = optimizer
        self.state = {p: {key: (value.detach().cpu().clone(), value.device) if isinstance(value, torch.Tensor)
                          else copy.deepcopy(value) for key, value in state.items()}
                      for p, state in optimizer.state.items()}

    @torch.no_grad()
    def restore(self):
        for p, value in zip(self.parameters, self.values, strict=True):
            p.copy_(value)
        for p in list(self.optimizer.state):
            if p not in self.state:
                del self.optimizer.state[p]
        for p, saved in self.state.items():
            state = self.optimizer.state[p]
            for key in list(state):
                if key not in saved:
                    del state[key]
            for key, value in saved.items():
                if isinstance(value, tuple) and isinstance(value[0], torch.Tensor):
                    tensor, device = value
                    if key in state and isinstance(state[key], torch.Tensor) and state[key].device == device:
                        state[key].copy_(tensor)
                    else:
                        state[key] = tensor.to(device).clone()
                else:
                    state[key] = copy.deepcopy(value)

    def updates(self):
        for p, old in zip(self.parameters, self.values, strict=True):
            yield p.detach().float().cpu() - old.float()


def update_comparison(reference, updates):
    error = norm = other_norm = dot = 0.0
    for old, new in zip(reference, updates, strict=True):
        if not torch.isfinite(new).all():
            raise ValueError("SFT probe produced a non-finite Adam update")
        error += (old.double() - new.double()).square().sum().item()
        norm += old.double().square().sum().item()
        other_norm += new.double().square().sum().item()
        dot += (old.double() * new.double()).sum().item()
    return {"update_relative_l2": (error / max(norm, 1e-30)) ** 0.5,
            "update_cosine": (1.0 if norm == other_norm == 0 else dot / max((norm * other_norm) ** 0.5, 1e-30))}


def tune(trainer, originals, policy):
    model = trainer.model
    parameters = [p for p in model.parameters() if p.requires_grad]
    initial_rng = rng_state()
    baseline = {"micro_batch_size": 1,
                "activation_checkpointing": bool(trainer.args.gradient_checkpointing),
                "checkpoint_every_n_layers": 1}
    total = torch.cuda.get_device_properties(trainer.args.device).total_memory / 1024**2
    headroom = performance_memory_headroom(total)
    optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    # Adam allocates moment buffers lazily on the first update of fresh training.
    missing_state_mb = sum(2 * p.numel() * p.element_size() for p in parameters
                           if not optimizer.state.get(p)) / 1024**2
    reference = None
    update_reference = None
    verification_reference = None
    snapshot = None
    verification = []
    verification_examples = 0
    # Only use the Adam acceptance rule when full CPU rollback and an independent
    # lookahead batch are available. Otherwise retain the strict gradient rule.
    dataset = trainer.train_dataset
    begin = (trainer.state.global_step + 1) * trainer.args.gradient_accumulation_steps
    end = min(len(dataset), begin + trainer.args.gradient_accumulation_steps)
    if getattr(dataset, "pack_boundaries", None) is not None and end > begin:
        verification_examples = int(dataset.pack_boundaries[end] - dataset.pack_boundaries[begin])
    capacity = {"verification_examples": verification_examples}
    if not isinstance(optimizer, torch.optim.AdamW):
        capacity["reason"] = "unsupported_optimizer"
    elif verification_examples < 32:
        capacity["reason"] = "insufficient_verification_examples"
    elif not callable(getattr(dataset, "_packed_example", None)):
        capacity["reason"] = "missing_packed_example"
    else:
        from .resource_capacity import training_snapshot_capacity
        capacity.update(training_snapshot_capacity())
        available = capacity["available_bytes"]
        required = 5 * sum(p.numel() * p.element_size() for p in parameters)
        required += sum(v.numel() * v.element_size() for s in optimizer.state.values()
                        for v in s.values() if isinstance(v, torch.Tensor)) + 3 * 1024**3
        capacity["required_bytes"] = required
        if available is None:
            capacity["reason"] = "host_memory_unknown"
        elif available <= required:
            capacity["reason"] = "insufficient_memory"
        else:
            verification = [trainer.data_collator([dataset._packed_example(i)]) for i in range(begin, end)]
            snapshot = AdamProbeState(model, optimizer)
    if snapshot is None:
        emit("log", level="warning", message="无法进行 AdamW 回滚验证，使用严格梯度门槛",
             snapshot_capacity=capacity)
    rows, skipped = [], []
    digest = hashlib.sha256()
    for batch in originals:
        for key in ("input_ids", "labels", "cu_seqlens"):
            digest.update(batch[key].detach().cpu().contiguous().numpy().tobytes())
    tokens = sum(b["input_ids"].numel() for b in originals)
    chosen = baseline

    def guard(_module, _inputs, _output):
        free, gpu_capacity = torch.cuda.mem_get_info()
        external = max(0, gpu_capacity - free - torch.cuda.memory_reserved()) / 1024**2
        if torch.cuda.memory_reserved() / 1024**2 + external + missing_state_mb > total - headroom:
            raise ProbeMemoryLimit("SFT candidate exceeded device memory budget")

    def measure(config):
        slots = execution_slots(originals, config["micro_batch_size"],
                                prefix_only=config.get("fuse_prefix_only", False))
        losses = []
        torch.cuda.synchronize()
        started = time.perf_counter()
        for batch in slots:
            if batch.get(EMPTY):
                continue
            if GROUPS in batch:
                loss = packed_group_loss(model, batch)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**model_inputs(batch)).loss
            (loss / len(originals)).backward()
            losses.append(loss.detach())
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        return elapsed, torch.stack(losses).sum().item() / len(originals)

    try:
        full = sft_fusion_candidates(len(originals), baseline["activation_checkpointing"],
                                     baseline["checkpoint_every_n_layers"])
        for config in full + partial_fusion_candidates(len(originals), baseline):
            if config.get("fuse_prefix_only") and any(
                row["status"] == "passed" and not row["configuration"].get("fuse_prefix_only")
                for row in rows[1:]
            ):
                break
            reason = None
            projected = projected_candidate_memory(config, rows)
            if len(rows) >= policy["max_candidates"]:
                reason = "candidate_budget"
            elif memory_dominated_candidate(config, rows):
                reason = "measured_memory_limit"
            elif projected_memory_dominated_candidate(config, skipped):
                reason = "projected_memory_envelope"
            elif projected is not None and projected + missing_state_mb > total - headroom:
                reason = "projected_memory_limit"
            if reason:
                skipped.append({"configuration": config, "reason": reason})
                continue
            row = {"configuration": config}
            hooks = []
            try:
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                hooks = [model.register_forward_hook(guard)]
                for _ in range(policy["warmup_batches"]):
                    restore_rng(initial_rng)
                    model.zero_grad(set_to_none=True)
                    measure(config)
                seconds, losses = [], []
                for _ in range(policy["measurement_batches"]):
                    restore_rng(initial_rng)
                    model.zero_grad(set_to_none=True)
                    duration, loss = measure(config)
                    seconds.append(duration)
                    losses.append(loss)
                if reference is None:
                    reference = [p.grad.detach().float().cpu().clone() for p in parameters]
                    baseline_loss = losses[0]
                comparison = compare_gradients(reference, parameters)
                free, gpu_capacity = torch.cuda.mem_get_info()
                external = max(0, gpu_capacity - free - torch.cuda.memory_reserved()) / 1024**2
                row.update(comparison, loss_absolute_difference=max(abs(x - baseline_loss) for x in losses),
                           losses=losses, peak_reserved_mb=torch.cuda.max_memory_reserved() / 1024**2,
                           non_allocator_memory_mb=external, lazy_optimizer_reserve_mb=missing_state_mb,
                           tokens_per_second=tokens * len(seconds) / sum(seconds), seconds=seconds)
                if snapshot is not None:
                    try:
                        if trainer.args.max_grad_norm > 0:
                            torch.nn.utils.clip_grad_norm_(parameters, trainer.args.max_grad_norm)
                        optimizer.step()
                        if update_reference is None:
                            update_reference = list(snapshot.updates())
                        row.update(update_comparison(update_reference, snapshot.updates()))
                        checked_losses = []
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                            for batch in verification:
                                values = {k: v.to(trainer.args.device) if isinstance(v, torch.Tensor) else v
                                          for k, v in model_inputs(batch).items()}
                                checked_losses.append(float(model(**values).loss))
                        checked = sum(checked_losses) / len(checked_losses)
                        if verification_reference is None:
                            verification_reference = checked
                        row.update(numerical_validation="sft-preserved-loss-groups-adam-v1",
                                   max_loss_absolute_difference=row["loss_absolute_difference"],
                                   verification_loss=checked, verification_examples=verification_examples,
                                   verification_loss_absolute_difference=abs(checked - verification_reference))
                    finally:
                        snapshot.restore()
                limit = total - headroom - external - missing_state_mb
                row["memory_passed"] = row["peak_reserved_mb"] <= limit
                row["status"] = "passed" if performance_candidate_passes(row, limit) else "rejected"
                if row["status"] == "rejected":
                    row["reason"] = "numerical_validation" if row["memory_passed"] else "memory_limit"
            except (torch.cuda.OutOfMemoryError, ProbeMemoryLimit) as exc:
                row.update(status="oom", memory_passed=False, reason=str(exc))
            finally:
                for hook in hooks:
                    hook.remove()
                model.zero_grad(set_to_none=True)
                if snapshot is not None:
                    snapshot.restore()
                torch.cuda.empty_cache()
            rows.append(row)
            emit("resource.sft_autotune.candidate", schema_version=SFT_AUTOTUNE_PROTOCOL, **row)
            if len(rows) == 1 and row["status"] != "passed":
                # Preserve an already running baseline if the host has little
                # spare memory; no unverified larger configuration is adopted.
                break
        if rows and rows[0]["status"] == "passed":
            chosen = select_performance_candidate(rows)
        report = {"schema_version": SFT_AUTOTUNE_PROTOCOL, "source_step": trainer.state.global_step,
                  "logical_microbatches": len(originals), "input_digest": digest.hexdigest(),
                  "view_identity": getattr(dataset, "view", {}).get("identity_hash"),
                  "logical_micro_batch_tokens": dataset.packed_token_budget,
                  "physical_micro_batch_token_limit": dataset.packed_token_budget * chosen["micro_batch_size"],
                  "raw_tokens_in_probe_update": tokens, "committed_probe_optimizer_updates": 0,
                  "adam_rollback_validation": snapshot is not None, "snapshot_capacity": capacity,
                  "loss_policy": "sum_original_pack_means_over_logical_accumulation",
                  "candidates": rows, "skipped_candidates": skipped, "recommendation": chosen,
                  "memory_headroom_mb": headroom, "status": "measured" if reference is not None else "baseline_fallback"}
        emit("resource.sft_autotune.resolved", **report)
        root = os.environ.get("LLM_PLATFORM_RUN_DIR")
        if root:
            path = Path(root) / "runtime" / f"sft-autotune-step-{trainer.state.global_step}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return chosen
    finally:
        if snapshot is not None:
            snapshot.restore()
        model.zero_grad(set_to_none=True)
        restore_rng(initial_rng)
        torch.cuda.empty_cache()


def runtime_trainer_type(base, policy):
    class SFTAutotuneTrainer(base):
        def get_batch_samples(self, epoch_iterator, num_batches, device):
            originals, count = super().get_batch_samples(epoch_iterator, num_batches, device)
            if not originals:
                return originals, count
            if not hasattr(self, "_sft_config"):
                supported = (len(originals) > 1 and compatible_batches(originals)
                             and getattr(self.train_dataset, "packed_token_budget", None)
                             and self.accelerator.num_processes == 1 and self.args.device.type == "cuda"
                             and not self.model_accepts_loss_kwargs and self.compute_loss_func is None
                             and self.label_smoother is None and type(self).compute_loss is SFTAutotuneTrainer.compute_loss
                             and self.args.bf16 and not self.is_deepspeed_enabled and not self.is_fsdp_enabled
                             and not getattr(self, "forgelm_cpu_optimizer", False)
                             and not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
                                         or isinstance(m, torch.nn.Dropout) and m.p for m in self.model.modules()))
                if not supported:
                    self._sft_config = None
                    emit("resource.sft_autotune.unsupported", schema_version=SFT_AUTOTUNE_PROTOCOL,
                         reason="Requires single-GPU BF16 packed SFT with original mean-loss accumulation")
                else:
                    try:
                        self._sft_config = tune(self, originals, policy)
                    except (ValueError, TypeError, AttributeError, NotImplementedError) as exc:
                        self._sft_config = None
                        emit("resource.sft_autotune.unsupported", reason=str(exc))
            if not self._sft_config or self._sft_config["micro_batch_size"] == 1:
                return originals, count
            if not compatible_batches(originals):
                return originals, count
            self._sft_originals = [dict(b) for b in originals]
            self._sft_replay = False
            self._sft_logged = torch.zeros((), device=device)
            return execution_slots(originals, self._sft_config["micro_batch_size"],
                                   prefix_only=self._sft_config.get("fuse_prefix_only", False)), count

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if GROUPS not in inputs:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            loss = packed_group_loss(model, inputs)
            return (loss, {"loss": loss}) if return_outputs else loss

        def training_step(self, model, inputs, *args, **kwargs):
            slot = inputs.pop(SLOT, None)
            if slot is None:
                return super().training_step(model, inputs, *args, **kwargs)
            if slot == 0:
                # Trainer restores checkpoint RNG after get_batch_samples.
                self._sft_rng = rng_state()
            empty = inputs.pop(EMPTY, False)
            value = torch.zeros((), device=self.args.device)
            if not self._sft_replay and not empty:
                try:
                    value = super().training_step(model, inputs, *args, **kwargs)
                except torch.cuda.OutOfMemoryError:
                    if self._sft_config["micro_batch_size"] == 1:
                        raise
                    self._sft_replay = True
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
            if self._sft_replay and slot == len(self._sft_originals) - 1:
                self._sft_config["micro_batch_size"] = 1
                restore_rng(self._sft_rng)
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                total = torch.zeros((), device=self.args.device)
                for original in self._sft_originals:
                    total += super().training_step(model, model_inputs(original), *args, **kwargs)
                value = total - self._sft_logged
                emit("resource.sft_autotune.fallback", source_step=self.state.global_step,
                     reason="OOM: replayed complete logical update before optimizer commit", recommendation=self._sft_config)
            self._sft_logged += value
            return value

    return SFTAutotuneTrainer


def install(policy):
    import transformers
    base = transformers.Trainer
    # The bridge preserves logical slots in the tested Transformers 5.x loop.
    # A changed loop is an explicit unsupported runtime, never a silent update.
    try:
        loop = inspect.getsource(base._run_epoch)
        step = inspect.getsource(base.training_step)
    except (AttributeError, OSError, TypeError):
        loop = step = ""
    if not all(token in loop for token in ("self.get_batch_samples(",
            "self.current_gradient_accumulation_steps = len(batch_samples)",
            "for i, inputs in enumerate(batch_samples)", "self.optimizer.step()")) or "loss / self.current_gradient_accumulation_steps" not in step:
        return {"schema_version": SFT_AUTOTUNE_PROTOCOL, "status": "unsupported",
                "reason": "Trainer loop does not expose the verified logical accumulation contract"}
    transformers.Trainer = runtime_trainer_type(base, policy)
    return {"schema_version": SFT_AUTOTUNE_PROTOCOL, "status": "installed", "policy": policy,
            "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
