from types import SimpleNamespace

import pytest
torch = pytest.importorskip("torch")

from llm_platform_core.sft_autotune import sft_autotune_policy, sft_fusion_candidates
from llm_platform_core.training_performance import performance_candidate_passes
from llm_platform_worker.sft_autotune import (
    AdamProbeState, EMPTY, GROUPS, compatible_batches, execution_slots, fuse_batches, packed_group_loss,
    runtime_trainer_type,
)


def batch(ids, labels=None, cursor=1):
    ids = torch.tensor([ids])
    return {"input_ids": ids, "labels": ids.clone() if labels is None else torch.tensor([labels]),
            "position_ids": torch.arange(ids.numel()).reshape(1, -1),
            "document_ids": torch.zeros_like(ids), "cu_seqlens": torch.tensor([[0, ids.numel()]], dtype=torch.int32),
            "max_seqlen": ids.numel(), "_forgelm_example_offset": torch.tensor([cursor])}


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(12, 5)
        self.lm_head = torch.nn.Linear(5, 12, bias=False)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.lm_head(self.embedding(input_ids)))


def loss(model, b):
    return packed_group_loss(model, b if GROUPS in b else fuse_batches([b]))


def test_fused_provider_respects_shift_and_is_restored():
    class LinearCE(torch.nn.Module):
        def forward(self, hidden, labels, weight):
            scores = torch.nn.functional.linear(hidden, weight)
            return torch.nn.functional.cross_entropy(scores.flatten(0, 1), labels.flatten())

    class WithProvider(TinyModel):
        def forward(self, input_ids, labels, **kwargs):
            features = self.embedding(input_ids)[:, :-1]
            return SimpleNamespace(loss=self.fused_linear_cross_entropy(features, labels[:, 1:], self.lm_head.weight))

    m = WithProvider()
    m.fused_linear_cross_entropy = provider = LinearCE()
    a, b = batch([1, 2, 3]), batch([4, 5, 6, 7], [-100, -100, 6, 7])
    expected = m(**a).loss + m(**b).loss
    torch.testing.assert_close(loss(m, fuse_batches([a, b])), expected)
    assert m.fused_linear_cross_entropy is provider
    with pytest.raises(ValueError):
        loss(m, {**fuse_batches([a, b]), GROUPS: [(0, 4)]})
    assert m.fused_linear_cross_entropy is provider


def test_fusion_preserves_pack_mean_weight_not_token_weight():
    torch.manual_seed(4)
    m = TinyModel()
    a, b = batch([1, 2, 3], [-100, 2, 3]), batch([5, 6, 7, 8, 9], [-100, -100, 7, 8, 9])
    original = (loss(m, a) + loss(m, b)) / 2
    original.backward()
    grads = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    joined = fuse_batches([a, b])
    merged = loss(m, joined) / 2
    merged.backward()
    torch.testing.assert_close(merged, original)
    for old, p in zip(grads, m.parameters()):
        torch.testing.assert_close(old, p.grad)
    assert joined[GROUPS] == [(0, 3), (3, 8)]
    assert joined["cu_seqlens"].tolist() == [[0, 3, 8]]
    assert joined["document_ids"].tolist() == [[0, 0, 0, 1, 1, 1, 1, 1]]
    token_weighted = (loss(m, a) * 2 + loss(m, b) * 3) / 5
    assert not torch.isclose(original, token_weighted)


@pytest.mark.parametrize("length,factor", [(8, 2), (8, 4), (8, 8), (5, 4), (1, 8)])
def test_slots_keep_tail_and_original_cursors(length, factor):
    originals = [batch([1, 2, 3], cursor=i + 1) for i in range(length)]
    slots = execution_slots(originals, factor)
    assert len(slots) == length
    assert [b["_forgelm_example_offset"].item() for b in slots] == list(range(1, length + 1))
    assert sum(not b.get(EMPTY, False) for b in slots) == (length + factor - 1) // factor
    assert sum(b["input_ids"].numel() for b in slots) == sum(b["input_ids"].numel() for b in originals)


def test_candidates_preserve_effective_logical_batch_and_default_is_off():
    policy = sft_autotune_policy({"stages": [{"type": "sft", "performance": {"sft_autotune": {"mode": "auto"}}}]})
    assert policy["mode"] == "auto"
    assert all(not c["activation_checkpointing"] for c in sft_fusion_candidates(8, False))
    candidates = sft_fusion_candidates(8)
    assert {c["micro_batch_size"] for c in candidates} == {1, 2, 4, 8}
    assert all(8 % c["micro_batch_size"] == 0 for c in candidates)
    assert sft_autotune_policy({"stages": [{"type": "sft"}]})["mode"] == "off"
    assert sft_autotune_policy({"stages": [{"type": "pretrain"}]}) is None
    assert sft_autotune_policy({"stages": [{"type": "sft", "performance": {"sft_autotune": False}}]})["mode"] == "off"


def test_unknown_model_inputs_are_never_silently_discarded():
    sample = batch([1, 2, 3])
    assert compatible_batches([sample])
    assert not compatible_batches([{**sample, "attention_mask": torch.ones(1, 3)}])
    del sample["document_ids"]
    assert not compatible_batches([sample])


@pytest.mark.parametrize("key,value", [("max_candidates", 0), ("measurement_batches", True), ("mode", "fastest")])
def test_invalid_policy_rejected(key, value):
    with pytest.raises(ValueError):
        sft_autotune_policy({"stages": [{"type": "sft", "performance": {"sft_autotune": {key: value}}}]})


def test_oom_after_partial_backward_replays_entire_update_and_corrects_loss():
    class Base:
        def get_batch_samples(self, iterator, count, device):
            return [next(iterator) for _ in range(count)], None

        def training_step(self, model, inputs, *args, **kwargs):
            value = loss(model, inputs) / self.current_gradient_accumulation_steps
            value.backward()
            self.calls += 1
            # The second fused execution has already changed some gradients.
            if self.calls == 2:
                raise torch.cuda.OutOfMemoryError("simulated partial backward")
            return value.detach()

    torch.manual_seed(7)
    m = TinyModel()
    originals = [batch([1, 2, 3 + i], cursor=i + 1) for i in range(4)]
    original_loss = sum(loss(m, b) for b in originals) / 4
    original_loss.backward()
    expected = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    trainer = runtime_trainer_type(Base, {} )()
    trainer.model = m
    trainer.args = SimpleNamespace(device=torch.device("cpu"))
    trainer.state = SimpleNamespace(global_step=370)
    trainer._sft_config = {"micro_batch_size": 2, "activation_checkpointing": True, "checkpoint_every_n_layers": 1}
    trainer.current_gradient_accumulation_steps = 4
    trainer.calls = 0
    slots, _ = trainer.get_batch_samples(iter(originals), 4, torch.device("cpu"))
    logged = sum(trainer.training_step(m, dict(b)) for b in slots)
    torch.testing.assert_close(logged, original_loss.detach())
    for old, p in zip(expected, m.parameters()):
        torch.testing.assert_close(old, p.grad)
    assert trainer._sft_config["micro_batch_size"] == 1
    assert trainer.calls == 6


@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_adam_probe_restores_parameters_moments_and_step_even_after_failure(initialized, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(93)
    model = TinyModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, fused=True)
    def value():
        return model.embedding(torch.tensor([1, 2, 3], device=device)).square().mean() + model.lm_head.weight.square().mean()
    if initialized:
        value().backward()
        optimizer.step()
        optimizer.zero_grad()
    saved = AdamProbeState(model, optimizer)
    with pytest.raises(RuntimeError, match="verification failed"):
        try:
            value().backward()
            optimizer.step()
            raise RuntimeError("verification failed")
        finally:
            saved.restore()
    for p, old in zip(model.parameters(), saved.values):
        assert torch.equal(p.cpu(), old)
    assert len(optimizer.state) == len(saved.state)
    for p, state in saved.state.items():
        for key, value in state.items():
            assert torch.equal(optimizer.state[p][key].cpu(), value[0])


def test_sft_adam_acceptance_requires_update_and_lookahead_evidence():
    row = dict(peak_reserved_mb=6000, tokens_per_second=15000,
               gradient_relative_l2=.012, gradient_cosine=.99993,
               loss_absolute_difference=.00001)
    assert not performance_candidate_passes(row, 11000)
    row.update(numerical_validation="sft-preserved-loss-groups-adam-v1",
               update_relative_l2=.002, update_cosine=.999999, max_loss_absolute_difference=.00001,
               verification_loss=1.4, verification_loss_absolute_difference=.00002, verification_examples=60)
    assert performance_candidate_passes(row, 11000)
    for change in ({"update_relative_l2": .02}, {"verification_examples": 0},
                   {"verification_loss_absolute_difference": .002}, {"update_cosine": float("nan")}):
        assert not performance_candidate_passes({**row, **change}, 11000)


@pytest.mark.parametrize("factor", [4, 6])
def test_partial_fusion_preserves_gradients_and_cursor(factor):
    from llm_platform_core.sft_autotune import partial_fusion_candidates
    configs = partial_fusion_candidates(8, {"micro_batch_size": 1})
    assert [c["micro_batch_size"] for c in configs] == [6, 4]
    model = TinyModel()
    packs = [batch([1, 2, i + 3], cursor=i) for i in range(8)]
    slots = execution_slots(packs, factor, prefix_only=True)
    assert len(slots) == 8
    assert [int(s["_forgelm_example_offset"]) for s in slots] == list(range(8))
    assert sum(bool(s.get(EMPTY)) for s in slots) == factor - 1
    expected = sum(loss(model, b) for b in packs) / 8
    actual = sum(loss(model, b) for b in slots if not b.get(EMPTY)) / 8
    torch.testing.assert_close(actual, expected)
    for x, y in zip(torch.autograd.grad(actual, tuple(model.parameters())),
                    torch.autograd.grad(expected, tuple(model.parameters())), strict=True):
        torch.testing.assert_close(x, y)
