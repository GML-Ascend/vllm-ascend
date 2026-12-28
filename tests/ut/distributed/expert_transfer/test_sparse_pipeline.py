# SPDX-License-Identifier: Apache-2.0
import random
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ascend_config import ExpertOffloadConfig
from vllm_ascend.distributed.expert_transfer.sparse_pipeline import SparsePipeline
from vllm_ascend.distributed.expert_transfer.tiered_policy import TieredPolicy


@pytest.mark.parametrize("budget", [0, 1, 2])
def test_sparse_assembly(monkeypatch, budget):
    events = []
    stream = SimpleNamespace(synchronize=lambda: events.append("drain"))
    compute = SimpleNamespace(wait_stream=lambda s: events.append(s))
    monkeypatch.setattr(torch.npu, "current_stream", lambda device: compute)
    rng = random.Random(910)
    layers = []
    for i in range(5):
        host = {"weight": torch.arange(24) + 100 * i, "scale": torch.arange(24) + 1000 * i}
        layers.append(
            SimpleNamespace(
                layer_name=str(i),
                device="cpu",
                host_store=host,
                adapter=SimpleNamespace(load_experts=lambda h, ids, device: {k: v[list(ids)] for k, v in h.items()}),
                mapping=SimpleNamespace(update=lambda x: None),
                policy=TieredPolicy(24, 6),
                slot_to_expert=tuple(range(6)),
                resident={k: v[:6].clone() for k, v in host.items()},
            )
        )
    pool = SimpleNamespace(
        bindings=layers,
        buffers=[{k: torch.full_like(v, -1) for k, v in host.items()} for _ in range(2)],
        owners=layers[:2],
    )
    pipeline = SparsePipeline(pool, stream, budget)
    for step in range(45):
        for i, layer in enumerate(layers):
            if step == 12 and i == 2:
                continue  # discard an outstanding prediction on a layer skip
            selected = set(range(21)) if step < 11 else set(rng.sample(range(24), rng.randint(1, 24)))
            out = pipeline.prepare(layer, selected)
            assert events[-1] is stream
            assert pool.owners[i % 2] is None
            ids = list(selected)
            for k, source in layer.host_store.items():
                assert torch.equal(out[k][ids], source[ids])
                assert torch.equal(layer.resident[k], source[list(layer.slot_to_expert)])
        if step == 16:
            pipeline.drain()
            assert events[-1] == "drain" and pipeline.pending is None
    pipeline.drain()
    assert all(layer.policy.overflow > 0 for layer in layers)
    issued = sum(layer.policy.issued for layer in layers)
    useful = sum(layer.policy.useful for layer in layers)
    if budget:
        assert 0 < useful < issued
    else:
        assert issued == useful == 0


def test_sparse_forecast_confidence():
    p = TieredPolicy(32, 4)
    for target in ({15, 16}, {15, 17}, {15, 18}, {19, 20}):
        p.observe_sparse(p.seed, target, target, set(), {4, 5, 6})
    assert p.forecast({4, 5, 6}, p.seed, 2) == {15}
    assert not p.forecast({0, 1, 2}, p.seed, 2)
    assert not p.forecast({4, 5, 6}, (1, 2, 3, 15), 2)
    assert p.observe_sparse(p.seed, {2}, set(), {15}, None) == (p.seed, ())
    assert p.useful == 0 and p.misses == 8


@pytest.mark.parametrize("params", [{}, {"tiered": True, "eviction_policy": "slot_order"}])
def test_sparse_requires_heat(params):
    with pytest.raises(ValueError, match="tiered heat"):
        ExpertOffloadConfig(enabled=True, num_device_experts=8, sparse_pipeline=True, **params)


def test_live_width_switch_drains_and_keeps_heat():
    events = []
    layer = SimpleNamespace(policy=TieredPolicy(32, 8))
    pool = SimpleNamespace(bindings=[layer])
    pipeline = SparsePipeline(pool, SimpleNamespace(synchronize=lambda: events.append(True)), 2, 16)
    layer.policy.long[7] = 3
    budgets = []
    for width in [1, 4, 8, 15, 16, 64, 15, 9, 8, 4, 1]:
        pipeline.begin_batch(width)
        budgets.append(pipeline.budget)
        if width == 64:
            layer.policy.history.append(({3}, {5}))
            layer.policy.recent[5] = 1
            pipeline.active = True
            pipeline.pending = (layer, {5})
            pipeline.previous = {3}
    assert budgets == [0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0]
    assert events == [True]
    assert pipeline.pending is pipeline.previous is None
    assert not layer.policy.history and not layer.policy.recent.any()
    assert layer.policy.long[7] == 3


def test_adaptive_counts_requests_not_verification_tokens():
    from vllm_ascend.distributed.expert_transfer.expert_offload_manager import ExpertOffloadManager

    manager = ExpertOffloadManager()
    manager.pipeline = SparsePipeline(manager.full_pool, None, 2, 16)
    batch = SimpleNamespace(has_prefill=False, num_scheduled_tokens=[4] * 4)
    manager.prepare_batch(batch)
    assert manager.pipeline.budget == 0
    batch.num_scheduled_tokens = [4] * 16
    manager.prepare_batch(batch)
    assert manager.pipeline.budget == 2
    manager.prepare_batch(None)
    assert manager.pipeline.previous is None


@pytest.mark.parametrize("minimum, sparse, depth", [(-1, True, 1), (1, False, 2), (16, True, 0)])
def test_invalid_prefetch_min_requests(minimum, sparse, depth):
    with pytest.raises(ValueError):
        ExpertOffloadConfig(
            enabled=True,
            tiered=True,
            sparse_pipeline=sparse,
            lookahead=depth,
            prefetch_min_requests=minimum,
            num_device_experts=8,
        )


def test_native_copy_requires_explicit_sparse_opt_in():
    assert not ExpertOffloadConfig().native_sparse_copy
    with pytest.raises(ValueError, match="native_sparse_copy requires"):
        ExpertOffloadConfig(enabled=True, tiered=True, num_device_experts=8, native_sparse_copy=True)


def test_native_stage_separates_host_and_device_rows(monkeypatch):
    from contextlib import nullcontext

    from vllm_ascend.distributed.expert_transfer.native_staging import NativeStaging

    binding = object()
    calls = []
    native = NativeStaging.__new__(NativeStaging)
    views = {"scales": object()}
    plan = SimpleNamespace(stage=lambda ids, slots: calls.append((ids, slots)))
    native.plans = {id(binding): (plan, views)}
    monkeypatch.setattr(torch.npu, "stream", lambda _: nullcontext())
    out = native.stage(binding, None, {19, 4}, [(0, 9), (5, 8)])
    assert out is views
    assert calls == [([4, 19], []), ([9, 8], [0, 5])]
    native.stage(binding, None, set(), [])
    assert len(calls) == 2
