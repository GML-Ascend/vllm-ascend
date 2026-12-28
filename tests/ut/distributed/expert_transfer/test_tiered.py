# SPDX-License-Identifier: Apache-2.0
import json
import random
from types import SimpleNamespace

import pytest

from vllm_ascend.ascend_config import ExpertOffloadConfig
from vllm_ascend.distributed.expert_transfer.tiered_policy import TieredPolicy, write_profile


def test_lossless_eviction_and_prefetch():
    rng = random.Random(123)
    policy = TieredPolicy(32, 12)
    resident = policy.seed
    weights = list(resident)
    for _ in range(1000):
        for speculative in (True, False):
            needed = set(rng.sample(range(32), rng.randint(1, 12)))
            old = resident
            resident, loads = policy.plan(resident, needed, speculative=speculative)
            for expert, slot in loads:
                assert expert not in old and old[slot] not in needed
                weights[slot] = expert
            assert tuple(weights) == resident
            assert len(set(resident)) == 12
            if not speculative:
                assert needed <= set(resident)
    with pytest.raises(ValueError, match="exceeds"):
        policy.plan(resident, set(range(15)))


def test_prior_and_profile(tmp_path):
    policy = TieredPolicy(12, 4, profile=True)
    policy.plan(policy.seed, {6, 7, 11})
    policy.plan(policy.seed, {7})
    dest = tmp_path / "profile.json"
    write_profile(dest, [SimpleNamespace(policy=policy, layer_name="layer")])
    prior = json.loads(dest.read_text())["layer"]
    assert prior["demand"] == 4 and prior["misses"] == 4
    assert TieredPolicy(12, 4, prior).seed[:3] == (7, 6, 11)
    with pytest.raises(ValueError):
        TieredPolicy(13, 4, prior)


def test_prediction_is_source_specific():
    policy = TieredPolicy(16, 4)
    policy.transitions["a", 0] = {5, 8}
    policy.transitions["a", 1] = {5, 10}
    assert policy.predict("a", {0, 1}, policy.seed) == {5}
    assert not policy.predict("b", {0, 1}, policy.seed)


@pytest.mark.parametrize(
    "params",
    [
        dict(lookahead=1),
        dict(tiered=True, lookahead=3),
        dict(tiered=True, first_layer=6, end_layer=6),
    ],
)
def test_options_rejected(params):
    with pytest.raises(ValueError):
        ExpertOffloadConfig(enabled=True, num_device_experts=12, **params)


def test_pressure_feedback():
    import uuid

    from vllm_ascend.distributed.expert_transfer.pressure import Admission, MissReporter

    name = uuid.uuid4().hex
    gate, sender = Admission(name), MissReporter(name)
    try:
        assert not gate.defer(1.0, 0, 3)
        assert not gate.defer(0.0, 2, 3)
        sender.report([SimpleNamespace(policy=SimpleNamespace(demand=10, misses=4))])
        assert [gate.defer(0.1, 2, 3) for _ in range(8)] == [True] * 7 + [False]
        sender.report([SimpleNamespace(policy=SimpleNamespace(demand=20, misses=4))])
        assert not gate.defer(0.1, 2, 3)
        assert gate.defer(0.95, 2, 3)
    finally:
        gate.sock.close()
        sender.sock.close()


def test_slot_order_control():
    base = dict(enabled=True, num_device_experts=8, eviction_policy="slot_order")
    with pytest.raises(ValueError):
        ExpertOffloadConfig(**base)
    with pytest.raises(ValueError):
        ExpertOffloadConfig(**base, tiered=True, lookahead=1)
    assert ExpertOffloadConfig(**base, tiered=True).eviction_policy == "slot_order"


def test_bf16_module_can_be_wrapped(monkeypatch):
    import torch

    from vllm_ascend.distributed.expert_transfer.expert_offload_utils import expert_offload_weights

    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace()
    native = torch.nn.Identity()
    config = ExpertOffloadConfig(enabled=True, num_device_experts=8, tiered=True)
    monkeypatch.setattr("vllm.compilation.backends.model_tag", "backbone")
    monkeypatch.setattr("vllm_ascend.ops.fused_moe.routed_experts.AscendUnquantizedFusedMoEMethod", torch.nn.Identity)
    monkeypatch.setattr(
        "vllm_ascend.distributed.expert_transfer.expert_offload_manager.LayerOffloadBinding",
        lambda layer, scheme, config: scheme,
    )
    with expert_offload_weights(layer, SimpleNamespace(expert_offload_config=config), "model.layers.0.mlp.experts"):
        layer.quant_method = native
    assert layer.quant_method.quant_method is native
    assert layer._expert_offload_binding is native
    assert "quant_method" not in layer._modules
