# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check that checkpoint ownership, quantization and dispatch agree on every slot."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.glm5next.ep8_layout import EXPERTS_BY_SLOT
from vllm_ascend.models.glm5next.expert_placement import ExpertPlacement, prepare_placements, resolve_weight


class _Scheme:
    pass


def _stack(rank=0):
    pc = SimpleNamespace(
        enable_expert_parallel=True,
        enable_eplb=False,
        expert_placement_strategy="linear",
        tensor_parallel_size=4,
        data_parallel_size=2,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    text = SimpleNamespace(n_routed_experts=288, num_experts_per_tok=8, mlp_layer_types=["dense"] * 3 + ["sparse"] * 42)
    config = SimpleNamespace(
        parallel_config=pc,
        model_config=SimpleNamespace(hf_text_config=text, runner_type="generate"),
        load_config=SimpleNamespace(load_format="auto"),
        lora_config=None,
    )
    ascend = SimpleNamespace(
        enable_static_expert_placement=True,
        enable_force_eplb=False,
        mix_placement=False,
        expert_offload_config=SimpleNamespace(enabled=False),
    )
    layers = torch.nn.ModuleList()
    for i in range(45):
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        if i >= 3:
            layer.mlp.experts = torch.nn.Module()
            layer.mlp.experts.routed_experts = SimpleNamespace(
                quant_method=SimpleNamespace(quant_method=_Scheme()),
                moe_config=SimpleNamespace(ep_size=8, ep_rank=rank, num_experts=288, num_local_experts=36),
                global_redundant_expert_num=0,
            )
        layers.append(layer)
    return config, ascend, layers


def test_all_slots_load_and_dispatch_to_the_same_logical_expert():
    ids = torch.arange(288, dtype=torch.int32).reshape(36, 8)
    loaded = torch.full((42, 288), -1, dtype=torch.int32)
    for rank in range(8):
        config, ascend, layers = _stack(rank)
        plans = prepare_placements(config, ascend, layers, _Scheme)
        assert set(plans) == set(range(3, 45))
        for i, plan in plans.items():
            assert plan is layers[i].mlp.experts.routed_experts.static_expert_placement
            assert len(plan.local_ids) == 36
            for expert in plan.local_ids:
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    for kind in ("weight", "weight_scale"):
                        key = f"layers.{i}.mlp.experts.{expert}.{proj}.{kind}"
                        selected, suffix, slot = resolve_weight(plans, key, expert)
                        assert selected is plan and slot // 36 == rank
                        selected.record(expert, suffix)
                        loaded[i - 3, slot] = expert
            plan.finalize(ids.device)
            assert plan.remap(ids[:0]).shape == (0, 8)
    assert torch.equal(loaded, torch.tensor(EXPERTS_BY_SLOT))
    for i, plan in plans.items():
        slots = plan.remap(ids)
        assert slots.dtype == torch.int32
        assert torch.equal(loaded[i - 3, slots.long()], ids)


@pytest.mark.parametrize(
    "reason",
    [
        "disabled",
        "eplb",
        "round_robin",
        "tp",
        "pp",
        "draft",
        "offline_quant",
        "layers",
        "mixed",
        "offload",
        "redundant",
        "different_topk",
        "existing_map",
        "sharded",
        "lora",
    ],
)
def test_unsupported_layout_never_partially_activates(reason):
    config, ascend, layers = _stack()
    pc = config.parallel_config
    last = layers[-1].mlp.experts.routed_experts
    obj, field, value = {
        "disabled": (ascend, "enable_static_expert_placement", False),
        "eplb": (pc, "enable_eplb", True),
        "round_robin": (pc, "expert_placement_strategy", "round_robin"),
        "tp": (pc, "tensor_parallel_size", 8),
        "pp": (pc, "pipeline_parallel_size", 2),
        "draft": (config.model_config, "runner_type", "draft"),
        "offline_quant": (last.quant_method, "quant_method", object()),
        "layers": (config.model_config.hf_text_config, "mlp_layer_types", ["sparse"] * 45),
        "mixed": (ascend, "mix_placement", True),
        "offload": (ascend.expert_offload_config, "enabled", True),
        "redundant": (last, "global_redundant_expert_num", 1),
        "different_topk": (config.model_config.hf_text_config, "num_experts_per_tok", 4),
        "existing_map": (last, "_static_logical_to_local_slot", {}),
        "sharded": (config.load_config, "load_format", "sharded_state"),
        "lora": (config, "lora_config", object()),
    }[reason]
    setattr(obj, field, value)
    assert prepare_placements(config, ascend, layers, _Scheme) == {}
    assert all(not hasattr(layer.mlp.experts.routed_experts, "static_expert_placement") for layer in layers[3:])


def test_missing_scale_and_malformed_checkpoint_are_rejected():
    plan = ExpertPlacement(3, 0, EXPERTS_BY_SLOT[0])
    for eid, suffix in list(plan.missing):
        if eid != EXPERTS_BY_SLOT[0][0] or suffix != "up_proj.weight_scale":
            plan.record(eid, suffix)
    with pytest.raises(RuntimeError, match="1 missing.*up_proj.weight_scale"):
        plan.finalize(torch.device("cpu"))
    with pytest.raises(RuntimeError, match="before EP8 weight validation"):
        plan.remap(torch.zeros(1, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="non-local"):
        plan.record(EXPERTS_BY_SLOT[0][36], "up_proj.weight")
    with pytest.raises(ValueError, match="Unexpected"):
        resolve_weight({3: plan}, "layers.3.mlp.experts.0.up_proj.weight", 1)
    with pytest.raises(ValueError, match="Invalid"):
        ExpertPlacement(3, 0, (0,) * 288)
