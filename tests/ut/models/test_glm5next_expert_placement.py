# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check that checkpoint ownership, quantization and dispatch agree on every slot."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.model_loader import ep_weight_filter

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.glm5next import model as glm_model
from vllm_ascend.models.glm5next.ep8_layout import EXPERTS_BY_SLOT as EP8_LAYOUT
from vllm_ascend.models.glm5next.ep16_layout import EXPERTS_BY_SLOT as EP16_LAYOUT
from vllm_ascend.models.glm5next.expert_placement import ExpertPlacement, prepare_placements, resolve_weight
from vllm_ascend.quantization.methods.w8a8 import w8a8_dynamic

_PRESETS = [(8, EP8_LAYOUT), (16, EP16_LAYOUT)]


class _Scheme:
    pass


def _stack(rank=0, ep_size=8):
    pc = SimpleNamespace(
        enable_expert_parallel=True,
        enable_eplb=False,
        expert_placement_strategy="linear",
        tensor_parallel_size=4,
        data_parallel_size=ep_size // 4,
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
                moe_config=SimpleNamespace(
                    ep_size=ep_size, ep_rank=rank, num_experts=288, num_local_experts=288 // ep_size
                ),
                expert_placement_strategy="linear",
                global_redundant_expert_num=0,
            )
        layers.append(layer)
    return config, ascend, layers


@pytest.mark.parametrize(("ep_size", "layout"), _PRESETS)
def test_all_slots_load_and_dispatch_to_the_same_logical_expert(ep_size, layout):
    ids = torch.arange(288, dtype=torch.int32).reshape(36, 8)
    loaded = torch.full((42, 288), -1, dtype=torch.int32)
    local_count = 288 // ep_size
    expected = torch.tensor(layout)
    for rank in range(ep_size):
        config, ascend, layers = _stack(rank, ep_size)
        plans = prepare_placements(config, ascend, layers, _Scheme)
        assert set(plans) == set(range(3, 45))
        for i, plan in plans.items():
            assert plan is layers[i].mlp.experts.routed_experts.static_expert_placement
            start = rank * local_count
            assert plan.local_ids == set(layout[i - 3][start : start + local_count])
            for expert in plan.local_ids:
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    for kind in ("weight", "weight_scale", "weight_offset"):
                        key = f"layers.{i}.mlp.experts.{expert}.{proj}.{kind}"
                        selected, suffix, slot = resolve_weight(plans, key, expert)
                        assert selected is plan and slot // local_count == rank
                        selected.record(expert, suffix)
                        loaded[i - 3, slot] = expert
            plan.finalize(SimpleNamespace(w13_weight=ids))
            assert plan.remap(ids[:0]).shape == (0, 8)
            slots = plan.remap(ids)
            assert slots.dtype == torch.int32
            assert torch.equal(expected[i - 3, slots.long()], ids)
    assert torch.equal(loaded, expected)


@pytest.mark.parametrize("ep_size", [8, 16])
@pytest.mark.parametrize(
    "reason",
    [
        "disabled",
        "eplb",
        "round_robin",
        "tp",
        "pp",
        "pcp",
        "ep_size",
        "rank",
        "local_count",
        "backend_strategy",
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
def test_unsupported_layout_never_partially_activates(reason, ep_size):
    config, ascend, layers = _stack(ep_size=ep_size)
    pc = config.parallel_config
    last = layers[-1].mlp.experts.routed_experts
    obj, field, value = {
        "disabled": (ascend, "enable_static_expert_placement", False),
        "eplb": (pc, "enable_eplb", True),
        "round_robin": (pc, "expert_placement_strategy", "round_robin"),
        "tp": (pc, "tensor_parallel_size", 8),
        "pp": (pc, "pipeline_parallel_size", 2),
        "pcp": (pc, "prefill_context_parallel_size", 2),
        "ep_size": (last.moe_config, "ep_size", 16 if ep_size == 8 else 8),
        "rank": (last.moe_config, "ep_rank", 1),
        "local_count": (last.moe_config, "num_local_experts", 288 // ep_size - 1),
        "backend_strategy": (last, "expert_placement_strategy", "round_robin"),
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


@pytest.mark.parametrize(("ep_size", "layout"), _PRESETS)
@pytest.mark.parametrize("offsets", ["omitted", "complete", "partial"])
def test_local_offsets_before_repacking(ep_size, layout, offsets):
    plan = ExpertPlacement(3, 0, layout[0], ep_size=ep_size)
    layer = torch.nn.Module()
    layer.w13_weight = torch.empty(1)
    layer.w13_weight_offset = torch.full((288 // ep_size, 2, 1), 7.0)
    layer.w2_weight_offset = torch.full((288 // ep_size, 1, 1), 7.0)
    for eid in plan.local_ids:
        for proj in ("gate_proj", "up_proj", "down_proj"):
            plan.record(eid, f"{proj}.weight")
            plan.record(eid, f"{proj}.weight_scale")
            if offsets != "omitted" and not (offsets == "partial" and eid == layout[0][0] and proj == "up_proj"):
                plan.record(eid, f"{proj}.weight_offset")

    if offsets == "partial":
        with pytest.raises(RuntimeError, match="1 missing.*up_proj.weight_offset"):
            plan.finalize(layer)
        assert plan.lookup is None
        return
    plan.finalize(layer)
    expected = 0.0 if offsets == "omitted" else 7.0
    assert torch.all(layer.w13_weight_offset == expected)
    assert torch.all(layer.w2_weight_offset == expected)


@pytest.mark.parametrize(("ep_size", "layout"), _PRESETS)
def test_missing_scale_and_malformed_checkpoint_are_rejected(ep_size, layout):
    plan = ExpertPlacement(3, 0, layout[0], ep_size=ep_size)
    for eid, suffix in list(plan.missing):
        if eid != layout[0][0] or suffix != "up_proj.weight_scale":
            plan.record(eid, suffix)
    with pytest.raises(RuntimeError, match="1 missing.*up_proj.weight_scale"):
        plan.finalize(torch.nn.Module())
    with pytest.raises(RuntimeError, match=f"before EP{ep_size} weight validation"):
        plan.remap(torch.zeros(1, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="non-local"):
        plan.record(layout[0][288 // ep_size], "up_proj.weight")
    with pytest.raises(ValueError, match="Unexpected"):
        resolve_weight({3: plan}, "layers.3.mlp.experts.0.up_proj.weight", 1)
    with pytest.raises(ValueError, match="Invalid"):
        ExpertPlacement(3, 0, (0,) * 288, ep_size=ep_size)
    with pytest.raises(ValueError, match="Invalid"):
        ExpertPlacement(3, ep_size, layout[0], ep_size=ep_size)


@pytest.mark.parametrize("ep_size", [8, 16])
def test_same_ep_size_with_different_parallelism_does_not_select_a_preset(ep_size):
    config, ascend, layers = _stack(ep_size=ep_size)
    config.parallel_config.tensor_parallel_size = 8
    config.parallel_config.data_parallel_size = ep_size // 8
    assert prepare_placements(config, ascend, layers, _Scheme) == {}


def test_reload_cannot_switch_from_ep8_to_ep16():
    config, ascend, layers = _stack()
    original = prepare_placements(config, ascend, layers, _Scheme)
    config.parallel_config.data_parallel_size = 4
    for layer in layers[3:]:
        moe = layer.mlp.experts.routed_experts.moe_config
        moe.ep_size = 16
        moe.num_local_experts = 18
    with pytest.raises(RuntimeError, match="active expert layout"):
        prepare_placements(config, ascend, layers, _Scheme)
    for i, plan in original.items():
        assert layers[i].mlp.experts.routed_experts.static_expert_placement is plan


@pytest.mark.skipif(not hasattr(ep_weight_filter, "get_layer_expert_ids"), reason="requires the GML layer-aware loader")
@pytest.mark.parametrize(("ep_size", "layout"), _PRESETS)
def test_loader_uses_the_same_local_experts_as_dispatch(monkeypatch, ep_size, layout):
    # Exercise both model wrappers on the last rank so a hardcoded EP8 slice cannot pass for EP16.
    cfg, ascend, layers = _stack(rank=ep_size - 1, ep_size=ep_size)
    monkeypatch.setattr(glm_model, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    monkeypatch.setattr(glm_model, "get_ascend_config", lambda: ascend)
    monkeypatch.setattr(w8a8_dynamic, "AscendW8A8DynamicFusedMoEMethod", _Scheme)
    text = glm_model.Glm5NextForCausalLM.__new__(glm_model.Glm5NextForCausalLM)
    torch.nn.Module.__init__(text)
    text.vllm_config = cfg
    text.model = SimpleNamespace(layers=layers, _expert_placements={})
    model = glm_model.Glm5NextForConditionalGeneration.__new__(glm_model.Glm5NextForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.language_model = text

    ownership = ep_weight_filter.get_layer_expert_ids(model, 288)
    assert ownership is not None
    for i, row in enumerate(layout, 3):
        plan = layers[i].mlp.experts.routed_experts.static_expert_placement
        assert ownership[i] == plan.local_ids == set(row[-(288 // ep_size) :])
        for logical in (row[0], row[-1]):
            prefix = f"model.language_model.layers.{i}.mlp.experts.{logical}.gate_proj"
            assert ep_weight_filter.should_skip_weight(prefix + ".weight", ownership) == (logical == row[0])
            assert not ep_weight_filter.should_skip_weight(prefix + ".weight_scale", ownership)
    ascend.enable_static_expert_placement = False
    with pytest.raises(RuntimeError, match="active expert layout"):
        ep_weight_filter.get_layer_expert_ids(model, 288)
