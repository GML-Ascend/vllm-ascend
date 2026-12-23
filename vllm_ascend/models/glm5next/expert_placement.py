# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep GLM-5.3-Flash checkpoint ownership and dispatch on the same layout."""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

import regex as re
import torch
from vllm.logger import logger

from .ep8_layout import EXPERTS_BY_SLOT as EP8_LAYOUT
from .ep16_layout import EXPERTS_BY_SLOT as EP16_LAYOUT

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.ascend_config import AscendConfig

_SPARSE_LAYERS = range(3, 45)
_NUM_EXPERTS = 288
_TOP_K = 8
# Key by (TP, DP). Equal EP sizes need not have the same parallel topology.
_LAYOUTS = MappingProxyType({(4, 2): EP8_LAYOUT, (4, 4): EP16_LAYOUT})
_EXPERT_KEY = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)$")
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_REQUIRED = frozenset(f"{proj}.{part}" for proj in _PROJECTIONS for part in ("weight", "weight_scale"))
_OFFSETS = frozenset(f"{proj}.weight_offset" for proj in _PROJECTIONS)


class ExpertPlacement:
    """One layer's global permutation and rank-local load accounting."""

    def __init__(self, layer: int, rank: int, experts: tuple[int, ...], *, ep_size: int) -> None:
        if not 0 <= rank < ep_size or _NUM_EXPERTS % ep_size or sorted(experts) != list(range(_NUM_EXPERTS)):
            raise ValueError(f"Invalid EP{ep_size} placement for layer {layer}, rank {rank}")
        self.layer = layer
        self.ep_size = ep_size
        self.rank = rank
        local_count = len(experts) // ep_size
        start = rank * local_count
        self.local_ids = set(experts[start : start + local_count])
        self.slots = [0] * len(experts)
        for slot, logical_id in enumerate(experts):
            self.slots[logical_id] = slot
        self.missing = {(eid, suffix) for eid in self.local_ids for suffix in _REQUIRED}
        self._has_offsets = False
        self.lookup: torch.Tensor | None = None

    def record(self, logical_id: int, suffix: str) -> None:
        if logical_id not in self.local_ids:
            raise RuntimeError(f"Loaded non-local expert {logical_id} in layer {self.layer}")
        # Symmetric checkpoints can omit offsets. Once one is loaded, require
        # a complete set for this layer and rank, regardless of shard order.
        if not self._has_offsets and suffix in _OFFSETS:
            self._has_offsets = True
            self.missing.update((eid, part) for eid in self.local_ids for part in _OFFSETS)
        self.missing.discard((logical_id, suffix))

    def finalize(self, layer: torch.nn.Module) -> None:
        # Check before the quantizer repacks or releases the checkpoint weights.
        if self.missing:
            raise RuntimeError(
                f"Incomplete EP{self.ep_size} weights in layer {self.layer}, rank {self.rank}: "
                f"{len(self.missing)} missing, e.g. {min(self.missing)}"
            )
        if not self._has_offsets:
            layer.w13_weight_offset.zero_()
            layer.w2_weight_offset.zero_()
        self.lookup = torch.tensor(self.slots, device=layer.w13_weight.device, dtype=torch.int32)

    def remap(self, ids: torch.Tensor) -> torch.Tensor:
        if self.lookup is None:
            raise RuntimeError(f"Cannot dispatch experts before EP{self.ep_size} weight validation")
        return torch.index_select(self.lookup, 0, ids.reshape(-1)).reshape_as(ids)


def resolve_weight(
    placements: dict[int, ExpertPlacement], name: str, expert_id: int
) -> tuple[ExpertPlacement, str, int]:
    """Match the original checkpoint key, before vLLM fuses gate and up."""
    match = _EXPERT_KEY.search(name)
    if (
        match is None
        or int(match[2]) != expert_id
        or int(match[1]) not in placements
        or not 0 <= expert_id < _NUM_EXPERTS
    ):
        raise ValueError(f"Unexpected checkpoint key {name} for expert {expert_id}")
    plan = placements[int(match[1])]
    return plan, match[3], plan.slots[expert_id]


def _skip(reason: str) -> dict[int, ExpertPlacement]:
    logger.info_once("GLM-5.3-Flash static expert placement skipped (%s)", reason)
    return {}


def prepare_placements(
    vllm_config: VllmConfig, ascend: AscendConfig, layers: torch.nn.ModuleList, scheme: type
) -> dict[int, ExpertPlacement]:
    """Bind all layers together or leave the original layout untouched."""
    pc = vllm_config.parallel_config
    model = vllm_config.model_config
    text = model.hf_text_config
    if not ascend.enable_static_expert_placement:
        return _skip("disabled by configuration")
    tp, dp = pc.tensor_parallel_size, pc.data_parallel_size
    layout = _LAYOUTS.get((tp, dp))
    if layout is None or pc.pipeline_parallel_size != 1 or pc.prefill_context_parallel_size != 1:
        return _skip(f"unsupported TP{tp} DP{dp} PP{pc.pipeline_parallel_size} PCP{pc.prefill_context_parallel_size}")
    ep_size = tp * dp
    if (
        not pc.enable_expert_parallel
        or pc.enable_eplb
        or pc.expert_placement_strategy != "linear"
        or ascend.mix_placement
        or ascend.enable_force_eplb
        or ascend.expert_offload_config.enabled
        or vllm_config.lora_config is not None
        or vllm_config.load_config.load_format not in ("auto", "safetensors", "pt")
        or model.runner_type == "draft"
    ):
        return _skip("incompatible expert parallelism, adapter or loader")
    if (
        text.n_routed_experts != _NUM_EXPERTS
        or text.num_experts_per_tok != _TOP_K
        or len(layers) != _SPARSE_LAYERS.stop
        or [i for i, kind in enumerate(text.mlp_layer_types) if kind == "sparse"] != list(_SPARSE_LAYERS)
    ):
        return _skip("incompatible expert count, top-k or sparse layer layout")

    routed = {}
    rank = None
    for i in _SPARSE_LAYERS:
        experts = getattr(getattr(layers[i].mlp, "experts", None), "routed_experts", None)
        if experts is None or not isinstance(getattr(experts.quant_method, "quant_method", None), scheme):
            return _skip(f"layer {i} requires dynamic W8A8 routed experts")
        moe = experts.moe_config
        if rank is None:
            rank = moe.ep_rank
        if (
            moe.ep_size != ep_size
            or moe.ep_rank != rank
            or moe.num_experts != _NUM_EXPERTS
            or moe.num_local_experts * ep_size != _NUM_EXPERTS
            or getattr(experts, "expert_placement_strategy", None) != "linear"
            or getattr(experts, "expert_substitution", None) is not None
            or experts.global_redundant_expert_num
            or getattr(experts, "_static_logical_to_local_slot", None) is not None
        ):
            return _skip(f"layer {i} has incompatible EP{ep_size} expert ownership")
        previous = getattr(experts, "static_expert_placement", None)
        if previous is not None and (previous.ep_size, previous.rank) != (ep_size, rank):
            raise RuntimeError("Cannot change an active expert layout during weight reload")
        routed[i] = experts

    # Validate every permutation before exposing any layer to the weight loader.
    plans = {
        i: ExpertPlacement(i, routed[i].moe_config.ep_rank, row, ep_size=ep_size)
        for i, row in zip(_SPARSE_LAYERS, layout, strict=True)
    }
    for i, plan in plans.items():
        routed[i].static_expert_placement = plan
    logger.info_once(
        "GLM-5.3-Flash static expert placement selected TP%d DP%d EP%d, %d layers, %d experts per rank per layer",
        tp,
        dp,
        ep_size,
        len(plans),
        _NUM_EXPERTS // ep_size,
    )
    return plans
