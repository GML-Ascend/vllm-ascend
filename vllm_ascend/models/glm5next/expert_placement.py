# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep GLM-5.3-Flash checkpoint ownership and dispatch on one EP8 layout."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch

from .ep8_layout import EXPERTS_BY_SLOT

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.ascend_config import AscendConfig

_SPARSE_LAYERS = range(3, 45)
_EXPERT_KEY = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)$")
_REQUIRED = frozenset(
    f"{proj}.{part}" for proj in ("gate_proj", "up_proj", "down_proj") for part in ("weight", "weight_scale")
)


class ExpertPlacement:
    """One layer's global permutation and rank-local load accounting."""

    def __init__(self, layer: int, rank: int, experts: tuple[int, ...]) -> None:
        if sorted(experts) != list(range(288)) or not 0 <= rank < 8:
            raise ValueError(f"Invalid EP8 placement for layer {layer}, rank {rank}")
        self.layer = layer
        self.local_ids = set(experts[rank * 36 : (rank + 1) * 36])
        self.slots = [0] * len(experts)
        for slot, logical_id in enumerate(experts):
            self.slots[logical_id] = slot
        self.missing = {(eid, suffix) for eid in self.local_ids for suffix in _REQUIRED}
        self.lookup: torch.Tensor | None = None

    def record(self, logical_id: int, suffix: str) -> None:
        if logical_id not in self.local_ids:
            raise RuntimeError(f"Loaded non-local expert {logical_id} in layer {self.layer}")
        self.missing.discard((logical_id, suffix))

    def finalize(self, device: torch.device) -> None:
        # Check before the quantizer repacks or releases the checkpoint weights.
        if self.missing:
            raise RuntimeError(
                f"Incomplete EP8 weights in layer {self.layer}: {len(self.missing)} missing, e.g. {min(self.missing)}"
            )
        self.lookup = torch.tensor(self.slots, device=device, dtype=torch.int32)

    def remap(self, ids: torch.Tensor) -> torch.Tensor:
        if self.lookup is None:
            raise RuntimeError("Cannot dispatch experts before EP8 weight validation")
        return torch.index_select(self.lookup, 0, ids.reshape(-1)).reshape_as(ids)


def resolve_weight(
    placements: dict[int, ExpertPlacement], name: str, expert_id: int
) -> tuple[ExpertPlacement, str, int]:
    """Match the original checkpoint key, before vLLM fuses gate and up."""
    match = _EXPERT_KEY.search(name)
    if match is None or int(match[2]) != expert_id or int(match[1]) not in placements:
        raise ValueError(f"Unexpected EP8 checkpoint key {name} for expert {expert_id}")
    plan = placements[int(match[1])]
    return plan, match[3], plan.slots[expert_id]


def prepare_placements(
    vllm_config: VllmConfig, ascend: AscendConfig, layers: torch.nn.ModuleList, scheme: type
) -> dict[int, ExpertPlacement]:
    """Bind all layers together or leave the original layout untouched."""
    pc = vllm_config.parallel_config
    model = vllm_config.model_config
    text = model.hf_text_config
    if (
        not ascend.enable_static_expert_placement
        or not pc.enable_expert_parallel
        or pc.enable_eplb
        or pc.expert_placement_strategy != "linear"
        or (pc.tensor_parallel_size, pc.data_parallel_size, pc.pipeline_parallel_size) != (4, 2, 1)
        or pc.prefill_context_parallel_size != 1
        or ascend.mix_placement
        or ascend.enable_force_eplb
        or ascend.expert_offload_config.enabled
        or vllm_config.lora_config is not None
        or vllm_config.load_config.load_format not in ("auto", "safetensors", "pt")
        or model.runner_type == "draft"
        or text.n_routed_experts != 288
        or text.num_experts_per_tok != 8
        or len(layers) != _SPARSE_LAYERS.stop
        or [i for i, kind in enumerate(text.mlp_layer_types) if kind == "sparse"] != list(_SPARSE_LAYERS)
    ):
        return {}

    routed = {}
    for i in _SPARSE_LAYERS:
        experts = getattr(getattr(layers[i].mlp, "experts", None), "routed_experts", None)
        if experts is None or not isinstance(getattr(experts.quant_method, "quant_method", None), scheme):
            return {}
        moe = experts.moe_config
        if (
            moe.ep_size != 8
            or moe.num_experts != 288
            or moe.num_local_experts != 36
            or getattr(experts, "expert_substitution", None) is not None
            or experts.global_redundant_expert_num
            or getattr(experts, "_static_logical_to_local_slot", None) is not None
        ):
            return {}
        routed[i] = experts

    plans = {
        i: ExpertPlacement(i, routed[i].moe_config.ep_rank, row)
        for i, row in zip(_SPARSE_LAYERS, EXPERTS_BY_SLOT, strict=True)
    }
    for i, plan in plans.items():
        routed[i].static_expert_placement = plan
    return plans
