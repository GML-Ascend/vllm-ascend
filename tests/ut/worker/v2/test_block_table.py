# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import ModuleType

import torch

from vllm_ascend.patch.worker import patch_uva
from vllm_ascend.worker.v2.block_table import AscendBlockTables


def test_encoder_only_zero_cache_groups_initialize_and_compute(monkeypatch) -> None:
    """Exercise the real block-table construction used by an encoder producer."""
    original_zeros = torch.zeros

    def zeros_without_pinning(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return original_zeros(*args, **kwargs)

    # CPU CI cannot allocate Ascend pinned memory. Only substitute that device
    # facility; the production AscendBlockTables constructor remains real.
    monkeypatch.setattr(torch, "zeros", zeros_without_pinning)
    monkeypatch.setattr(patch_uva, "is_uva_available", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.vllm_ascend_C",
        ModuleType("vllm_ascend.vllm_ascend_C"),
    )
    monkeypatch.setattr(
        torch.ops._C_ascend,
        "get_npu_view_from_cpu_tensor",
        lambda tensor: tensor,
        raising=False,
    )

    block_tables = AscendBlockTables(
        block_sizes=[],
        max_num_reqs=2,
        max_num_batched_tokens=8,
        max_num_blocks_per_group=[],
        device=torch.device("cpu"),
    )

    slot_mappings = block_tables.compute_slot_mappings(
        idx_mapping=torch.tensor([0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        positions=torch.tensor([0], dtype=torch.int64),
        num_tokens_padded=1,
    )

    assert block_tables.num_kv_cache_groups == 0
    assert block_tables._block_table_window_size == 1
    assert slot_mappings.shape == (0, 1)


def test_legacy_sliding_window_mask_preserves_kpool_ring() -> None:
    """A fixed ring must keep column zero even at position 32256."""
    from vllm.v1.kv_cache_interface import SlidingWindowSpec

    from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec
    from vllm_ascend.patch.worker.patch_model_runner import _legacy_sliding_window_reach

    layout = dict(block_size=4, sliding_window=4, num_kv_heads=1, head_size=128, dtype=torch.float32)
    tail = AscendIndexerKPoolTailSpec(**layout, ring_capacity=7, compress_ratio=4)
    assert _legacy_sliding_window_reach(tail) == 0
    window = SlidingWindowSpec(**layout, extra_retained_tokens=3)
    assert _legacy_sliding_window_reach(window) == window.num_retained_tokens == 6
    assert _legacy_sliding_window_reach(object()) == 0
