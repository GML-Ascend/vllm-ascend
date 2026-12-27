# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Normalize one Q or K view of a packed QKV projection into contiguous BSND."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

# One tile holds 64 complete head rows. FP32 reduction stays local to the tile.
_ROWS_PER_TILE = 64
_HEADS = 16
_HEAD_DIM = 128
_TOKEN_STRIDE = 3 * _HEADS * _HEAD_DIM


def is_packed_kda_view(x: torch.Tensor) -> bool:
    return (
        x.ndim == 4
        and x.shape[0] == 1
        and x.shape[2:] == (_HEADS, _HEAD_DIM)
        and x.stride()[1:] == (_TOKEN_STRIDE, _HEAD_DIM, 1)
        and x.dtype == torch.bfloat16
    )


@triton.jit(do_not_specialize=["num_rows"])
def _chunk_kda_qk_norm_kernel(
    input_ptr,
    output_ptr,
    num_rows,
    TOKEN_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROWS_PER_TILE: tl.constexpr,
):
    for tile in range(tl.program_id(0), tl.cdiv(num_rows, ROWS_PER_TILE), tl.num_programs(0)):
        rows = tile * ROWS_PER_TILE + tl.arange(0, ROWS_PER_TILE)
        cols = tl.arange(0, HEAD_DIM)
        # The view's pointer already includes the Q or K storage offset.
        src = (rows // HEADS) * TOKEN_STRIDE + (rows % HEADS) * HEAD_DIM
        mask = rows[:, None] < num_rows
        x = tl.load(input_ptr + src[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        # Match the epsilon and reduction precision of FLA Prepare.
        inv_norm = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) + 1e-6)
        tl.store(output_ptr + rows[:, None] * HEAD_DIM + cols[None, :], x * inv_norm[:, None], mask=mask)


def chunk_kda_qk_norm(x: torch.Tensor) -> torch.Tensor:
    """Return contiguous BF16 [1, S, 16, 128] without modifying the packed input."""
    if x.device.type != "npu" or not is_packed_kda_view(x):
        raise ValueError("Expected an NPU BF16 [1, S, 16, 128] view of packed QKV")
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    if x.numel():
        _chunk_kda_qk_norm_kernel[(get_vectorcore_num(),)](
            x, output, x.shape[1] * _HEADS, _TOKEN_STRIDE, _HEADS, _HEAD_DIM, _ROWS_PER_TILE
        )
    return output
