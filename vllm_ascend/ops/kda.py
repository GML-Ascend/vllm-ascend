# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared fla_npu KDA execution; callers own projections and cache updates."""

from collections.abc import Sequence

import torch

# KDA operators from the flashserve/flash-linear-attention-npu ecosystem repository.
# https://github.com/flashserve/flash-linear-attention-npu
from fla_npu.ops import ascendc
from fla_npu.ops.ascendc import chunk_kda_fwd, recurrent_kda
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.kda.qk_norm import chunk_kda_qk_norm, is_packed_kda_view

KDA_CHUNK_SIZE = 64
# The extra launches are not amortized on short prefills. Keep the tested range.
_MIN_NORM_TOKENS = 2176
_MAX_NORM_TOKENS = 16384
# With in-kernel L2 disabled, FLA can switch to the legacy algorithm below
# this workload. Call the three stages explicitly to preserve numerical parity.
_FULL_OP_CHUNK_HEADS = 4096
_SPLIT_OPS = ("chunk_kda_fwd_prepare", "chunk_fwd_h", "chunk_kda_fwd_finalize")


def run_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    lower_bound: float | None,
    beta_is_preprocessed: bool = True,
    num_accepted_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    # Recurrent KDA consumes independent Q/K/V token/head strides directly.
    output, _ = recurrent_kda(
        q,
        k,
        v,
        raw_gate.contiguous(),
        beta.contiguous(),
        state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=state_indices,
        A_log=a_log.reshape(-1).contiguous(),
        dt_bias=dt_bias.contiguous(),
        num_accepted_tokens=num_accepted_tokens,
        layout="BSND",
        scale=q.shape[-1] ** -0.5,
        output_final_state=False,
        inplace_final_state=True,
        state_v_first=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=not beta_is_preprocessed,
        allow_neg_eigval=False,
        safe_gate=lower_bound is not None,
        lower_bound=lower_bound if lower_bound is not None else -5.0,
    )
    return output


def _can_normalize_packed_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: Sequence[int],
    chunk_indices: Sequence[int],
    lower_bound: float | None,
) -> bool:
    return (
        HAS_TRITON
        and q.device.type == "npu"
        and get_current_hardware_profile().supports(HardwareCapability.KDA_CHUNK_QK_NORM)
        and lower_bound == -5.0
        and is_packed_kda_view(q)
        and _MIN_NORM_TOKENS <= q.shape[1] <= _MAX_NORM_TOKENS
        and is_packed_kda_view(k)
        and q.shape == k.shape == v.shape == raw_gate.shape
        and q.device == k.device == v.device == raw_gate.device == beta.device == initial_state.device
        and v.dtype == raw_gate.dtype == torch.bfloat16
        and beta.dtype == initial_state.dtype == torch.float32
        and beta.shape == q.shape[:3]
        and cu_seqlens is not None
        and len(cu_seqlens) > 1
        and chunk_indices is not None
        and len(chunk_indices) > 0
        and len(chunk_indices) % 2 == 0
        and get_ascend_config().enable_chunk_kda_qk_norm
    )


def run_chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: Sequence[int],
    chunk_indices: Sequence[int],
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    lower_bound: float | None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Consume preprocessed beta and return output plus the final VK state."""
    scale = q.shape[-1] ** -0.5
    split_stages = False
    if use_qk_l2norm_in_kernel:
        # Only the bounded-gate GLM prefill caller requests in-kernel Q/K norm.
        if _can_normalize_packed_qk(q, k, v, raw_gate, beta, initial_state, cu_seqlens, chunk_indices, lower_bound):
            # Host metadata is a flat sequence of (sequence, local chunk) pairs.
            small = len(chunk_indices) // 2 * q.shape[2] < _FULL_OP_CHUNK_HEADS
            if not small or all(callable(getattr(ascendc, op, None)) for op in _SPLIT_OPS):
                q = chunk_kda_qk_norm(q)
                k = chunk_kda_qk_norm(k)
                use_qk_l2norm_in_kernel = False
                split_stages = small
        if use_qk_l2norm_in_kernel:
            q = q.contiguous()
            k = k.contiguous()
    else:
        # FLA capability queries must wait until the worker selects its device.
        from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

        q = l2norm_fwd(q.contiguous())
        k = l2norm_fwd(k.contiguous())

    inputs = (q, k, v.contiguous(), raw_gate.contiguous(), beta.contiguous(), scale, KDA_CHUNK_SIZE)
    metadata = dict(cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    options = dict(
        layout="BSND",
        safe_gate=lower_bound is not None,
        lower_bound=lower_bound if lower_bound is not None else -5.0,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=True,
        A_log=a_log.reshape(-1).contiguous(),
        dt_bias=dt_bias.contiguous(),
        **metadata,
    )
    if split_stages:
        gk, aqk, _, w, u, _, kg, qg_scaled, *_ = ascendc.chunk_kda_fwd_prepare(*inputs, backward_mode="none", **options)
        h, v_new, final_state = ascendc.chunk_fwd_h(
            kg,
            w,
            u,
            gk=gk,
            initial_state=initial_state,
            output_final_state=True,
            chunk_size=KDA_CHUNK_SIZE,
            save_new_value=True,
            use_exp2=True,
            state_v_first=True,
            **metadata,
        )
        output = ascendc.chunk_kda_fwd_finalize(
            qg_scaled, aqk, v_new, h, output_layout="BSND", state_v_first=True, **metadata
        )
        if isinstance(output, (tuple, list)):
            output = output[0]
    else:
        output, final_state, *_ = chunk_kda_fwd(
            *inputs,
            initial_state=initial_state,
            output_final_state=True,
            disable_recompute=False,
            return_intermediate_states=False,
            state_v_first=True,
            **options,
        )
    return output, final_state
