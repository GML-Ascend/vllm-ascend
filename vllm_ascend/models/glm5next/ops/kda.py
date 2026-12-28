# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM bounded-gate contracts for the AscendC KDA operators."""

import torch

from vllm_ascend.models.glm5next.ops.state_ops import gather_initial_states, scatter_states
from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda
from vllm_ascend.ops.triton.kda.output_writeback import write_recurrent_output

KDA_MAX_RECURRENT_TOKENS = 8


def _rebase_short_queries(
    state: torch.Tensor, slots: torch.Tensor, accepted: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """Start shortened verification from the previous step's accepted state.

    AscendC checks the rollback offset against the *current* query length.
    Move the actual prior state to the first output slot, which the recurrence
    overwrites on its first real token. Keep the original offsets for conv1d
    and the other layers. Resolve slots here because each cache group owns
    a different block table.
    """
    selected = slots.index_select(0, rows)
    previous = accepted.index_select(0, rows).long() - 1
    source = selected.gather(1, previous[:, None]).squeeze(1)
    initial = gather_initial_states(state, source, torch.ones_like(source, dtype=torch.bool))
    scatter_states(state, initial, selected[:, 0].contiguous())
    return accepted.index_fill(0, rows, 1)


def recurrent_kda(
    q,
    k,
    v,
    raw_gate,
    raw_beta,
    state,
    cu_seqlens,
    state_indices,
    a_log,
    dt_bias,
    lower_bound,
    num_accepted_tokens=None,
    output_buffer=None,
    *,
    short_rows: torch.Tensor | None = None,
):
    """Update the selected VK state slots, including MTP rejection rollback."""
    num_seqs = cu_seqlens.numel() - 1
    state_indices = state_indices[:num_seqs]
    if num_accepted_tokens is not None:
        num_accepted_tokens = num_accepted_tokens[:num_seqs]
        if short_rows is not None:
            num_accepted_tokens = _rebase_short_queries(state, state_indices, num_accepted_tokens, short_rows)
    output = run_recurrent_kda(
        q,
        k,
        v,
        raw_gate,
        raw_beta,
        state,
        cu_seqlens,
        state_indices,
        a_log,
        dt_bias,
        lower_bound=lower_bound,
        beta_is_preprocessed=False,
        num_accepted_tokens=num_accepted_tokens,
    )
    if output_buffer is not None:
        write_recurrent_output(output, output_buffer, cu_seqlens)
        return output_buffer
    return output


def chunk_kda(
    q,
    k,
    v,
    raw_gate,
    raw_beta,
    state,
    state_indices,
    has_initial_state,
    metadata,
    a_log,
    dt_bias,
    lower_bound,
):
    """Run prefill with CPU chunk descriptors prepared by the GDN builder."""
    if metadata.keep_meta is not None:
        state_indices = state_indices[metadata.keep_meta]
        has_initial_state = has_initial_state[metadata.keep_meta]
    initial_state = gather_initial_states(state, state_indices, has_initial_state).float().contiguous()
    cu_seqlens = metadata.cu_seqlens_host if metadata.cu_seqlens_kern is None else metadata.cu_seqlens_kern
    output, final_state = run_chunk_kda(
        q,
        k,
        v,
        raw_gate,
        raw_beta.float().sigmoid(),
        initial_state,
        cu_seqlens,
        metadata.chunk_indices_chunk64_host,
        a_log,
        dt_bias,
        lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=True,
    )
    scatter_states(state, final_state.to(state.dtype), state_indices)
    return output
