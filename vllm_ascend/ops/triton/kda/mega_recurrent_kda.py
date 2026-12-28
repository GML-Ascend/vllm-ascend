# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-launch KDA verification for the A3 vector cores."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _conv_silu(x, h0, h1, h2, w, WIDTH: tl.constexpr):
    acc = h0.to(tl.float32) * tl.load(w).to(tl.float32)
    acc += h1.to(tl.float32) * tl.load(w + WIDTH).to(tl.float32)
    acc += h2.to(tl.float32) * tl.load(w + 2 * WIDTH).to(tl.float32)
    acc += x.to(tl.float32) * tl.load(w + 3 * WIDTH).to(tl.float32)
    return (acc * tl.sigmoid(acc)).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _normalize(x):
    # Match AscendC NormalizeRows. Even a small additive epsilon changes
    # near-zero rows and can change the accepted MTP prefix.
    norm = tl.sqrt(tl.sum(x * x, 0))
    return x * (1.0 / tl.where(norm > 0.0, norm, 1.0))


@triton.jit
def _mega_recurrent_kda_kernel(
    qkv_ptr,
    weight_ptr,
    conv_ptr,
    state_ptr,
    gate_ptr,
    beta_ptr,
    log_ptr,
    bias_ptr,
    out_gate_ptr,
    norm_ptr,
    starts_ptr,
    indices_ptr,
    accepted_ptr,
    output_ptr,
    QKV_STRIDE: tl.constexpr,
    BETA_STRIDE: tl.constexpr,
    CONV_STRIDE: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    LOWER_BOUND: tl.constexpr,
    NORM_EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid // HEADS
    h = pid % HEADS
    start = tl.load(starts_ptr + i)
    end = tl.load(starts_ptr + i + 1)
    if end <= start:
        return
    slots = indices_ptr + i * INDEX_STRIDE
    page = tl.load(slots).to(tl.int64)
    if page <= 0:
        return
    prev = tl.load(accepted_ptr + i) - 1
    MTP_WIDTH: tl.constexpr = 4
    if prev < 0 or prev >= MTP_WIDTH or end - start > MTP_WIDTH:
        return
    src = tl.load(slots + prev).to(tl.int64)
    if src <= 0:
        return
    r = tl.arange(0, DIM)
    col = h * DIM + r
    # Each program owns one (sequence, head). Keep the two V halves in
    # separate tiles to avoid a transpose and a full 128x128 vector temporary.
    rv = tl.arange(0, DIM // 2)
    mat = h * DIM * DIM + rv[:, None] * DIM + r[None, :]
    HALF_STATE: tl.constexpr = DIM * DIM // 2
    s0 = tl.load(state_ptr + src * STATE_STRIDE + mat).to(tl.float32)
    s1 = tl.load(state_ptr + src * STATE_STRIDE + mat + HALF_STATE).to(tl.float32)
    PROJ: tl.constexpr = HEADS * DIM
    cache = conv_ptr + page * CONV_STRIDE + col
    # Read the accepted history before overwriting any rollback slots.
    # The previous accepted width can exceed this step's scheduled width.
    old = cache + prev * ROW_STRIDE
    q0 = tl.load(old)
    q1 = tl.load(old + ROW_STRIDE)
    q2 = tl.load(old + 2 * ROW_STRIDE)
    k0 = tl.load(old + PROJ)
    k1 = tl.load(old + PROJ + ROW_STRIDE)
    k2 = tl.load(old + PROJ + 2 * ROW_STRIDE)
    cv = conv_ptr + page * CONV_STRIDE + h * DIM + rv + 2 * PROJ
    old_v = cv + prev * ROW_STRIDE
    vl0 = tl.load(old_v)
    vh0 = tl.load(old_v + DIM // 2)
    vl1 = tl.load(old_v + ROW_STRIDE)
    vh1 = tl.load(old_v + ROW_STRIDE + DIM // 2)
    vl2 = tl.load(old_v + 2 * ROW_STRIDE)
    vh2 = tl.load(old_v + 2 * ROW_STRIDE + DIM // 2)
    tl.store(cache, q1)
    tl.store(cache + ROW_STRIDE, q2)
    tl.store(cache + PROJ, k1)
    tl.store(cache + PROJ + ROW_STRIDE, k2)
    tl.store(cv, vl1)
    tl.store(cv + DIM // 2, vh1)
    tl.store(cv + ROW_STRIDE, vl2)
    tl.store(cv + ROW_STRIDE + DIM // 2, vh2)
    norm0 = tl.load(norm_ptr + rv).to(tl.float32)
    norm1 = tl.load(norm_ptr + rv + DIM // 2).to(tl.float32)
    a = tl.exp(tl.load(log_ptr + h).to(tl.float32))
    bias = tl.load(bias_ptr + col).to(tl.float32)
    # Keep the running state in FP32 across tokens. Only the snapshots
    # exposed to the next verification step round to cache precision.
    for t in range(start, end):
        inp = qkv_ptr + t * QKV_STRIDE + col
        qx = tl.load(inp)
        kx = tl.load(inp + PROJ)
        vi = t * QKV_STRIDE + h * DIM + rv + 2 * PROJ
        vl = tl.load(qkv_ptr + vi)
        vh = tl.load(qkv_ptr + vi + DIM // 2)
        q = _conv_silu(qx, q0, q1, q2, weight_ptr + col, 3 * PROJ)
        k = _conv_silu(kx, k0, k1, k2, weight_ptr + PROJ + col, 3 * PROJ)
        vlow = _conv_silu(vl, vl0, vl1, vl2, weight_ptr + 2 * PROJ + h * DIM + rv, 3 * PROJ)
        vhigh = _conv_silu(vh, vh0, vh1, vh2, weight_ptr + 2 * PROJ + h * DIM + rv + DIM // 2, 3 * PROJ)
        q0, q1, q2 = q1, q2, qx
        k0, k1, k2 = k1, k2, kx
        vl0, vl1, vl2 = vl1, vl2, vl
        vh0, vh1, vh2 = vh1, vh2, vh
        dst = cache + (2 + t - start) * ROW_STRIDE
        tl.store(dst, qx)
        tl.store(dst + PROJ, kx)
        tl.store(cv + (2 + t - start) * ROW_STRIDE, vl)
        tl.store(cv + (2 + t - start) * ROW_STRIDE + DIM // 2, vh)
        q = _normalize(q) * (DIM**-0.5)
        k = _normalize(k)
        beta = tl.sigmoid(tl.load(beta_ptr + t * BETA_STRIDE + h).to(tl.float32))
        gate = tl.load(gate_ptr + t * PROJ + col).to(tl.float32)
        decay = tl.exp(LOWER_BOUND * tl.sigmoid(a * (gate + bias)))
        dest = tl.load(slots + t - start).to(tl.int64)

        s0 = s0 * decay[None, :]
        corr0 = (vlow - tl.sum(s0 * k[None, :], 1)) * beta
        s0 = s0 + corr0[:, None] * k[None, :]
        if dest > 0:
            tl.store(state_ptr + dest * STATE_STRIDE + mat, s0)
        u0 = tl.sum(s0 * q[None, :], 1).to(tl.bfloat16).to(tl.float32)
        s1 = s1 * decay[None, :]
        corr1 = (vhigh - tl.sum(s1 * k[None, :], 1)) * beta
        s1 = s1 + corr1[:, None] * k[None, :]
        if dest > 0:
            tl.store(state_ptr + dest * STATE_STRIDE + mat + HALF_STATE, s1)
        u1 = tl.sum(s1 * q[None, :], 1).to(tl.bfloat16).to(tl.float32)
        zi = t * PROJ + h * DIM + rv
        z0 = tl.load(out_gate_ptr + zi).to(tl.float32)
        z1 = tl.load(out_gate_ptr + zi + DIM // 2).to(tl.float32)
        inv = 1.0 / tl.sqrt((tl.sum(u0 * u0, 0) + tl.sum(u1 * u1, 0)) / DIM + NORM_EPS)
        tl.store(output_ptr + zi, u0 * inv * norm0 * tl.sigmoid(z0))
        tl.store(output_ptr + zi + DIM // 2, u1 * inv * norm1 * tl.sigmoid(z1))


def mega_recurrent_kda(
    qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    out_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    lower_bound: float,
    rms_norm_eps: float,
) -> torch.Tensor:
    """Advance SD conv and VK state in place, returning gated [tokens, heads, dim].

    The caller provides unpadded MTP3 rows, with distinct writable pages
    per sequence. QKV and beta may alias the interleaved input projection.
    """
    _, heads, dim = out_gate.shape
    output = torch.empty_like(out_gate)
    grid = ((query_start_loc.numel() - 1) * heads,)
    _mega_recurrent_kda_kernel[grid](
        qkv,
        conv_weight,
        conv_state,
        recurrent_state,
        gate,
        beta,
        a_log,
        dt_bias,
        out_gate,
        norm_weight,
        query_start_loc,
        state_indices,
        num_accepted_tokens,
        output,
        qkv.stride(0),
        beta.stride(-2),
        conv_state.stride(0),
        conv_state.stride(1),
        recurrent_state.stride(0),
        state_indices.stride(0),
        heads,
        dim,
        lower_bound,
        rms_norm_eps,
    )
    return output
