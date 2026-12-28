# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import accumulate
from pathlib import Path

import pytest
import torch
import torch_npu  # noqa: F401

import vllm_ascend
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.glm5next.omok import load_operator
from vllm_ascend.models.glm5next.ops.causal_conv1d import causal_conv1d
from vllm_ascend.models.glm5next.ops.kda import recurrent_kda
from vllm_ascend.ops.triton.kda.kda import rms_norm_gated
from vllm_ascend.ops.triton.kda.mega_recurrent_kda import mega_recurrent_kda

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.MEGA_RECURRENT_KDA),
    reason="Requires the A3 KDA verification kernel",
)


@pytest.mark.parametrize(
    "lengths,accepted",
    [
        ([4], [1]),
        ([4] * 4, [1, 2, 3, 4]),
        ([4] * 16, [4] * 16),
        ([4, 1, 4], [2, 4, 3]),
        ([4, 2, 4], [1, 4, 2]),
        ([3, 1], [4, 1]),
    ],
)
@pytest.mark.parametrize("backend", ["triton", "ascendc", "ascendc_raw"])
@torch.inference_mode()
def test_mega_recurrent_kda(lengths, accepted, backend):
    """Match full-width causal prefixes, including short rows after four accepts."""
    op = mega_recurrent_kda
    if backend.startswith("ascendc"):
        if not Path(vllm_ascend.__file__).with_name("libomok_a3.so").is_file():
            pytest.skip("Build the optional A3 OMOK extension to exercise the AscendC backend")
        op = load_operator()
    generator = torch.Generator().manual_seed(32)
    heads, dim = 16, 128
    width = heads * dim
    batch = len(lengths)
    tokens = 4 * batch

    def random_input(*size, dtype=torch.bfloat16):
        return (torch.randn(*size, dtype=dtype, generator=generator) * 0.15).to("npu")

    def ints(data):
        return torch.tensor(data, dtype=torch.int32, device="npu")

    def split(x):
        return x.split([3 * width, heads, dim, dim], dim=-1)[:2]

    packed = random_input(tokens, 3 * width + heads + 2 * dim)
    x, beta = split(packed)
    a_log = random_input(heads, dtype=torch.float32)
    bias = random_input(width, dtype=torch.float32)
    weight = random_input(4, 3 * width)
    # Zero and near-zero Q/K heads distinguish the AscendC normalization
    # rule from an additive epsilon in the denominator.
    for offset in (0, width):
        weight[:, offset : offset + dim].zero_()
        weight[:, offset + dim : offset + 2 * dim].mul_(1e-4)
    gate = random_input(1, tokens, heads, dim)
    out_gate = random_input(tokens, heads, dim)
    norm = random_input(dim) + 1
    # A gap at each page boundary exposes accidental dense cache addressing.
    conv = random_input(tokens + 1, 7, 3 * width)
    state = random_input(tokens + 1, heads + 1, dim, dim)
    # Unused convolution pages may contain arbitrary NaN payloads. Test
    # these bitwise, independently of the live history rows.
    if backend.startswith("ascendc"):
        conv[batch + 1 :].fill_(float("nan"))
    ref_conv, ref_state = conv.clone(), state.clone()
    full_starts = ints(list(range(0, tokens + 1, 4)))
    pages = [[1 + i + j * batch for j in range(4)] for i in range(batch)]
    indices = ints([row + [0] for row in pages])[:, :4]
    previous = ints(accepted)
    qkv = causal_conv1d(
        x,
        weight,
        ref_conv[:, :6],
        full_starts,
        indices[:, 0].contiguous(),
        run_mode=1,
        num_accepted_tokens=previous,
        output_buffer=torch.empty_like(x),
    )
    q, k, v = qkv.view(1, tokens, 3, heads, dim).unbind(2)
    raw = recurrent_kda(
        q, k, v, gate, beta[None], ref_state[:, :heads], full_starts, indices.contiguous(), a_log, bias, -5.0, previous
    )
    expected = rms_norm_gated(raw, out_gate, norm, None, "sigmoid", eps=1e-5).reshape_as(out_gate)
    keep = ints([4 * i + j for i, length in enumerate(lengths) for j in range(length)]).long()
    for row, length in zip(pages, lengths):
        ref_conv[row[0], 2 + length :].copy_(conv[row[0], 2 + length :])
        for page in row[length:]:
            ref_state[page].copy_(state[page])
    x, beta = split(packed.index_select(0, keep))
    actual = op(
        x,
        weight,
        conv[:, :6],
        state[:, :heads],
        gate.index_select(1, keep),
        beta[None],
        a_log,
        bias,
        out_gate.index_select(0, keep),
        norm,
        ints(list(accumulate(lengths, initial=0))),
        indices,
        previous,
        -5.0,
        1e-5,
        *([False] if backend == "ascendc_raw" else []),
    )
    if backend == "ascendc_raw":
        torch.testing.assert_close(actual.cpu(), raw.squeeze(0).index_select(0, keep).cpu(), rtol=0, atol=0)
    else:
        torch.testing.assert_close(actual.cpu(), expected.index_select(0, keep).cpu(), rtol=2**-6, atol=2**-6)
    torch.testing.assert_close(conv.cpu().view(torch.int16), ref_conv.cpu().view(torch.int16), rtol=0, atol=0)
    tolerance = 0 if backend.startswith("ascendc") else 2**-6
    torch.testing.assert_close(state.cpu(), ref_state.cpu(), rtol=tolerance, atol=tolerance)
    untouched = [0] + [page for row, length in zip(pages, lengths) for page in row[length:]]
    torch.testing.assert_close(state.cpu()[untouched], ref_state.cpu()[untouched], rtol=0, atol=0)
    torch.testing.assert_close(state[:, heads:].cpu(), ref_state[:, heads:].cpu(), rtol=0, atol=0)
    assert previous.tolist() == accepted


@pytest.mark.parametrize("batch", [32, 64])
def test_wide_kda(batch):
    test_mega_recurrent_kda([4] * batch, [1, 2, 3, 4] * (batch // 4), "ascendc_raw")


@torch.inference_mode()
def test_native_expert_plan():
    if not Path(vllm_ascend.__file__).with_name("libomok_a3.so").is_file():
        pytest.skip("Build the A3 extension first")
    load_operator()
    pages = [torch.empty(4, 512, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
    for i, chunk in enumerate(pages):
        chunk.copy_(torch.arange(4 * i, 4 * i + 4).byte()[:, None])
    dst = torch.zeros(8, 512, dtype=torch.uint8, device="npu")
    resident = torch.tensor([66, 77], dtype=torch.uint8, device="npu")[:, None].expand(2, 512).contiguous()
    plan = torch.classes._C_ascend.OmokExpertPlan([pages], [dst], [resident])
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        plan.stage([2, 3, 4, 5], [])
    plan.stage([1, 6], [1, 0])
    torch.npu.current_stream().wait_stream(stream)
    expected = torch.tensor([0, 77, 2, 3, 4, 5, 66, 0], dtype=torch.uint8)
    assert torch.equal(dst.cpu(), expected[:, None].expand_as(dst))
    for ids, slots in [([-1], []), ([8], []), ([1], [2]), ([1, 2], [0])]:
        with pytest.raises(RuntimeError):
            plan.stage(ids, slots)
