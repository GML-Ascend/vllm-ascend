# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops import kda
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

pytestmark = pytest.mark.skipif(
    not HAS_TRITON or not get_current_hardware_profile().supports(HardwareCapability.KDA_CHUNK_QK_NORM),
    reason="Requires packed chunk KDA normalization support and Triton",
)


@torch.inference_mode()
def test_packed_qk_norm_preserves_projection_and_masks_tail():
    init_device_properties_triton()
    torch.manual_seed(73)
    # A nonzero token offset emulates mixed decode and prefill. The last
    # partial tile must not read into the next projection or overwrite V.
    packed = torch.randn(1, 2180, 3, 16, 128, device="npu", dtype=torch.bfloat16)
    packed[:, 3, :, 0] = 0
    packed[:, 4, :, 1] *= 1e-5
    saved = packed.clone()
    for view in packed[:, 3:].unbind(2)[:2]:
        result = kda.chunk_kda_qk_norm(view)
        assert result.is_contiguous()
        x = view.float()
        expected = (x / torch.sqrt(x.square().sum(-1, keepdim=True) + 1e-6)).bfloat16()
        torch.testing.assert_close(result, expected, rtol=2**-6, atol=2**-6)
    torch.testing.assert_close(packed, saved, rtol=0, atol=0)


@pytest.mark.parametrize("lengths", [(1024, 1152), (8192, 8192)])
@torch.inference_mode()
def test_prefill_matches_in_kernel_norm_and_final_state(monkeypatch, lengths):
    init_device_properties_triton()
    torch.manual_seed(113)
    tokens, heads, dim = sum(lengths), 16, 128
    packed = torch.randn(1, tokens, 3, heads, dim, device="npu", dtype=torch.bfloat16)
    q, k, v = packed.unbind(2)
    gate = torch.randn_like(q.contiguous())
    beta = torch.randn(1, tokens, heads, device="npu").sigmoid()
    initial = torch.randn(len(lengths), heads, dim, dim, device="npu") * 0.025
    a_log = torch.randn(heads, device="npu") * 0.25
    bias = torch.randn(heads * dim, device="npu") * 0.5 - 1.8
    starts = tuple(accumulate(lengths, initial=0))
    chunks = tuple(j for i, n in enumerate(lengths) for c in range((n + 63) // 64) for j in (i, c))
    if len(chunks) // 2 * heads < 4096 and not all(callable(getattr(kda.ascendc, op, None)) for op in kda._SPLIT_OPS):
        pytest.skip("FLA package does not expose the individual stages")

    config = SimpleNamespace(enable_chunk_kda_qk_norm=False)
    monkeypatch.setattr(kda, "get_ascend_config", lambda: config)
    normalize = Mock(wraps=kda.chunk_kda_qk_norm)
    monkeypatch.setattr(kda, "chunk_kda_qk_norm", normalize)

    def prefill():
        return kda.run_chunk_kda(
            q,
            k,
            v,
            gate,
            beta,
            initial.clone(),
            starts,
            chunks,
            a_log,
            bias,
            lower_bound=-5.0,
            use_qk_l2norm_in_kernel=True,
        )

    expected = tuple(x.clone() for x in prefill())
    normalize.assert_not_called()
    config.enable_chunk_kda_qk_norm = True
    actual = prefill()
    assert normalize.call_count == 2
    for output, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
