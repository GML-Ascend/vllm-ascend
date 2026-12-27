# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops import kda


@pytest.fixture
def ops(monkeypatch):
    monkeypatch.setattr(kda, "HAS_TRITON", True)
    monkeypatch.setattr(kda, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    config = SimpleNamespace(enable_chunk_kda_qk_norm=True)
    monkeypatch.setattr(kda, "get_ascend_config", lambda: config)
    monkeypatch.setattr(kda, "chunk_kda_qk_norm", Mock(side_effect=["normalized q", "normalized k"]))
    monkeypatch.setattr(kda, "chunk_kda_fwd", Mock(return_value=("output", "state", "aux")))
    stages = SimpleNamespace(
        chunk_kda_fwd_prepare=Mock(return_value=("gk", "aqk", None, "w", "u", None, "kg", "qg_scaled")),
        chunk_fwd_h=Mock(return_value=("h", "v_new", "state")),
        chunk_kda_fwd_finalize=Mock(return_value=("output",)),
    )
    monkeypatch.setattr(kda, "ascendc", stages)
    return stages


def _inputs(tokens):
    # Metadata-only stand-ins let the CPU tests exercise the NPU guard.
    device = SimpleNamespace(type="npu")
    shape = (1, tokens, 16, 128)
    q, k, v, gate = (Mock(shape=shape, ndim=4, device=device, dtype=torch.bfloat16) for _ in range(4))
    q.stride.return_value = k.stride.return_value = (tokens * 6144, 6144, 128, 1)
    return dict(
        q=q,
        k=k,
        v=v,
        raw_gate=gate,
        beta=Mock(shape=shape[:3], device=device, dtype=torch.float32),
        initial_state=Mock(device=device, dtype=torch.float32),
        cu_seqlens=(0, tokens),
        chunk_indices=tuple(x for i in range((tokens + 63) // 64) for x in (0, i)),
        a_log=Mock(),
        dt_bias=Mock(),
        lower_bound=-5.0,
        use_qk_l2norm_in_kernel=True,
    )


@pytest.mark.parametrize("tokens", [2176, 16320])
def test_inference_stages_keep_vk_state_and_metadata(ops, tokens):
    inputs = _inputs(tokens)
    assert kda.run_chunk_kda(**inputs) == ("output", "state")
    kda.chunk_kda_fwd.assert_not_called()
    prepare = ops.chunk_kda_fwd_prepare.call_args
    assert prepare.args[:2] == ("normalized q", "normalized k")
    assert prepare.kwargs["backward_mode"] == "none"
    assert not prepare.kwargs["use_qk_l2norm_in_kernel"]
    update = ops.chunk_fwd_h.call_args
    assert update.args == ("kg", "w", "u")
    assert update.kwargs["gk"] == "gk"
    assert update.kwargs["initial_state"] is inputs["initial_state"]
    assert update.kwargs["output_final_state"] and update.kwargs["state_v_first"]
    finalize = ops.chunk_kda_fwd_finalize.call_args
    assert finalize.args == ("qg_scaled", "aqk", "v_new", "h")
    assert finalize.kwargs["output_layout"] == "BSND" and finalize.kwargs["state_v_first"]
    for call in (prepare, update, finalize):
        for key in ("chunk_indices", "cu_seqlens"):
            assert call.kwargs[key] is inputs[key]


@pytest.mark.parametrize("tokens", [16320, 16321, 16384])
def test_full_op_normalizes_once_at_256_chunks(ops, tokens):
    inputs = _inputs(tokens)
    if tokens == 16320:
        # The same total length takes 255 chunks as one sequence but 256
        # when both sequence tails occupy their own partial chunks.
        inputs["cu_seqlens"] = (0, 8191, tokens)
        inputs["chunk_indices"] = tuple(x for i in range(2) for c in range(128) for x in (i, c))
    assert kda.run_chunk_kda(**inputs) == ("output", "state")
    ops.chunk_kda_fwd_prepare.assert_not_called()
    call = kda.chunk_kda_fwd.call_args
    assert call.args[:2] == ("normalized q", "normalized k")
    assert not call.kwargs["use_qk_l2norm_in_kernel"]
    assert call.kwargs["initial_state"] is inputs["initial_state"]
    assert call.kwargs["state_v_first"]


@pytest.mark.parametrize(
    "reason", ["opt_out", "device", "triton", "short", "long", "stride", "dtype", "gate", "abi", "meta"]
)
def test_ineligible_inputs_preserve_in_kernel_norm(ops, reason, monkeypatch):
    inputs = _inputs({"short": 2175, "long": 16385}.get(reason, 2176))
    if reason == "opt_out":
        kda.get_ascend_config().enable_chunk_kda_qk_norm = False
    elif reason == "device":
        monkeypatch.setattr(kda, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    elif reason == "triton":
        monkeypatch.setattr(kda, "HAS_TRITON", False)
    elif reason == "stride":
        inputs["k"].stride.return_value = (2176 * 2048, 2048, 128, 1)
    elif reason == "dtype":
        inputs["beta"].dtype = torch.bfloat16
    elif reason == "gate":
        inputs["lower_bound"] = None
    elif reason == "abi":
        del ops.chunk_kda_fwd_finalize
    elif reason == "meta":
        inputs["chunk_indices"] = None
    assert kda.run_chunk_kda(**inputs) == ("output", "state")
    kda.chunk_kda_qk_norm.assert_not_called()
    assert kda.chunk_kda_fwd.call_args.kwargs["use_qk_l2norm_in_kernel"]
    assert kda.chunk_kda_fwd.call_args.args[:2] == (inputs["q"].contiguous(), inputs["k"].contiguous())
