# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm_ascend.envs as envs
from vllm_ascend.models.glm5next import kda_w8a8


def test_new_kda_env_defaults(monkeypatch):
    for name in (
        "VLLM_ASCEND_KDA_LINEAR_W8A8_MODE",
        "VLLM_ASCEND_FORCE_BF16_NZ",
        "VLLM_ASCEND_RECOVERSSM_A3_OPT",
        "VLLM_ASCEND_KPOOL_DYNAMIC_SHARD",
        "VLLM_ASCEND_KPOOL_SHARD_MIN_ROWS_PER_RANK",
        "VLLM_ASCEND_KPOOL_SHARD_MIN_WORK",
        "VLLM_ASCEND_KDA_ZERO_COPY_OUT",
        "VLLM_ASCEND_DRAFT_LMHEAD_INT8",
    ):
        monkeypatch.delenv(name, raising=False)

    assert envs.VLLM_ASCEND_KDA_LINEAR_W8A8_MODE == ""
    assert envs.VLLM_ASCEND_FORCE_BF16_NZ is False
    assert envs.VLLM_ASCEND_RECOVERSSM_A3_OPT is False
    assert envs.VLLM_ASCEND_KPOOL_DYNAMIC_SHARD is False
    assert envs.VLLM_ASCEND_KPOOL_SHARD_MIN_ROWS_PER_RANK == 16
    assert envs.VLLM_ASCEND_KPOOL_SHARD_MIN_WORK == 64 * 1024 * 1024
    assert envs.VLLM_ASCEND_KDA_ZERO_COPY_OUT is False
    assert envs.VLLM_ASCEND_DRAFT_LMHEAD_INT8 is False


def test_new_kda_env_overrides(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_KDA_LINEAR_W8A8_MODE", "w8a8_nz")
    monkeypatch.setenv("VLLM_ASCEND_FORCE_BF16_NZ", "1")
    monkeypatch.setenv("VLLM_ASCEND_RECOVERSSM_A3_OPT", "1")
    monkeypatch.setenv("VLLM_ASCEND_KPOOL_DYNAMIC_SHARD", "1")
    monkeypatch.setenv("VLLM_ASCEND_KPOOL_SHARD_MIN_ROWS_PER_RANK", "8")
    monkeypatch.setenv("VLLM_ASCEND_KPOOL_SHARD_MIN_WORK", "1024")
    monkeypatch.setenv("VLLM_ASCEND_KDA_ZERO_COPY_OUT", "1")
    monkeypatch.setenv("VLLM_ASCEND_DRAFT_LMHEAD_INT8", "1")

    assert envs.VLLM_ASCEND_KDA_LINEAR_W8A8_MODE == "w8a8_nz"
    assert envs.VLLM_ASCEND_FORCE_BF16_NZ is True
    assert envs.VLLM_ASCEND_RECOVERSSM_A3_OPT is True
    assert envs.VLLM_ASCEND_KPOOL_DYNAMIC_SHARD is True
    assert envs.VLLM_ASCEND_KPOOL_SHARD_MIN_ROWS_PER_RANK == 8
    assert envs.VLLM_ASCEND_KPOOL_SHARD_MIN_WORK == 1024
    assert envs.VLLM_ASCEND_KDA_ZERO_COPY_OUT is True
    assert envs.VLLM_ASCEND_DRAFT_LMHEAD_INT8 is True


class _DummyLinear(torch.nn.Module):
    def __init__(self, out_features: int, in_features: int):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(out_features, in_features, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.quant_method = MagicMock()


class _DummyKdaBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj_qkvbfg_a = _DummyLinear(32, 16)
        self.o_proj = _DummyLinear(16, 16)
        self.o_norm = torch.nn.Identity()


def _make_fake_torch_npu():
    fake = MagicMock()
    fake.npu.config.allow_internal_format = False
    fmt_by_ptr: dict[int, int] = {}

    def fake_format_cast(tensor: torch.Tensor, fmt: int) -> torch.Tensor:
        out = tensor.clone()
        fmt_by_ptr[out.data_ptr()] = fmt
        return out

    def fake_get_npu_format(tensor: torch.Tensor) -> int:
        return fmt_by_ptr.get(tensor.data_ptr(), kda_w8a8.ACL_FORMAT_FRACTAL_ND)

    fake.npu_format_cast.side_effect = fake_format_cast
    fake.get_npu_format.side_effect = fake_get_npu_format
    fake.npu_dynamic_quant.side_effect = lambda x: (
        torch.zeros(x.shape, dtype=torch.int8),
        torch.ones((x.shape[0],), dtype=torch.float32),
    )
    fake.npu_quant_matmul.side_effect = lambda xq, w_nz, w_scale, pertoken_scale, output_dtype: torch.ones(
        (xq.shape[0], w_scale.shape[0]), dtype=output_dtype
    )
    return fake


def test_convert_kda_linears_and_quant_apply(monkeypatch):
    block = _DummyKdaBlock()
    # Simulate NPU device property on CPU tensors via device.type mock.
    fake_device = SimpleNamespace(type="npu")
    orig_empty = torch.empty

    def safe_empty(*args, **kwargs):
        if kwargs.get("device") is fake_device:
            kwargs["device"] = "cpu"
        return orig_empty(*args, **kwargs)

    fake_npu = _make_fake_torch_npu()
    monkeypatch.setattr(kda_w8a8, "torch_npu", fake_npu)
    monkeypatch.setattr(torch, "empty", safe_empty)
    with patch.object(torch.Tensor, "device", property(lambda self: fake_device)):
        converted = kda_w8a8.convert_kda_linears([block], mode="w8a8_nz")

    assert converted == 2
    assert isinstance(block.in_proj_qkvbfg_a.quant_method, kda_w8a8._KdaW8A8QuantMethod)
    assert isinstance(block.o_proj.quant_method, kda_w8a8._KdaW8A8QuantMethod)
    assert block.in_proj_qkvbfg_a.weight.numel() == 0
    assert block.o_proj.weight.numel() == 0

    x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    out = block.o_proj.quant_method.apply(block.o_proj, x)
    assert out.shape == (2, 4, 16)
    assert out.dtype == torch.bfloat16


def test_convert_kda_linears_skips_unaligned_and_empty(monkeypatch):
    block = _DummyKdaBlock()
    block.o_proj = _DummyLinear(18, 16)
    block.in_proj_qkvbfg_a.weight = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False)

    fake_device = SimpleNamespace(type="npu")
    with patch.object(torch.Tensor, "device", property(lambda self: fake_device)):
        fake_npu = _make_fake_torch_npu()
        monkeypatch.setattr(kda_w8a8, "torch_npu", fake_npu)
        converted = kda_w8a8.convert_kda_linears([block], mode="w8a8_nz")

    assert converted == 0


def test_convert_missing_bf16_weights_to_nz(monkeypatch):
    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj_qkvbfg_a = _DummyLinear(32, 16)
            self.eh_proj = torch.nn.Linear(16, 16, bias=False).to(torch.bfloat16)
            self.rot = torch.nn.Linear(16, 16, bias=False).to(torch.bfloat16)
            self.other = torch.nn.Linear(16, 16, bias=False).to(torch.bfloat16)

    model = _DummyModel()
    fake_device = SimpleNamespace(type="npu")
    with patch.object(torch.Tensor, "device", property(lambda self: fake_device)):
        fake_npu = _make_fake_torch_npu()
        monkeypatch.setattr(kda_w8a8, "torch_npu", fake_npu)
        converted = kda_w8a8.convert_missing_bf16_weights_to_nz([model])

    assert converted == 3
    assert fake_npu.get_npu_format(model.in_proj_qkvbfg_a.weight.data) == kda_w8a8.ACL_FORMAT_FRACTAL_NZ
    assert fake_npu.get_npu_format(model.eh_proj.weight.data) == kda_w8a8.ACL_FORMAT_FRACTAL_NZ
    assert fake_npu.get_npu_format(model.rot.weight.data) == kda_w8a8.ACL_FORMAT_FRACTAL_NZ
    assert fake_npu.get_npu_format(model.other.weight.data) == kda_w8a8.ACL_FORMAT_FRACTAL_ND
