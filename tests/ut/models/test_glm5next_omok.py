# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.glm5next import omok


def _inputs():
    metadata = SimpleNamespace(
        num_prefills=0,
        num_decodes=0,
        num_actual_tokens=16,
        num_spec_decodes=4,
        non_spec_token_indx=None,
        spec_query_start_loc=torch.arange(0, 17, 4, dtype=torch.int32),
        spec_state_indices_tensor=torch.arange(1, 17, dtype=torch.int32).view(4, 4),
        num_accepted_tokens=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
    )
    with torch.device("meta"):
        conv = torch.empty(17, 6, 6144, dtype=torch.bfloat16)
        state = torch.empty(17, 16, 128, 128, dtype=torch.bfloat16)
        a = SimpleNamespace(
            prefix="kda",
            kv_cache=(conv, state),
            _merged_conv_weight=torch.empty(4, 6144, dtype=torch.bfloat16),
            o_norm=SimpleNamespace(bias=None),
        )
    return a, metadata


@pytest.mark.parametrize(
    "key,value",
    [
        ("num_prefills", 1),
        ("num_decodes", 1),
        ("num_actual_tokens", 14),
        ("num_spec_decodes", 65),
        ("num_spec_decodes", 0),
        ("spec_query_start_loc", None),
        ("spec_state_indices_tensor", None),
        ("num_accepted_tokens", None),
        ("spec_state_indices_tensor", torch.zeros(4, 2, dtype=torch.int32)),
        ("num_accepted_tokens", torch.ones(4, dtype=torch.int64)),
        ("pcp_context", object()),
        ("non_spec_token_indx", torch.arange(1)),
    ],
)
def test_unsupported_metadata_falls_back(key, value):
    a, m = _inputs()
    setattr(m, key, value)
    assert omok.verify_inputs(a, m, 16) is None


def test_replay_updates_pages_and_accepted_width(monkeypatch):
    a, m = _inputs()
    layer = SimpleNamespace(self_attn=a)
    calls = []
    monkeypatch.setattr(omok, "load_operator", lambda: None)
    monkeypatch.setattr(omok, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"kda": m}))
    monkeypatch.setattr(omok, "wait_for_kv_layer_from_connector", lambda _: calls.append("wait"))
    monkeypatch.setattr(omok, "maybe_save_kv_layer_to_connector", lambda *_: calls.append("save"))
    runner = omok.OmokKda()
    runner._run = Mock(return_value=("direct",))
    entries = []

    def capture(layer, args, pages):
        inputs = tuple(None if t is None else torch.empty_like(t) for t in args)
        graph = SimpleNamespace(replay=lambda: calls.append("replay"))
        entry = omok._Entry(graph, inputs, ("recorded",), pages)
        entries.append(entry)
        return entry

    runner._capture = capture

    def step(t):
        return runner(layer, torch.ones(t, 4096, dtype=torch.bfloat16), None, None, None)

    assert step(16) == ("direct",)
    assert step(16) == ("recorded",)
    m.spec_state_indices_tensor = m.spec_state_indices_tensor.flip(0)
    m.num_accepted_tokens.fill_(4)
    assert step(16) == ("recorded",)
    assert len(entries) == 1
    assert torch.equal(entries[0].inputs[-2], m.spec_state_indices_tensor)
    assert torch.equal(entries[0].inputs[-1], m.num_accepted_tokens)
    assert calls == ["wait", "save", "wait", "replay", "save", "wait", "replay", "save"]
    m.num_actual_tokens = 14
    m.spec_query_start_loc = torch.tensor([0, 4, 6, 10, 14], dtype=torch.int32)
    assert step(14) == ("direct",)
    assert runner._run.call_count == 2
    m.num_prefills = 1
    assert step(14) is None
    assert len(entries) == 1


def test_dense_prefix_checks_all_layers_before_writing(monkeypatch):
    monkeypatch.setattr(omok, "load_operator", lambda: None)
    meta, blocks = {}, []
    for i in range(3):
        a, m = _inputs()
        a.prefix = str(i)
        meta[a.prefix] = m
        blocks.append(SimpleNamespace(self_attn=a, mlp=lambda x: x + 1))
    monkeypatch.setattr(omok, "get_forward_context", lambda: SimpleNamespace(attn_metadata=meta))
    runner = omok.OmokKda(tuple(blocks))
    calls = []

    def attention(block, x, residual, post, comb, starts, ids, accepted):
        idx = block.self_attn.prefix
        assert accepted is meta[idx].num_accepted_tokens
        calls.append(idx)
        return residual, post, comb, x * 2

    runner._attention = attention
    x = torch.ones(16, 1, dtype=torch.bfloat16)
    meta["2"].num_prefills = 1
    assert runner(blocks[0], x, None, None, None) is None
    assert not calls
    meta["2"].num_prefills = 0
    assert torch.equal(runner(blocks[0], x, None, None, None)[-1], x * 15)
    assert calls == ["0", "1", "2"]


@pytest.mark.parametrize("tokens", [16, 64, 127, 128, 129, 256, 512])
def test_tp_pipeline_only_uses_the_validated_shape(tokens):
    proj = SimpleNamespace(
        tp_size=4,
        input_is_parallel=True,
        reduce_results=True,
        bias=None,
        custom_op=None,
        weight=torch.empty(4096, 2048, dtype=torch.bfloat16, device="meta"),
        _forward_hooks={},
        _forward_pre_hooks={},
    )
    assert omok.can_pipeline_projection(proj, tokens) == (tokens == 128)
    for field, value in (
        ("custom_op", object()),
        ("bias", 1),
        ("tp_size", 2),
        ("reduce_results", False),
        ("input_is_parallel", False),
        ("_forward_hooks", {0: object()}),
    ):
        assert not omok.can_pipeline_projection(SimpleNamespace(**{**vars(proj), field: value}), 128)


def test_projection_joins_before_second_reduce(monkeypatch):
    from contextlib import nullcontext

    trace = []
    current = SimpleNamespace(wait_stream=lambda _: trace.append("join"))
    side = SimpleNamespace(wait_stream=lambda _: trace.append("ready"))
    monkeypatch.setattr(torch.npu, "current_stream", lambda: current)
    monkeypatch.setattr(torch.npu, "stream", lambda _: nullcontext())

    def gemm(proj, tile, bias):
        trace.append("gemm")
        return tile * 2

    def reduce(x):
        trace.append("reduce")
        return x + 1

    monkeypatch.setattr(omok, "tensor_model_parallel_all_reduce", reduce)
    x = torch.arange(256).view(128, 2)
    y = omok.project_and_reduce(SimpleNamespace(quant_method=SimpleNamespace(apply=gemm)), x, side)
    assert torch.equal(y, x * 2 + 1)
    assert trace == ["gemm", "ready", "reduce", "gemm", "join", "reduce"]
