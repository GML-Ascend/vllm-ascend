# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded, layer-local OMOK execution for GLM MTP3 on A3."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector

# Bind only common unpadded shapes. All other eligible shapes still use
# the native recurrence without allocating another graph per layer.
_CAPTURE_BATCHES = (1, 4, 16, 32, 64)
_HEADS, _DIM, _MTP_WIDTH = 16, 128, 4
_WIDTH = _HEADS * _DIM
_MAX_SEQS = 64


@lru_cache(maxsize=1)
def load_operator():
    path = Path(__file__).resolve().parents[2] / "libomok_a3.so"
    if not path.is_file():
        raise RuntimeError(f"Build the A3 OMOK extension before enabling it. Missing {path}")
    torch.ops.load_library(str(path))
    return torch.ops._C_ascend.mega_recurrent_kda_a3.default


def verify_inputs(attn, metadata, tokens):
    if (
        metadata is None
        or metadata.num_prefills
        or metadata.num_decodes
        or metadata.num_actual_tokens != tokens
        or not 1 <= metadata.num_spec_decodes <= _MAX_SEQS
        or getattr(metadata, "pcp_context", None) is not None
        or (metadata.non_spec_token_indx is not None and metadata.non_spec_token_indx.numel())
    ):
        return None
    n = metadata.num_spec_decodes
    starts, ids, accepted = (
        metadata.spec_query_start_loc,
        metadata.spec_state_indices_tensor,
        metadata.num_accepted_tokens,
    )
    if (
        starts is None
        or ids is None
        or accepted is None
        or ids.shape != (n, _MTP_WIDTH)
        or starts.shape != (n + 1,)
        or accepted.shape != (n,)
        or not n <= tokens <= n * _MTP_WIDTH
        or ids.stride(-1) != 1
        or not starts.is_contiguous()
        or not accepted.is_contiguous()
        or any(t.dtype != torch.int32 for t in (starts, ids, accepted))
    ):
        return None
    conv, state = attn.kv_cache
    weight = attn._merged_conv_weight
    if (
        conv.dtype != torch.bfloat16
        or state.dtype != torch.bfloat16
        or conv.stride(-1) != 1
        or conv.shape[1:] != (6, 3 * _WIDTH)
        or state.shape[1:] != (_HEADS, _DIM, _DIM)
        or state.stride()[1:] != (_DIM**2, _DIM, 1)
        or conv.shape[0] != state.shape[0]
        or weight is None
        or weight.shape != (4, 3 * _WIDTH)
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or attn.o_norm.bias is not None
    ):
        return None
    return starts, ids, accepted


@dataclass
class _Entry:
    graph: object
    inputs: tuple
    outputs: tuple
    pages: tuple


class OmokArena:
    """One pool per model. All captured segments replay serially on the model stream."""

    def __init__(self):
        self.stream = torch.npu.Stream()
        self.pool = torch.npu.graph_pool_handle()
        self.reduce_stream = torch.npu.Stream()


def can_pipeline_projection(proj, tokens):
    # The 256-row GEMM uses a different reduction tree when split. Restrict
    # this optimization to the TP4 128-row shape validated on A3.
    return (
        tokens == 128
        and proj.tp_size == 4
        and proj.input_is_parallel
        and proj.reduce_results
        and proj.bias is None
        and getattr(proj, "custom_op", None) is None
        and proj.weight.dtype == torch.bfloat16
        and proj.weight.shape == (4096, 2048)
        and not proj._forward_pre_hooks
        and not proj._forward_hooks
    )


def project_and_reduce(proj, x, side):
    """Overlap the first TP reduction with the second token tile's GEMM."""
    first, second = x.chunk(2, dim=0)
    current = torch.npu.current_stream()
    left = proj.quant_method.apply(proj, first, bias=None)
    side.wait_stream(current)
    with torch.npu.stream(side):
        reduced = tensor_model_parallel_all_reduce(left)
    right = proj.quant_method.apply(proj, second, bias=None)
    # Preserve rank order on the same TP communicator. Both inputs stay
    # live on the graph stream until the side stream rejoins it.
    current.wait_stream(side)
    return torch.cat((reduced, tensor_model_parallel_all_reduce(right)), dim=0)


class OmokKda:
    """Keep mutable metadata and activation inputs outside the captured region."""

    def __init__(self, dense_prefix=()):
        self.dense_prefix = dense_prefix
        self.op = load_operator()
        self.entries = {}
        self.warmed = set()
        self.arena = None

    def _run(self, layer, x, residual, post, comb, *metadata):
        if not self.dense_prefix:
            return self._attention(layer, x, residual, post, comb, *metadata)
        # Keep all mHC intermediates and FFN collectives inside a single
        # replay. Each layer retains its own cache and metadata addresses.
        for i, block in enumerate(self.dense_prefix):
            residual, post, comb, x = self._attention(block, x, residual, post, comb, *metadata[3 * i : 3 * i + 3])
            x = block.mlp(x)
        return residual, post, comb, x

    def _attention(self, layer, x, residual, post, comb, starts, ids, accepted):
        residual, post, comb, x = layer._mhc_before_attention(x, residual, post, comb)
        a = layer.self_attn
        t = x.shape[0]
        projected = a.in_proj_qkvbfg_a(x)[0]
        qkv, beta, f, g = projected.split((3 * _WIDTH, _HEADS, _DIM, _DIM), dim=-1)
        decay = a.f_b_proj(f)[0].view(1, t, _HEADS, _DIM)
        gate = a.g_b_proj(g)[0].view(t, _HEADS, _DIM)
        conv, state = a.kv_cache
        output = self.op(
            qkv,
            a._merged_conv_weight,
            conv,
            state,
            decay,
            beta[None],
            a.A_log,
            a.dt_bias,
            gate,
            a.o_norm.weight,
            starts,
            ids,
            accepted,
            a.kda_lower_bound,
            a.o_norm.eps,
            False,
        )
        # Keep the original reduction tree and BF16 rounding for generation.
        output = a.o_norm(output[None], gate)
        projected = output.view(t, _WIDTH)
        if self.arena is not None and ids.shape[0] == 32 and can_pipeline_projection(a.o_proj, t):
            x = project_and_reduce(a.o_proj, projected, self.arena.reduce_stream)
        else:
            x = a.o_proj(projected)[0]
        return layer._mhc_after_attention(x, residual, post, comb)

    def _capture(self, layer, args, pages):
        if self.arena is None:
            self.arena = OmokArena()
        current = torch.npu.current_stream()
        self.arena.stream.wait_stream(current)
        with torch.npu.stream(self.arena.stream):
            # Never consume live state while recording the graph.
            inputs = tuple(
                torch.zeros_like(t, memory_format=torch.contiguous_format) if t is not None else None for t in args
            )
            graph = torch.npu.NPUGraph()
            graph.capture_begin(pool=self.arena.pool, capture_error_mode="thread_local")
            try:
                outputs = self._run(layer, *inputs)
            finally:
                graph.capture_end()
            graph.super_kernel_optimize(optimize_options={"dcci_after_kernel_end": [".*"]})
        current.wait_stream(self.arena.stream)
        logger.info_once("GLM A3 OMOK captured mHC, KDA projections, recurrence and TP reduction.")
        return _Entry(graph, inputs, outputs, pages)

    def __call__(self, layer, x, residual, post, comb):
        a = layer.self_attn
        meta = get_forward_context().attn_metadata
        if not isinstance(meta, dict) or x.dtype != torch.bfloat16:
            return None
        batch = verify_inputs(a, meta.get(a.prefix), x.shape[0])
        if batch is None:
            return None
        n = batch[1].shape[0]
        args = (x, residual, post, comb, *batch)
        if self.dense_prefix:
            # Validate the entire segment before any state update. The model
            # excludes KV connectors and intermediate auxiliary taps here.
            for block in self.dense_prefix[1:]:
                other = block.self_attn
                more = verify_inputs(other, meta.get(other.prefix), x.shape[0])
                if more is None or more[1].shape[0] != n:
                    return None
                args += more
        else:
            wait_for_kv_layer_from_connector(a.prefix)
        key = (n, post is None)
        if n not in _CAPTURE_BATCHES or x.shape[0] != n * _MTP_WIDTH or key not in self.warmed:
            out = self._run(layer, *args)
            if x.shape[0] == n * _MTP_WIDTH:
                self.warmed.add(key)
        else:
            pages = tuple(
                t.data_ptr()
                for block in self.dense_prefix or (layer,)
                for t in (*block.self_attn.kv_cache, block.self_attn._merged_conv_weight)
            )
            entry = self.entries.get(key)
            if entry is None or entry.pages != pages:
                entry = self._capture(layer, args, pages)
                self.entries[key] = entry
            for dst, src in zip(entry.inputs, args):
                if dst is not None:
                    dst.copy_(src)
            entry.graph.replay()
            out = entry.outputs
        if not self.dense_prefix:
            maybe_save_kv_layer_to_connector(a.prefix, [])
        return out
