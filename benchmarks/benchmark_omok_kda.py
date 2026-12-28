# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Four-rank TP smoke test. Run with torchrun --standalone --nproc-per-node=4."""

import os
import time

import torch
import torch.distributed as dist
import torch_npu
from torch.nn.functional import linear

from vllm_ascend.models.glm5next.omok import load_operator
from vllm_ascend.ops.triton.kda.kda import rms_norm_gated


@torch.inference_mode()
def benchmark(batch: int = 4):
    mega = load_operator()
    torch.manual_seed(43 + dist.get_rank())
    t = batch * 4

    def rand(*size, dtype=torch.bfloat16):
        return torch.randn(*size, device="npu", dtype=dtype) * 0.02

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device="npu")

    conv_w = rand(4, 6144)
    x = rand(t, 4096)
    conv = rand(t + 1, 6, 6144)
    state = rand(t + 1, 16, 128, 128)
    weight = rand(128) + 1
    a_log = rand(16, dtype=torch.float32)
    bias = rand(2048, dtype=torch.float32)
    in_w = rand(6416, 4096)
    f_w, g_w = rand(2048, 128), rand(2048, 128)
    out_w = rand(4096, 2048)
    norm = rand(4096) + 1
    starts = ints(list(range(0, t + 1, 4)))
    idx = ints(list(range(1, t + 1))).view(batch, 4)
    accepted = ints([4] * batch)

    def segment():
        y = torch_npu.npu_rms_norm(x, norm, epsilon=1e-5)[0]
        qkv, b, f, g = linear(y, in_w).split([6144, 16, 128, 128], dim=-1)
        gate = linear(f, f_w).view(1, t, 16, 128)
        z = linear(g, g_w).view(t, 16, 128)
        out = mega(
            qkv,
            conv_w,
            conv,
            state,
            gate,
            b.unsqueeze(0),
            a_log,
            bias,
            z,
            weight,
            starts,
            idx,
            accepted,
            -5.0,
            1e-5,
            False,
        )
        out = rms_norm_gated(out[None], z, weight, None, "sigmoid", eps=1e-5)
        out = linear(out.view(t, 2048), out_w)
        dist.all_reduce(out)
        return torch_npu.npu_add_rms_norm(out, x, norm, epsilon=1e-5)[0]

    side = torch.npu.Stream()
    side.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(side):
        for _ in range(3):
            segment()
        side.synchronize()
        graph = torch.npu.NPUGraph()
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            output = segment()
        finally:
            graph.capture_end()
        graph.super_kernel_optimize(optimize_options={"dcci_after_kernel_end": [".*"]})
    torch.npu.current_stream().wait_stream(side)

    for step in range(3):
        accepted.copy_(ints([(i + step) % 4 + 1 for i in range(batch)]))
        idx.copy_(idx.flip(0))
        x.add_(0.004)
        c, s = conv.clone(), state.clone()
        expected = segment().clone(), conv.clone(), state.clone()
        conv.copy_(c)
        state.copy_(s)
        graph.replay()
        torch.npu.synchronize()
        for actual, ref in zip((output, conv, state), expected):
            torch.testing.assert_close(actual.cpu(), ref.cpu(), rtol=0, atol=0)

    for fn in (segment, graph.replay, graph.replay, segment):
        dist.barrier()
        torch.npu.synchronize()
        tic = time.perf_counter()
        for _ in range(100):
            fn()
        torch.npu.synchronize()
        elapsed = torch.tensor((time.perf_counter() - tic) * 1e4, device="npu")
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        if dist.get_rank() == 0:
            print(f"batch={batch} {fn.__name__} {elapsed.item():.2f} us/step (slowest rank)")


if __name__ == "__main__":
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 4:
            raise RuntimeError("Use four ranks for the A3 TP benchmark")
        benchmark()
    finally:
        dist.destroy_process_group()
