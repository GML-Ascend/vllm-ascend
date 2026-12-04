import argparse
import csv
import glob
import importlib
import os
import shutil
import sys
import time
import torch
import torch.distributed as dist
import torch_npu

sys.path.insert(0, "/workspace/ops-transformer-cann91/experimental/attention/mega_kernel")
from tests import test_mtp_graph_a3 as base
from tests.support.torch_acl_bridge import aligned_copy, initialized_outputs

mm = importlib.import_module("cann_ops_transformer_custom.ops.attention.mega_kernel_mc2")


def build_graph(rows: int, local_rank: int, world_size: int, device: torch.device, tp_group, tp_name: str, ep_name: str, replicated: bool):
    heads = 4
    L = 4
    conv_width = 6
    channels = heads * 384
    num_reqs = rows // L

    torch.manual_seed(3000 + local_rank)
    batch, attrs = base._prepare_fixture_inputs(
        bucket_rows=rows,
        valid_rows=rows,
        heads=heads,
        expert_mode="int8",
        native_nz=True,
        ep_world=world_size,
        ep_rank=local_rank,
        device=device,
    )
    for k in ("x", "post_h_out", "post_h_post", "post_h_res", "router_weight", "router_bias"):
        dist.broadcast(batch[k], src=0, group=tp_group)
    torch.npu.synchronize()
    if replicated:
        dn_sc_dtype = batch["expert_down_channel_scale"].dtype
        batch["expert_weight"] = aligned_copy(torch.randint(-60, 60, (4096, 4096), dtype=torch.int8, device=device))
        batch["expert_channel_scale"] = aligned_copy((torch.rand((4096,), dtype=torch.float32, device=device) * 0.02 + 0.005))
        batch["expert_down_weight"] = aligned_copy(torch.randint(-60, 60, (4096, 2048), dtype=torch.int8, device=device))
        batch["expert_down_channel_scale"] = aligned_copy(
            (torch.rand((4096,), dtype=torch.float32, device=device) * 0.02 + 0.005).to(dn_sc_dtype)
        )

    batch["conv_state"] = aligned_copy(torch.randn((num_reqs + 4, conv_width, channels), dtype=torch.bfloat16, device=device) * 0.1)
    batch["recurrent_state"] = aligned_copy(torch.randn((rows + 8, heads, 128, 128), dtype=torch.float32, device=device) * 0.05)
    batch["cu_seqlens"] = aligned_copy(torch.arange(0, rows + 1, L, dtype=torch.int32, device=device))
    idx = torch.empty((rows, 2), dtype=torch.int32, device=device)
    for b in range(num_reqs):
        init_off = b % 4
        for t in range(L):
            idx[b * L + t, 0] = (b << 4) | init_off
            idx[b * L + t, 1] = b * L + t
    batch["state_indices"] = aligned_copy(idx)

    attrs_int, attrs_float = base._pack_attrs(attrs, 30)
    inputs = base._ordered_inputs(batch)
    outputs = initialized_outputs(device, heads, rows=rows, stage23=True)

    prop_rounds = (1 << 30) | (world_size << 8) | 1
    ws_sz = mm.mega_kernel_mc2_workspace_size(
        inputs, outputs, attrs_int, attrs_float, tp_name, ep_name,
        "AllReduce=level0:fullmesh", "AlltoAll=level0:fullmesh;level1:pairwise", local_rank, prop_rounds
    )
    ws = torch.empty((max(ws_sz, 1),), dtype=torch.uint8, device=device)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        handle = mm.prepare_mega_kernel_mc2(
            inputs, outputs, attrs_int, attrs_float, tp_name, ep_name,
            "AllReduce=level0:fullmesh", "AlltoAll=level0:fullmesh;level1:pairwise", local_rank, prop_rounds, ws
        )
        handle.run_on_current_stream()
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g, stream=stream):
        handle.run_on_current_stream()
    torch.npu.synchronize()
    return g, outputs


def bench_one(g, local_rank: int, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        g.replay()
    torch.npu.synchronize()
    dist.barrier()

    times_us = []
    for _ in range(iters):
        t0 = time.perf_counter()
        g.replay()
        torch.npu.synchronize()
        t1 = time.perf_counter()
        times_us.append((t1 - t0) * 1e6)
    times_us.sort()
    p50 = times_us[len(times_us) // 2]
    return p50


def profile_rank0(g, local_rank: int, prof_dir: str = "/tmp/prof_abc_r0"):
    if local_rank == 0:
        shutil.rmtree(prof_dir, ignore_errors=True)
        os.makedirs(prof_dir, exist_ok=True)
    dist.barrier()

    if local_rank == 0:
        exp_cfg = torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        )
        with torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(prof_dir),
            experimental_config=exp_cfg,
        ) as prof:
            for _ in range(3):
                g.replay()
                torch.npu.synchronize()
                prof.step()
    else:
        for _ in range(3):
            g.replay()
            torch.npu.synchronize()
    dist.barrier()

    if local_rank == 0:
        csvs = glob.glob(os.path.join(prof_dir, "**", "kernel_details.csv"), recursive=True)
        aicpu_cnt = 0
        mega_durs = []
        all_kernels = {}
        for p in csvs:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    name = row.get("Name", "") or row.get("Op Name", "")
                    dur = float(row.get("Duration(us)", 0.0) or 0.0)
                    all_kernels[name] = all_kernels.get(name, 0) + 1
                    if "Aicpu" in name or "aicpu" in name or "Hcom" in name:
                        aicpu_cnt += 1
                    if "MegaKernelMc2" in name and "Aicpu" not in name:
                        mega_durs.append(dur)
        avg_mega = sum(mega_durs) / len(mega_durs) if mega_durs else 0.0
        print(f"[PROF_RANK0] csvs={len(csvs)} aicpu_or_hcom_cnt={aicpu_cnt} mega_cnt={len(mega_durs)} mega_avg_us={avg_mega:.1f}")
        for k, v in sorted(all_kernels.items()):
            print(f"  kernel: {k} x{v}")
        shutil.rmtree(prof_dir, ignore_errors=True)
        return aicpu_cnt
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--replicated", action="store_true")
    parser.add_argument("--prof", action="store_true")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "16"))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl", rank=local_rank, world_size=world_size)
    device = torch.device(f"npu:{local_rank}")

    tp_group = dist.new_group(ranks=list(range(world_size)))
    ep_group = dist.new_group(ranks=list(range(world_size)))
    for grp in (tp_group, ep_group):
        ping = torch.ones(16, dtype=torch.float32, device=device)
        dist.all_reduce(ping, group=grp)
    torch.npu.synchronize()
    tp_name = tp_group._get_backend(device).get_hccl_comm_name(local_rank)
    ep_name = ep_group._get_backend(device).get_hccl_comm_name(local_rank)

    aicpu_cnt = 0
    for rows in (48, 64, 128):
        g, outputs = build_graph(rows, local_rank, world_size, device, tp_group, tp_name, ep_name, args.replicated)
        p50 = bench_one(g, local_rank)
        if local_rank == 0:
            st = [int(outputs[i].abs().max().item()) for i in (8, 25, 29, 41, 49)]
            print(f"[BENCH {args.tag}] rows={rows} P50={p50:.1f} us status={st}")
            assert all(v == 0 for v in st)
        if args.prof and rows == 128:
            aicpu_cnt = profile_rank0(g, local_rank)

    dist.barrier()
    dist.destroy_process_group()
    if local_rank == 0 and args.prof:
        assert aicpu_cnt == 0, f"Expected 0 AICPU/HCOM kernels, got {aicpu_cnt}"


if __name__ == "__main__":
    main()
