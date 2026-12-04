import glob
import os
import time
import numpy as np
import torch
import torch_npu
from safetensors import safe_open

torch_npu.npu.config.allow_internal_format = True

MODEL_DIR = "/data_work/models/GLM-5.3-Flash-w8a8"
LAYER_IDX = 3
NUM_EXPERTS = 36  # 288 / 8 = 36 experts per die under EP=8
ACL_FORMAT_FRACTAL_NZ = 29


def load_real_experts():
    need = {}
    for e in range(NUM_EXPERTS):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for suf in ("weight", "weight_scale", "weight_offset"):
                need[f"model.language_model.layers.{LAYER_IDX}.mlp.experts.{e}.{proj}.{suf}"] = None

    for fp in sorted(glob.glob(os.path.join(MODEL_DIR, "*.safetensors"))):
        with safe_open(fp, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for k in list(need.keys()):
                if need[k] is None and k in keys:
                    need[k] = f.get_tensor(k)
        if all(v is not None for v in need.values()):
            break

    missing = [k for k, v in need.items() if v is None]
    assert not missing, f"Missing keys: {missing[:5]}"

    g_w = torch.stack([need[f"model.language_model.layers.{LAYER_IDX}.mlp.experts.{e}.gate_proj.weight"] for e in range(NUM_EXPERTS)], dim=0)
    g_s = torch.stack([need[f"model.language_model.layers.{LAYER_IDX}.mlp.experts.{e}.gate_proj.weight_scale"] for e in range(NUM_EXPERTS)], dim=0).float()
    u_w = torch.stack([need[f"model.language_model.layers.{LAYER_IDX}.mlp.experts.{e}.up_proj.weight"] for e in range(NUM_EXPERTS)], dim=0)
    u_s = torch.stack([need[f"model.language_model.layers.{LAYER_IDX}.mlp.experts.{e}.up_proj.weight_scale"] for e in range(NUM_EXPERTS)], dim=0).float()
    d_w = torch.stack([need[f"model.language_model.layers.{LAYER_IDX}.mlp.experts.{e}.down_proj.weight"] for e in range(NUM_EXPERTS)], dim=0)
    d_s = torch.stack([need[f"model.language_model.layers.{LAYER_IDX}.mlp.experts.{e}.down_proj.weight_scale"] for e in range(NUM_EXPERTS)], dim=0).float()

    w13_i8 = torch.cat([g_w, u_w], dim=1)  # [36, 4096, 4096]
    w13_s = torch.cat([g_s, u_s], dim=1)   # [36, 4096, 1]
    w2_i8 = d_w                             # [36, 4096, 2048]
    w2_s = d_s                              # [36, 4096, 1]
    return w13_i8, w13_s, w2_i8, w2_s


def pack_int4_to_int8(weight: torch.Tensor) -> torch.Tensor:
    shape = weight.shape
    w = weight.reshape(-1, 2)
    w0 = w[:, :1]
    w1 = w[:, 1:]
    w_packed = torch.bitwise_or(torch.bitwise_left_shift(w1, 4), w0 & 0b00001111)
    return w_packed.reshape(shape[:-1] + (shape[-1] // 2,)).clone()


def process_w4a8_scale(scale_f32: torch.Tensor) -> torch.Tensor:
    # scale_f32: [E, N, 1] -> [E, 1, N] -> int64 packed uint32
    s = scale_f32.transpose(1, 2).contiguous()
    s_np = s.cpu().numpy()
    s_np.dtype = np.uint32
    return torch.from_numpy(s_np.astype(np.int64)).npu()


def quantize_int4_per_channel(w_f32: torch.Tensor):
    # w_f32: [E, N, K]
    scale = (w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0).float()
    w_q4 = (w_f32 / scale).round().clamp(-8, 7).to(torch.int8)
    return w_q4, scale


def quantize_int4_per_group(w_f32: torch.Tensor, group_size: int = 128):
    E, N, K = w_f32.shape
    wg = w_f32.reshape(E, N, K // group_size, group_size)
    scale = (wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0).float()
    wq = (wg / scale).round().clamp(-8, 7)
    w_deq = (wq * scale).reshape(E, N, K)
    return w_deq, scale


def swiglu_ref(x13: torch.Tensor) -> torch.Tensor:
    n = x13.shape[-1] // 2
    g, u = x13[..., :n], x13[..., n:]
    return torch.nn.functional.silu(g.float()) * u.float()


def bench_fn(fn, warmup=10, iters=30):
    for _ in range(warmup):
        out = fn()
    torch.npu.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1e6)
    times.sort()
    return times[len(times) // 2], out


def metrics(ref: torch.Tensor, pred: torch.Tensor):
    r = ref.float().reshape(-1)
    p = pred.float().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(r.unsqueeze(0), p.unsqueeze(0)).item()
    rel = (torch.norm(r - p) / (torch.norm(r) + 1e-12)).item()
    return cos, rel


def make_group_list(M: int, E: int = NUM_EXPERTS) -> torch.Tensor:
    # Spread M tokens across E experts (cumsum, group_list_type=0)
    counts = torch.zeros(E, dtype=torch.int64)
    for i in range(M):
        counts[(i * 7 + 3) % E] += 1
    return torch.cumsum(counts, dim=0).npu()


def main():
    print("Loading 36 real MoE experts from layer 3...")
    w13_i8_cpu, w13_s_cpu, w2_i8_cpu, w2_s_cpu = load_real_experts()
    w13_f32 = (w13_i8_cpu.float() * w13_s_cpu.float()).npu()
    w2_f32 = (w2_i8_cpu.float() * w2_s_cpu.float()).npu()

    # Check weight quantization error (pure weight reconstruction)
    w13_q4_pc, s13_pc = quantize_int4_per_channel(w13_f32)
    w2_q4_pc, s2_pc = quantize_int4_per_channel(w2_f32)
    w13_deq_pc = w13_q4_pc.float() * s13_pc
    w2_deq_pc = w2_q4_pc.float() * s2_pc

    w13_deq_pg, s13_pg = quantize_int4_per_group(w13_f32, 128)
    w2_deq_pg, s2_pg = quantize_int4_per_group(w2_f32, 128)

    print("=== Pure Weight Reconstruction Error (36 experts) ===")
    print(f"  w13 per-channel INT4: cos={metrics(w13_f32, w13_deq_pc)[0]:.6f}, rel_l2={metrics(w13_f32, w13_deq_pc)[1]:.6f}")
    print(f"  w13 per-group128 INT4: cos={metrics(w13_f32, w13_deq_pg)[0]:.6f}, rel_l2={metrics(w13_f32, w13_deq_pg)[1]:.6f}")
    print(f"  w2  per-channel INT4: cos={metrics(w2_f32, w2_deq_pc)[0]:.6f}, rel_l2={metrics(w2_f32, w2_deq_pc)[1]:.6f}")
    print(f"  w2  per-group128 INT4: cos={metrics(w2_f32, w2_deq_pg)[0]:.6f}, rel_l2={metrics(w2_f32, w2_deq_pg)[1]:.6f}")

    # Prepare W8A8 weights (NZ)
    w13_w8 = torch_npu.npu_format_cast(w13_i8_cpu.npu().transpose(1, 2).contiguous(), ACL_FORMAT_FRACTAL_NZ)
    w2_w8 = torch_npu.npu_format_cast(w2_i8_cpu.npu().transpose(1, 2).contiguous(), ACL_FORMAT_FRACTAL_NZ)
    w13_s_w8 = w13_s_cpu.npu().squeeze(-1).bfloat16().contiguous()
    w2_s_w8 = w2_s_cpu.npu().squeeze(-1).bfloat16().contiguous()

    # Prepare W4A8 per-channel weights (matching vllm_ascend/quantization/methods/w4a8/w4a8.py)
    w13_t = w13_q4_pc.transpose(1, 2).contiguous()  # [E, K, N]
    w2_t = w2_q4_pc.transpose(1, 2).contiguous()
    w13_bias = (8.0 * (w13_t.float() * s13_pc.transpose(1, 2)).sum(dim=1)).contiguous()
    w2_bias = (8.0 * (w2_t.float() * s2_pc.transpose(1, 2)).sum(dim=1)).contiguous()
    w13_s_u64 = process_w4a8_scale(s13_pc).squeeze(1)
    w2_s_u64 = process_w4a8_scale(s2_pc)
    w13_w4_nz = torch_npu.npu_format_cast(pack_int4_to_int8(w13_t), ACL_FORMAT_FRACTAL_NZ).view(torch.int32)
    w2_w4_nz = torch_npu.npu_format_cast(pack_int4_to_int8(w2_t), ACL_FORMAT_FRACTAL_NZ).view(torch.int32)

    w8_mb = (w13_w8.numel() * w13_w8.element_size() + w2_w8.numel() * w2_w8.element_size()) / (1024**2)
    w4_mb = (w13_w4_nz.numel() * w13_w4_nz.element_size() + w2_w4_nz.numel() * w2_w4_nz.element_size()) / (1024**2)
    print(f"\n=== Weight Footprint (36 experts) ===\n  W8A8_NZ: {w8_mb:.1f} MB | W4A8_NZ: {w4_mb:.1f} MB ({w4_mb/w8_mb:.2f}x)")

    # Free fp32 weights before bench/probe except keep a small copy or recompute per-token ref
    del w13_q4_pc, w2_q4_pc, w13_deq_pc, w2_deq_pc, w13_deq_pg, w2_deq_pg
    torch.npu.empty_cache()

    print("\n=== Cold-Cache Speed & End-to-End MLP Accuracy (GMM1 + SwiGLU + GMM2) ===")
    for M in (16, 64, 256, 512):
        torch.manual_seed(42 + M)
        x = torch.randn(M, 4096, dtype=torch.bfloat16, device="npu")
        gl = make_group_list(M, NUM_EXPERTS)
        gl_counts = torch.cat([gl[:1], torch.diff(gl, dim=0)])

        # FP32 Reference per expert
        ref_chunks = []
        start = 0
        for e in range(NUM_EXPERTS):
            c = int(gl_counts[e].item())
            if c > 0:
                xe = x[start : start + c].float()
                h13 = xe @ w13_f32[e].t()
                act = swiglu_ref(h13)
                out_e = act @ w2_f32[e].t()
                ref_chunks.append(out_e)
                start += c
        ref = torch.cat(ref_chunks, dim=0)

        def run_w8a8():
            xq, xs = torch_npu.npu_dynamic_quant(x)
            h = torch_npu.npu_grouped_matmul(
                x=[xq],
                weight=[w13_w8],
                scale=[w13_s_w8],
                bias=None,
                per_token_scale=[xs],
                split_item=2,
                group_type=0,
                group_list=gl,
                group_list_type=0,
                output_dtype=torch.bfloat16,
            )[0]
            h = swiglu_ref(h).to(torch.bfloat16)
            hq, hs = torch_npu.npu_dynamic_quant(h)
            return torch_npu.npu_grouped_matmul(
                x=[hq],
                weight=[w2_w8],
                scale=[w2_s_w8],
                bias=None,
                per_token_scale=[hs],
                split_item=2,
                group_type=0,
                group_list=gl,
                group_list_type=0,
                output_dtype=torch.bfloat16,
            )[0]

        def run_w4a8():
            xq, xs = torch_npu.npu_dynamic_quant(x)
            h = torch_npu.npu_grouped_matmul(
                x=[xq],
                weight=[w13_w4_nz],
                scale=[w13_s_u64.unsqueeze(-2)],
                bias=[w13_bias],
                per_token_scale=[xs],
                split_item=2,
                group_type=0,
                group_list=gl_counts,
                group_list_type=1,
                output_dtype=torch.bfloat16,
            )[0]
            h = swiglu_ref(h).to(torch.bfloat16)
            hq, hs = torch_npu.npu_dynamic_quant(h)
            return torch_npu.npu_grouped_matmul(
                x=[hq],
                weight=[w2_w4_nz],
                scale=[w2_s_u64],
                bias=[w2_bias],
                per_token_scale=[hs],
                split_item=2,
                group_type=0,
                group_list=gl_counts,
                group_list_type=1,
                output_dtype=torch.bfloat16,
            )[0]

        t_w8, out_w8 = bench_fn(run_w8a8)
        t_w4, out_w4 = bench_fn(run_w4a8)
        c8, r8 = metrics(ref, out_w8)
        c4, r4 = metrics(ref, out_w4)
        print(f"  M={M:3d} | W8A8={t_w8:7.1f} us (cos={c8:.5f}, rel={r8:.4f}) | W4A8={t_w4:7.1f} us (cos={c4:.5f}, rel={r4:.4f}) | speedup={t_w8/t_w4:.2f}x")

    # Probe per-group (g=128) in npu_grouped_matmul
    print("\n=== Probe per-group (g=128) INT4 in npu_grouped_matmul ===")
    try:
        x = torch.randn(64, 4096, dtype=torch.bfloat16, device="npu")
        gl_counts = torch.cat([make_group_list(64, NUM_EXPERTS)[:1], torch.diff(make_group_list(64, NUM_EXPERTS), dim=0)])
        xq, xs = torch_npu.npu_dynamic_quant(x)
        # s13_pg is [36, 4096, 32, 1] -> [36, 32, 4096]
        s_pg_u64 = process_w4a8_scale(s13_pg.squeeze(-1).reshape(NUM_EXPERTS, 4096, 32))
        out_pg = torch_npu.npu_grouped_matmul(
            x=[xq],
            weight=[w13_w4_nz],
            scale=[s_pg_u64],
            bias=[w13_bias],
            per_token_scale=[xs],
            split_item=2,
            group_type=0,
            group_list=gl_counts,
            group_list_type=1,
            output_dtype=torch.bfloat16,
        )[0]
        print(f"  per-group GMM1 SUCCESS! shape={tuple(out_pg.shape)}")
    except Exception as e:
        print(f"  per-group GMM1 FAILED: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
