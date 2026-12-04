import torch
import torch.nn.functional as F
import torch_npu

torch.npu.set_device(0)
torch.npu.config.allow_internal_format = True
torch.manual_seed(42)
torch.npu.manual_seed(42)

ev_s = torch.npu.Event(enable_timing=True)
ev_e = torch.npu.Event(enable_timing=True)

def bench_graph(fn, warmup=10, iters=50, inner=10):
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(inner):
            fn()
    for _ in range(warmup):
        g.replay()
    torch.npu.synchronize()
    ev_s.record()
    for _ in range(iters):
        g.replay()
    ev_e.record()
    torch.npu.synchronize()
    return ev_s.elapsed_time(ev_e) * 1000.0 / (iters * inner)

SHAPES = [
    ("in_proj_qkvbfg_a", 12576, 4096, 34),
    ("o_proj", 4096, 4096, 34),
    ("lm_head_tp2", 77440, 4096, 1),
]

for name, N, K, layers in SHAPES:
    print(f"\n=== {name} [N={N}, K={K}, layers={layers}] ===")
    w_bf16_nd = (torch.randn(N, K, device="npu", dtype=torch.bfloat16) * 0.02).contiguous()
    w_bf16_nz = torch_npu.npu_format_cast(w_bf16_nd, 29)
    w_bf16_t_nz = torch_npu.npu_format_cast(w_bf16_nd.t().contiguous(), 29)

    w_f32 = w_bf16_nd.float()
    scale = w_f32.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
    w_int8 = (w_f32 / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    w_int8_t_nz = torch_npu.npu_format_cast(w_int8.t().contiguous(), 29)
    scale_f32 = scale.to(torch.float32).contiguous()

    for M in [2, 4, 16, 32, 64, 128]:
        x = torch.randn(M, K, device="npu", dtype=torch.bfloat16).contiguous()
        y_ref = F.linear(x, w_bf16_nd)
        xq0, xs0 = torch_npu.npu_dynamic_quant(x)
        y_int8 = torch_npu.npu_quant_matmul(xq0, w_int8_t_nz, scale_f32, pertoken_scale=xs0, output_dtype=torch.bfloat16)
        torch.npu.synchronize()
        cos = F.cosine_similarity(y_ref.float().reshape(1, -1), y_int8.float().reshape(1, -1)).item()
        max_d = (y_ref.float() - y_int8.float()).abs().max().item()

        t_nd = bench_graph(lambda: F.linear(x, w_bf16_nd))
        t_nz = bench_graph(lambda: F.linear(x, w_bf16_nz))
        t_mm = bench_graph(lambda: torch.matmul(x, w_bf16_t_nz))
        def run_w8a8():
            xq, xs = torch_npu.npu_dynamic_quant(x)
            return torch_npu.npu_quant_matmul(xq, w_int8_t_nz, scale_f32, pertoken_scale=xs, output_dtype=torch.bfloat16)
        t_w8 = bench_graph(run_w8a8)

        save_ms_nz = (t_nd - t_nz) * layers / 1000.0
        save_ms_w8 = (t_nd - t_w8) * layers / 1000.0
        print(
            f"  M={M:3d} | BF16_ND={t_nd:6.2f}us | BF16_NZ={t_nz:6.2f}us (t_NZ={t_mm:6.2f}us) | "
            f"W8A8_NZ={t_w8:6.2f}us ({t_nd/t_w8:4.2f}x, save={save_ms_w8:+.2f}ms/{layers}L) | cos={cos:.6f}, max_d={max_d:.4f}"
        )
