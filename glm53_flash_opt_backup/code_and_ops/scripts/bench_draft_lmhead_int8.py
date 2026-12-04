import torch
import torch.nn.functional as F
import torch_npu

torch.npu.set_device(0)
dev = torch.device("npu:0")
torch.manual_seed(42)

V, H = 77440, 4096
w = torch.randn((V, H), device=dev, dtype=torch.bfloat16) * 0.02
w_nz_bf16 = torch_npu.npu_format_cast(w.t().contiguous(), 29)

scale = w.float().abs().amax(dim=-1).clamp(min=1e-6) / 127.0
w_int8 = (w.float() / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
w_t_nd = w_int8.t().contiguous()
try:
    w_t_nz = torch_npu.npu_format_cast(w_t_nd, 29)
    has_nz = True
except Exception as e:
    print("INT8 NZ cast failed:", e)
    w_t_nz = None
    has_nz = False

scale_f32 = scale.to(torch.float32).contiguous()

def bench(fn, warmup=20, iters=100):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    s = torch_npu.npu.Event(enable_timing=True)
    e = torch_npu.npu.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.npu.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters

for M in (1, 4, 16, 32):
    x = torch.randn((M, H), device=dev, dtype=torch.bfloat16) * 0.1
    y_ref = F.linear(x, w)
    top_ref = y_ref.argmax(dim=-1)

    t_bf16 = bench(lambda: F.linear(x, w))
    t_bf16_nz = bench(lambda: torch.matmul(x, w_nz_bf16))

    def run_nd():
        xq, xs = torch_npu.npu_dynamic_quant(x)
        return torch_npu.npu_quant_matmul(xq, w_t_nd, scale_f32, pertoken_scale=xs, output_dtype=torch.bfloat16)

    y_nd = run_nd()
    match_nd = (y_nd.argmax(dim=-1) == top_ref).float().mean().item() * 100.0
    t_nd = bench(run_nd)

    msg = f"M={M:2d}: BF16_ND={t_bf16:6.1f}us | BF16_NZ={t_bf16_nz:6.1f}us | INT8_ND={t_nd:6.1f}us ({t_bf16/t_nd:.2f}x, top1={match_nd:.1f}%)"
    if has_nz:
        def run_nz():
            xq, xs = torch_npu.npu_dynamic_quant(x)
            return torch_npu.npu_quant_matmul(xq, w_t_nz, scale_f32, pertoken_scale=xs, output_dtype=torch.bfloat16)
        y_nz = run_nz()
        match_nz = (y_nz.argmax(dim=-1) == top_ref).float().mean().item() * 100.0
        t_nz = bench(run_nz)
        msg += f" | INT8_NZ={t_nz:6.1f}us ({t_bf16/t_nz:.2f}x, top1={match_nz:.1f}%)"
    print(msg, flush=True)
