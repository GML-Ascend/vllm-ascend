import time, numpy as np, torch, torch_npu
from bench_moe_w4a8_gate1 import (
    load_real_experts, pack_int4_to_int8, process_w4a8_scale,
    swiglu_ref, bench_fn, metrics, make_group_list, NUM_EXPERTS, ACL_FORMAT_FRACTAL_NZ
)

torch_npu.npu.config.allow_internal_format = True

def quant_pg(w_f32, g=128):
    E, N, K = w_f32.shape
    wg = w_f32.reshape(E, N, K // g, g)
    s = (wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0).float()  # [E, N, K//g, 1]
    wq = (wg / s).round().clamp(-8, 7).to(torch.int8).reshape(E, N, K)
    # w_t: [E, K, N]
    w_t = wq.transpose(1, 2).contiguous()
    # scale_t: [E, K//g, N] -> bias per group? Let's check: sum over K per expert: 8 * sum_k(w * s)
    s_expand = s.repeat(1, 1, 1, g).reshape(E, N, K).transpose(1, 2)  # [E, K, N]
    bias = (8.0 * (w_t.float() * s_expand).sum(dim=1)).contiguous()
    # scale for npu_grouped_matmul: [E, K//g, N] -> process_w4a8_scale expects [E, N, K//g] -> transpose(1,2) -> [E, K//g, N]
    s_u64 = process_w4a8_scale(s.squeeze(-1))
    w_nz = torch_npu.npu_format_cast(pack_int4_to_int8(w_t), ACL_FORMAT_FRACTAL_NZ).view(torch.int32)
    return w_nz, s_u64, bias

w13_i8, w13_s, w2_i8, w2_s = load_real_experts()
w13_f32 = (w13_i8.float() * w13_s.float()).npu()
w2_f32 = (w2_i8.float() * w2_s.float()).npu()

w13_nz, s13_u64, b13 = quant_pg(w13_f32, 128)
w2_nz, s2_u64, b2 = quant_pg(w2_f32, 128)

for M in (64, 512):
    torch.manual_seed(42 + M)
    x = torch.randn(M, 4096, dtype=torch.bfloat16, device="npu")
    gl = make_group_list(M, NUM_EXPERTS)
    gl_counts = torch.cat([gl[:1], torch.diff(gl, dim=0)])
    ref_chunks = []
    st = 0
    for e in range(NUM_EXPERTS):
        c = int(gl_counts[e].item())
        if c > 0:
            xe = x[st:st+c].float()
            ref_chunks.append(swiglu_ref(xe @ w13_f32[e].t()) @ w2_f32[e].t())
            st += c
    ref = torch.cat(ref_chunks, dim=0)

    def run_pg():
        xq, xs = torch_npu.npu_dynamic_quant(x)
        h = torch_npu.npu_grouped_matmul(
            x=[xq], weight=[w13_nz], scale=[s13_u64], bias=[b13],
            per_token_scale=[xs], split_item=2, group_type=0,
            group_list=gl_counts, group_list_type=1, output_dtype=torch.bfloat16,
        )[0]
        h = swiglu_ref(h).to(torch.bfloat16)
        hq, hs = torch_npu.npu_dynamic_quant(h)
        return torch_npu.npu_grouped_matmul(
            x=[hq], weight=[w2_nz], scale=[s2_u64], bias=[b2],
            per_token_scale=[hs], split_item=2, group_type=0,
            group_list=gl_counts, group_list_type=1, output_dtype=torch.bfloat16,
        )[0]

    t, out = bench_fn(run_pg)
    c, r = metrics(ref, out)
    print(f"pg128 M={M:3d} | time={t:7.1f} us | cos={c:.5f} | rel_l2={r:.4f}")
