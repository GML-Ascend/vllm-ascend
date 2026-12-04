import sys, time
import torch
import torch_npu
from fla_npu.ops.ascendc import recurrent_kda

device = torch.device("npu:0")
torch.manual_seed(42)

def run_shape(B, T, H, K, V, n_warmup=20, n_run=200):
    # TND layout as used in GLM-5.3-Flash decode (TP2 -> NV=16/2=8, NK=16/2=8)
    qkv = torch.randn((T, 2 * H * K + H * V), device=device, dtype=torch.bfloat16) * 0.1
    q, k, v = qkv.split([H * K, H * K, H * V], dim=-1)
    q = q.reshape(T, H, K)
    k = k.reshape(T, H, K)
    v = v.reshape(T, H, V)
    g = torch.randn((T, H, K), device=device, dtype=torch.float32) * 0.2
    beta = torch.randn((T, H), device=device, dtype=torch.float32) * 0.2
    A_log = torch.randn((H,), device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn((H, K), device=device, dtype=torch.float32) * 0.1
    cu = torch.arange(0, T + 1, T // B, device=device, dtype=torch.int32)
    slots = torch.arange(0, T, device=device, dtype=torch.int32)
    st = torch.randn((T + 16, H, V, K), device=device, dtype=torch.float32) * 0.05

    def call(st_buf):
        out, _ = recurrent_kda(
            q, k, v, g, beta, st_buf,
            cu_seqlens=cu,
            ssm_state_indices=slots,
            A_log=A_log,
            dt_bias=dt_bias,
            layout="TND",
            scale=128 ** -0.5,
            output_final_state=False,
            inplace_final_state=True,
            state_v_first=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=False,
            safe_gate=True,
            lower_bound=-5.0,
        )
        return out, st_buf

    # One determinism check copy
    st_check = st.clone()
    out_check, st_out = call(st_check)
    torch.npu.synchronize()

    for _ in range(n_warmup):
        call(st)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_run):
        call(st)
    torch.npu.synchronize()
    us = (time.perf_counter() - t0) / n_run * 1e6
    return us, out_check.float().cpu(), st_out.float().cpu()

mode = sys.argv[1]
out_path = sys.argv[2]
res = {}
for name, (B, T, H, K, V) in [
    ("c1_mtp3", (1, 4, 32, 128, 128)),
    ("c16_mtp3", (4, 16, 32, 128, 128)),
    ("c64_mtp3", (16, 64, 32, 128, 128)),
]:
    us, o, s = run_shape(B, T, H, K, V)
    print(f"[{mode}] {name} (B={B}, T={T}, H={H}): {us:.2f} us")
    res[name] = (us, o, s)
torch.save(res, out_path)
