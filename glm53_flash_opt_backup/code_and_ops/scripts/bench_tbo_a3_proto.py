import argparse
import os
import torch
import torch.distributed as dist
import torch_npu
from fla_npu.ops.ascendc import recurrent_kda


def run_2a_single_die():
    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    torch.manual_seed(42)

    HV = 32
    D = 128
    H = 4096
    N_LAYERS = 16

    w_in = torch.randn((H, 12576), device=dev, dtype=torch.bfloat16) * 0.02
    w_o = torch.randn((H, H), device=dev, dtype=torch.bfloat16) * 0.02
    w_moe = torch.randn((H, H), device=dev, dtype=torch.bfloat16) * 0.02
    A_log = torch.randn((HV,), device=dev, dtype=torch.float32) * 0.2
    dt_bias = torch.randn((HV, D), device=dev, dtype=torch.float32) * 0.1

    def build_batch(M):
        n_req = M // 4
        x = torch.randn((M, H), device=dev, dtype=torch.bfloat16) * 0.1
        g = torch.randn((1, M, HV, D), device=dev, dtype=torch.float32) * 0.5
        beta = torch.randn((1, M, HV), device=dev, dtype=torch.float32) * 0.5
        st = torch.randn((n_req * 4 + 16, HV, D, D), device=dev, dtype=torch.float32) * 0.05
        cu = torch.arange(0, M + 1, 4, device=dev, dtype=torch.int32)
        idx = torch.arange(M, device=dev, dtype=torch.int32).reshape(n_req, 4)
        acc = torch.full((n_req,), 4, device=dev, dtype=torch.int32)
        return dict(x=x, g=g, beta=beta, st=st, cu=cu, idx=idx, acc=acc)

    def kda_step(b, st_work):
        proj = torch.matmul(b["x"], w_in)
        q, k, v = proj[:, : 3 * HV * D].split([HV * D, HV * D, HV * D], dim=-1)
        q = q.reshape(1, -1, HV, D)
        k = k.reshape(1, -1, HV, D)
        v = v.reshape(1, -1, HV, D)
        out, _ = recurrent_kda(
            q, k, v, b["g"], b["beta"], st_work,
            cu_seqlens=b["cu"], ssm_state_indices=b["idx"],
            A_log=A_log, dt_bias=dt_bias, num_accepted_tokens=b["acc"],
            layout="BSND", scale=D ** -0.5, output_final_state=False,
            inplace_final_state=True, state_v_first=True,
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.0,
        )
        y = torch.matmul(out.reshape(-1, HV * D), w_o)
        y = torch.matmul(y, w_moe)
        return y

    def time_fn(fn, warmup=10, iters=50):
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
        return s.elapsed_time(e) / iters

    s0 = torch_npu.npu.Stream(device=dev)
    s1 = torch_npu.npu.Stream(device=dev)
    ev_start = torch_npu.npu.Event()
    ev0 = torch_npu.npu.Event()
    ev1 = torch_npu.npu.Event()

    print("=== Subtest 2A: Single-die AIC/AIV TBO (16 layers) ===")
    for M in (64, 128):
        full = build_batch(M)
        h0 = build_batch(M // 2)
        h1 = build_batch(M // 2)
        st_full = full["st"].clone()
        st_h0 = h0["st"].clone()
        st_h1 = h1["st"].clone()

        def run_serial_full():
            for _ in range(N_LAYERS):
                kda_step(full, st_full)

        def run_serial_2xhalf():
            for _ in range(N_LAYERS):
                kda_step(h0, st_h0)
                kda_step(h1, st_h1)

        def run_tbo_2stream():
            cur = torch.npu.current_stream(dev)
            ev_start.record(cur)
            s0.wait_event(ev_start)
            s1.wait_event(ev_start)
            for _ in range(N_LAYERS):
                with torch_npu.npu.stream(s0):
                    # AIC in_proj -> AIV recurrent_kda -> AIC o_proj + moe
                    p0 = torch.matmul(h0["x"], w_in)
                    q0, k0, v0 = p0[:, : 3 * HV * D].split([HV * D, HV * D, HV * D], dim=-1)
                    o0, _ = recurrent_kda(
                        q0.reshape(1, -1, HV, D), k0.reshape(1, -1, HV, D), v0.reshape(1, -1, HV, D),
                        h0["g"], h0["beta"], st_h0,
                        cu_seqlens=h0["cu"], ssm_state_indices=h0["idx"],
                        A_log=A_log, dt_bias=dt_bias, num_accepted_tokens=h0["acc"],
                        layout="BSND", scale=D ** -0.5, output_final_state=False,
                        inplace_final_state=True, state_v_first=True,
                        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                        use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.0,
                    )
                    y0 = torch.matmul(o0.reshape(-1, HV * D), w_o)
                    _ = torch.matmul(y0, w_moe)
                with torch_npu.npu.stream(s1):
                    p1 = torch.matmul(h1["x"], w_in)
                    q1, k1, v1 = p1[:, : 3 * HV * D].split([HV * D, HV * D, HV * D], dim=-1)
                    o1, _ = recurrent_kda(
                        q1.reshape(1, -1, HV, D), k1.reshape(1, -1, HV, D), v1.reshape(1, -1, HV, D),
                        h1["g"], h1["beta"], st_h1,
                        cu_seqlens=h1["cu"], ssm_state_indices=h1["idx"],
                        A_log=A_log, dt_bias=dt_bias, num_accepted_tokens=h1["acc"],
                        layout="BSND", scale=D ** -0.5, output_final_state=False,
                        inplace_final_state=True, state_v_first=True,
                        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                        use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.0,
                    )
                    y1 = torch.matmul(o1.reshape(-1, HV * D), w_o)
                    _ = torch.matmul(y1, w_moe)
            ev0.record(s0)
            ev1.record(s1)
            cur.wait_event(ev0)
            cur.wait_event(ev1)

        # Correctness check (1 layer)
        st_ref = h0["st"].clone()
        st_test = h0["st"].clone()
        y_ref = kda_step(h0, st_ref)
        torch.npu.synchronize()
        with torch_npu.npu.stream(s0):
            y_tbo = kda_step(h0, st_test)
        s0.synchronize()
        diff = (y_ref.float() - y_tbo.float()).abs().max().item()
        assert diff < 1e-2, f"Mismatch diff={diff}"

        t_full = time_fn(run_serial_full)
        t_2xh = time_fn(run_serial_2xhalf)
        t_tbo = time_fn(run_tbo_2stream)
        print(
            f"M={M:3d}: Serial_Full={t_full:6.3f}ms | Serial_2xHalf={t_2xh:6.3f}ms ({(t_full/t_2xh-1)*100:+.1f}%) "
            f"| TBO_2Stream={t_tbo:6.3f}ms | vs_Full={(t_full/t_tbo-1)*100:+.2f}% | vs_2xHalf={(t_2xh/t_tbo-1)*100:+.2f}% | max_diff={diff:.2e}"
        )


def run_2b_hccl():
    import torch_npu.distributed as _  # ensure hccl backend
    rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group(backend="hccl")
    torch.npu.set_device(rank)
    dev = torch.device(f"npu:{rank}")

    pg0 = dist.new_group([0, 1])
    pg1 = dist.new_group([0, 1])
    s0 = torch_npu.npu.Stream(device=dev)
    s1 = torch_npu.npu.Stream(device=dev)
    ev_s = torch_npu.npu.Event()
    ev0 = torch_npu.npu.Event()
    ev1 = torch_npu.npu.Event()
    ev_c0 = [torch_npu.npu.Event() for _ in range(16)]

    H = 4096
    HV = 32
    D = 128
    N_LAYERS = 16
    w_in = torch.randn((H, 12576), device=dev, dtype=torch.bfloat16) * 0.02
    w_o = torch.randn((H, H), device=dev, dtype=torch.bfloat16) * 0.02
    A_log = torch.randn((HV,), device=dev, dtype=torch.float32) * 0.2
    dt_bias = torch.randn((HV, D), device=dev, dtype=torch.float32) * 0.1

    def make_ubatch(M):
        n_req = M // 4
        return dict(
            x=torch.randn((M, H), device=dev, dtype=torch.bfloat16) * 0.1,
            g=torch.randn((1, M, HV, D), device=dev, dtype=torch.float32) * 0.5,
            beta=torch.randn((1, M, HV), device=dev, dtype=torch.float32) * 0.5,
            st=torch.randn((n_req * 4 + 16, HV, D, D), device=dev, dtype=torch.float32) * 0.05,
            cu=torch.arange(0, M + 1, 4, device=dev, dtype=torch.int32),
            idx=torch.arange(M, device=dev, dtype=torch.int32).reshape(n_req, 4),
            acc=torch.full((n_req,), 4, device=dev, dtype=torch.int32),
            comm_ar=torch.randn((M, H), device=dev, dtype=torch.bfloat16),
            comm_ep_send=torch.randn((M * 4, H), device=dev, dtype=torch.bfloat16),
            comm_ep_recv=torch.empty((M * 4, H), device=dev, dtype=torch.bfloat16),
        )

    def comp_only(b):
        p = torch.matmul(b["x"], w_in)
        q, k, v = p[:, : 3 * HV * D].split([HV * D, HV * D, HV * D], dim=-1)
        o, _ = recurrent_kda(
            q.reshape(1, -1, HV, D), k.reshape(1, -1, HV, D), v.reshape(1, -1, HV, D),
            b["g"], b["beta"], b["st"],
            cu_seqlens=b["cu"], ssm_state_indices=b["idx"],
            A_log=A_log, dt_bias=dt_bias, num_accepted_tokens=b["acc"],
            layout="BSND", scale=D ** -0.5, output_final_state=False,
            inplace_final_state=True, state_v_first=True,
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.0,
        )
        return torch.matmul(o.reshape(-1, HV * D), w_o)

    def comm_only(b, pg):
        dist.all_reduce(b["comm_ar"], group=pg)
        dist.all_to_all_single(b["comm_ep_recv"], b["comm_ep_send"], group=pg)

    def time_fn(fn, warmup=10, iters=40):
        for _ in range(warmup):
            fn()
        torch.npu.synchronize()
        dist.barrier()
        s = torch_npu.npu.Event(enable_timing=True)
        e = torch_npu.npu.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.npu.synchronize()
        return s.elapsed_time(e) / iters

    if rank == 0:
        print("=== Subtest 2B: 2-die HCCL Comm+Comp TBO (16 layers) ===")
    for M in (64, 128):
        full = make_ubatch(M)
        h0 = make_ubatch(M // 2)
        h1 = make_ubatch(M // 2)

        def run_serial():
            for _ in range(N_LAYERS):
                comp_only(full)
                comm_only(full, pg0)

        def run_tbo():
            cur = torch.npu.current_stream(dev)
            ev_s.record(cur)
            s0.wait_event(ev_s)
            s1.wait_event(ev_s)
            for idx in range(N_LAYERS):
                with torch_npu.npu.stream(s0):
                    comp_only(h0)
                    ev_c0[idx].record(s0)
                with torch_npu.npu.stream(s1):
                    s1.wait_event(ev_c0[idx])
                    comp_only(h1)
                with torch_npu.npu.stream(s0):
                    comm_only(h0, pg0)
                with torch_npu.npu.stream(s1):
                    comm_only(h1, pg1)
            ev0.record(s0)
            ev1.record(s1)
            cur.wait_event(ev0)
            cur.wait_event(ev1)

        t_ser = time_fn(run_serial)
        t_tbo = time_fn(run_tbo)
        if rank == 0:
            print(f"M={M:3d}: Serial_Comp+HCCL={t_ser:6.3f}ms | TBO_Comp+HCCL={t_tbo:6.3f}ms | speedup={(t_ser/t_tbo-1)*100:+.2f}%")

    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["2a", "2b"], required=True)
    args = ap.parse_args()
    if args.mode == "2a":
        run_2a_single_die()
    else:
        run_2b_hccl()
