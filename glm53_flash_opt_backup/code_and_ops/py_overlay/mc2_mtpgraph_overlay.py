from __future__ import annotations

import importlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import triton
from vllm_ascend.models.glm5next.ops.state_ops import scatter_states
from vllm_ascend.ops.triton.mamba.state_ops import (
    STATE_COPY_BLOCK_BYTES,
    _gather_initial_states_kernel,
)

logger = logging.getLogger("mc2_mtpgraph_overlay")

_LAYER_DISPATCHERS: dict[int, Any] = {}
_OPS_REGISTERED = False


def _ensure_custom_ops_registered() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    def glm5next_mc2_layer_forward(
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        layer_idx: int,
    ) -> list[torch.Tensor]:
        out_h, out_r, out_p, out_c = _LAYER_DISPATCHERS[layer_idx](
            positions, hidden_states, residual, post, comb
        )
        return [out_h, out_r, out_p, out_c]

    def glm5next_mc2_layer_forward_fake(
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        layer_idx: int,
    ) -> list[torch.Tensor]:
        return [
            torch.empty_like(hidden_states),
            torch.empty_like(residual),
            torch.empty_like(post),
            torch.empty_like(comb),
        ]

    direct_register_custom_op(
        op_name="glm5next_mc2_layer_forward",
        op_func=glm5next_mc2_layer_forward,
        mutates_args=[],
        fake_impl=glm5next_mc2_layer_forward_fake,
        dispatch_key="PrivateUse1",
    )

    def glm5next_mc2_final_layer_forward(
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        layer_idx: int,
    ) -> torch.Tensor:
        out_h, _, _, _ = _LAYER_DISPATCHERS[layer_idx](
            positions, hidden_states, residual, post, comb
        )
        return out_h

    def glm5next_mc2_final_layer_forward_fake(
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        layer_idx: int,
    ) -> torch.Tensor:
        return torch.empty_like(hidden_states)

    direct_register_custom_op(
        op_name="glm5next_mc2_final_layer_forward",
        op_func=glm5next_mc2_final_layer_forward,
        mutates_args=[],
        fake_impl=glm5next_mc2_final_layer_forward_fake,
        dispatch_key="PrivateUse1",
    )
    _OPS_REGISTERED = True


def _gather_into(state: torch.Tensor, indices: torch.Tensor, has_state: torch.Tensor, out: torch.Tensor) -> None:
    num_rows = indices.shape[0]
    row_elements = math.prod(state.shape[1:])
    if num_rows == 0 or row_elements == 0:
        return
    block_size = min(triton.next_power_of_2(row_elements), STATE_COPY_BLOCK_BYTES // state.element_size())
    num_blocks = triton.cdiv(row_elements, block_size)
    _gather_initial_states_kernel[(num_blocks, num_rows)](
        state,
        out,
        indices,
        has_state,
        state.stride(0),
        indices.stride(0),
        has_state.stride(0),
        row_elements,
        BLOCK_SIZE=block_size,
    )


def _extract_attrs(layer: Any, world: int, stage: int = 30) -> dict[str, Any]:
    return {
        "hc_mult": int(layer.n),
        "hc_sinkhorn_iters": int(layer.mhc_sinkhorn_iterations),
        "hc_eps": float(layer.hc_eps),
        "norm_eps": float(layer.rms_norm_eps),
        "layer_rms_eps": float(layer.input_layernorm.variance_epsilon),
        "stage_limit": int(stage),
        "conv_slot": 0,
        "lower_bound": float(layer.self_attn.kda_lower_bound),
        "output_norm_eps": float(layer.self_attn.o_norm.eps),
        "ffn_hc_eps": float(layer.hc_eps),
        "ffn_norm_eps": float(layer.rms_norm_eps),
        "ffn_layer_rms_eps": float(layer.post_attention_layernorm.variance_epsilon),
        "mhc_post_mult_value": float(layer.mhc_post_mult_value),
        "router_mode": 1,
        "expert_id": -1,
        "route_ordinal": 0,
        "down_expert_id": -1,
        "ep_world_size": int(world),
    }


def _pack_attrs(attrs: dict[str, Any]) -> tuple[list[int], list[float]]:
    from vllm_ascend.models.glm5next.mega_kernel_abi import FLOAT_ATTR_NAMES, INT_ATTR_NAMES, integer_attribute

    int_attrs = [integer_attribute(name, attrs[name]) for name in INT_ATTR_NAMES]
    float_attrs = [float(attrs[name]) for name in FLOAT_ATTR_NAMES]
    return int_attrs, float_attrs


def _sp_pack_local(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    local_pack: torch.Tensor,
) -> None:
    sp_rows = int(hidden_states.shape[0])
    pack = local_pack.narrow(0, 0, sp_rows)
    pack[:, :4096].copy_(hidden_states.contiguous().view(torch.int16).reshape(sp_rows, 4096))
    pack[:, 4096:20480].copy_(residual.contiguous().view(torch.int16).reshape(sp_rows, 16384))
    pack[:, 20480:20488].copy_(post.contiguous().view(torch.int16).reshape(sp_rows, 8))
    pack[:, 20488:20520].copy_(comb.contiguous().view(torch.int16).reshape(sp_rows, 32))


def _sp_unpack_full(
    full_pack: torch.Tensor,
    rows: int,
    dst_h: torch.Tensor,
    dst_r: torch.Tensor,
    dst_p: torch.Tensor,
    dst_c: torch.Tensor,
) -> None:
    valid = full_pack.narrow(0, 0, rows)
    dst_h.narrow(0, 0, rows).copy_(valid[:, :4096].contiguous().view(torch.bfloat16).reshape(rows, 4096))
    dst_r.narrow(0, 0, rows).copy_(valid[:, 4096:20480].contiguous().view(torch.bfloat16).reshape(rows, 4, 4096))
    dst_p.narrow(0, 0, rows)[:, :4].copy_(valid[:, 20480:20488].contiguous().view(torch.float32).reshape(rows, 4))
    dst_c.narrow(0, 0, rows)[:, :16].copy_(valid[:, 20488:20520].contiguous().view(torch.float32).reshape(rows, 16))


def _sp_slice_exit(
    out_h_full: torch.Tensor,
    out_r_full: torch.Tensor,
    out_p_full: torch.Tensor,
    out_c_full: torch.Tensor,
    rows: int,
    sp_rows: int,
    rank: int,
    world: int,
    res: Any,
    ordinal: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pad_rows = sp_rows * world
    sp_start = rank * sp_rows
    if pad_rows == rows:
        out_p = res.compact_post[ordinal & 1].narrow(0, 0, sp_rows)
        out_c = res.compact_comb[ordinal & 1].narrow(0, 0, sp_rows)
        out_p.reshape(sp_rows, 4).copy_(out_p_full.narrow(0, sp_start, sp_rows)[:, :4])
        out_c.reshape(sp_rows, 16).copy_(out_c_full.narrow(0, sp_start, sp_rows)[:, :16])
        return (
            out_h_full.narrow(0, sp_start, sp_rows),
            out_r_full.narrow(0, sp_start, sp_rows),
            out_p,
            out_c,
        )
    pad_h = res.sp_pad_h.narrow(0, 0, pad_rows)
    pad_r = res.sp_pad_r.narrow(0, 0, pad_rows)
    pad_p = res.sp_pad_p.narrow(0, 0, pad_rows)
    pad_c = res.sp_pad_c.narrow(0, 0, pad_rows)
    pad_h.narrow(0, 0, rows).copy_(out_h_full)
    pad_h.narrow(0, rows, pad_rows - rows).zero_()
    pad_r.narrow(0, 0, rows).copy_(out_r_full)
    pad_r.narrow(0, rows, pad_rows - rows).zero_()
    pad_p.narrow(0, 0, rows).reshape(rows, 4).copy_(out_p_full[:, :4])
    pad_p.narrow(0, rows, pad_rows - rows).zero_()
    pad_c.narrow(0, 0, rows).reshape(rows, 16).copy_(out_c_full[:, :16])
    pad_c.narrow(0, rows, pad_rows - rows).zero_()
    return (
        pad_h.narrow(0, sp_start, sp_rows),
        pad_r.narrow(0, sp_start, sp_rows),
        pad_p.narrow(0, sp_start, sp_rows),
        pad_c.narrow(0, sp_start, sp_rows),
    )


def _sp_slice_final(
    final_hidden: torch.Tensor,
    rows: int,
    sp_rows: int,
    rank: int,
    world: int,
    res: Any,
) -> torch.Tensor:
    pad_rows = sp_rows * world
    sp_start = rank * sp_rows
    if pad_rows == rows:
        return final_hidden.narrow(0, sp_start, sp_rows)
    pad_final = res.sp_pad_final.narrow(0, 0, pad_rows)
    pad_final.narrow(0, 0, rows).copy_(final_hidden)
    pad_final.narrow(0, rows, pad_rows - rows).zero_()
    return pad_final.narrow(0, sp_start, sp_rows)


def _make_contiguous_alias(strided_tensor: torch.Tensor) -> torch.Tensor:
    avail_elems = (
        strided_tensor.untyped_storage().nbytes() // strided_tensor.element_size()
    ) - strided_tensor.storage_offset()
    need_elems = math.prod(int(d) for d in strided_tensor.shape)
    if avail_elems < need_elems:
        raise RuntimeError(
            f"MC2 zero-copy state alias insufficient storage: avail={avail_elems} < need={need_elems} "
            f"shape={tuple(strided_tensor.shape)} stride={tuple(strided_tensor.stride())}"
        )
    alias = torch.empty(0, dtype=strided_tensor.dtype, device=strided_tensor.device)
    alias.set_(strided_tensor.untyped_storage(), strided_tensor.storage_offset(), strided_tensor.shape)
    return alias


class _SharedGraphResources:
    def __init__(
        self,
        heads: int,
        max_rows: int,
        max_reqs: int,
        conv_width: int,
        device: torch.device,
        *,
        world: int = 1,
        is_sp: bool = False,
        zero_copy: bool = False,
    ):
        from vllm_ascend.models.glm5next.mega_kernel_abi import (
            NON_STATUS_OUTPUT_INDICES,
            STATUS_OUTPUT_INDICES,
            aligned_copy,
            aligned_empty,
            stage28_output_specs,
        )

        self.heads = heads
        self.max_rows = max_rows
        self.max_reqs = max_reqs
        self.conv_width = conv_width
        self.device = device
        self.zero_copy = zero_copy
        self.zc_strides: tuple[int, int] | None = None
        self.zc_logged = False
        prov_c_slots = 1 if zero_copy else max_reqs
        prov_r_slots = 1 if zero_copy else max_rows
        self.shared_inputs: dict[str, torch.Tensor] = {
            "x": aligned_empty((max_rows, 4, 4096), torch.bfloat16, device),
            "post_h_out": aligned_empty((max_rows, 4096), torch.bfloat16, device),
            "post_h_post": aligned_empty((max_rows, 128), torch.float32, device),
            "post_h_res": aligned_empty((max_rows, 128), torch.float32, device),
            "state_indices": aligned_empty((max_rows, 2), torch.int32, device),
            "prov_conv": aligned_empty((prov_c_slots, conv_width, heads * 384), torch.bfloat16, device),
            "prov_rec": aligned_empty((prov_r_slots, heads, 128, 128), torch.float32, device),
        }
        specs = stage28_output_specs(heads, max_rows)
        chained_indices = {15, 17, 18, 37}
        bank0 = {idx: aligned_empty(specs[idx][0], specs[idx][1], device) for idx in NON_STATUS_OUTPUT_INDICES}
        bank1 = {
            idx: (aligned_empty(specs[idx][0], specs[idx][1], device) if idx in chained_indices else bank0[idx])
            for idx in NON_STATUS_OUTPUT_INDICES
        }
        self.banks: list[dict[int, torch.Tensor]] = [bank0, bank1]
        self.status_buffers: dict[int, torch.Tensor] = {
            idx: aligned_empty(specs[idx][0], specs[idx][1], device) for idx in STATUS_OUTPUT_INDICES
        }
        self.shared_inputs["post_h_post"].zero_()
        self.shared_inputs["post_h_res"].zero_()
        self.compact_post = [
            torch.empty((max_rows, 4, 1), dtype=torch.float32, device=device),
            torch.empty((max_rows, 4, 1), dtype=torch.float32, device=device),
        ]
        self.compact_comb = [
            torch.empty((max_rows, 4, 4), dtype=torch.float32, device=device),
            torch.empty((max_rows, 4, 4), dtype=torch.float32, device=device),
        ]
        self.resync_buf = torch.empty((max_rows * 20520,), dtype=torch.int16, device=device)
        self.is_sp = is_sp
        self.world = world
        if is_sp:
            pad_max_rows = ((max_rows + world - 1) // world) * world
            self.sp_local_pack = torch.empty((pad_max_rows // world, 20520), dtype=torch.int16, device=device)
            self.sp_full_pack = torch.empty((pad_max_rows, 20520), dtype=torch.int16, device=device)
            self.sp_pad_h = torch.zeros((pad_max_rows, 4096), dtype=torch.bfloat16, device=device)
            self.sp_pad_r = torch.zeros((pad_max_rows, 4, 4096), dtype=torch.bfloat16, device=device)
            self.sp_pad_p = torch.zeros((pad_max_rows, 4, 1), dtype=torch.float32, device=device)
            self.sp_pad_c = torch.zeros((pad_max_rows, 4, 4), dtype=torch.float32, device=device)
            self.sp_pad_final = torch.zeros((pad_max_rows, 4096), dtype=torch.bfloat16, device=device)
        self.step_init_off = torch.empty((max_reqs,), dtype=torch.int32, device=device)
        self.step_safe_conv_i32 = torch.empty((max_reqs,), dtype=torch.int32, device=device)
        self.step_valid_req = torch.empty((max_reqs,), dtype=torch.bool, device=device)
        self.step_safe_rec_i32 = torch.empty((max_rows,), dtype=torch.int32, device=device)
        self.step_gather_rec_mask = torch.empty((max_rows,), dtype=torch.bool, device=device)
        self.last_l0_conv_slots: torch.Tensor | None = None
        self.last_l0_rec_slots: torch.Tensor | None = None
        self.cu_seqlens_by_rows: dict[int, torch.Tensor] = {}
        self.req_arange = torch.arange(max_reqs, dtype=torch.int32, device=device)
        self.row_arange = torch.arange(max_rows, dtype=torch.int32, device=device)
        self.workspace: torch.Tensor | None = None
        self._aligned_copy = aligned_copy

    def get_cu_seqlens(self, rows: int, seq_len: int) -> torch.Tensor:
        cu = self.cu_seqlens_by_rows.get(rows)
        if cu is None:
            cu = self._aligned_copy(torch.arange(0, rows + 1, seq_len, dtype=torch.int32, device=self.device))
            self.cu_seqlens_by_rows[rows] = cu
        return cu

    def outputs_for(self, slot: int, rows: int) -> list[torch.Tensor]:
        bank = self.banks[slot & 1]
        out: list[torch.Tensor] = []
        for idx in range(50):
            t = self.status_buffers[idx] if idx in self.status_buffers else bank[idx]
            out.append(t.narrow(0, 0, rows) if t.ndim >= 1 and t.shape[0] == self.max_rows else t)
        return out


def _make_hccl_pg_options(group_name: str, buf_mb: int) -> Any:
    import torch_npu

    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {"group_name": group_name, "hccl_buffer_size": int(buf_mb)}
    return options


def _new_hccl_group(members: list[int], group_name: str, buf_mb: int, use_pg_opts: bool) -> Any:
    if use_pg_opts:
        return dist.new_group(
            ranks=members,
            backend="hccl",
            pg_options=_make_hccl_pg_options(group_name, buf_mb),
        )
    prev = os.environ.get("HCCL_BUFFSIZE")
    os.environ["HCCL_BUFFSIZE"] = str(int(buf_mb))
    try:
        return dist.new_group(ranks=members, backend="hccl")
    finally:
        if prev is None:
            os.environ.pop("HCCL_BUFFSIZE", None)
        else:
            os.environ["HCCL_BUFFSIZE"] = prev


def patch_bootstrap_module(mod: Any) -> None:
    if getattr(mod, "_mc2_mtpgraph_patched", False):
        return
    mod._mc2_mtpgraph_patched = True

    def overlay_install_runner_hooks(runner_cls: Any):
        return None

    def overlay_uninstall_runner_hooks():
        return None

    def overlay_bootstrap(runner: Any, config_path: str):
        from vllm.distributed.parallel_state import get_ep_group, get_pp_group, get_tp_group
        from vllm_ascend.models.glm5next.mega_kernel_abi import MC2_INPUT_NAMES, aligned_copy, check_abi_tensor
        from vllm_ascend.models.glm5next.mega_kernel_collectives import (
            HcclDomainInspector,
            admission_control,
            digest_agreement,
        )
        from vllm_ascend.models.glm5next.mega_kernel_weights import _reuse_or_align_weights, map_static_weights

        if not dist.is_initialized():
            raise RuntimeError("distributed must be initialized before MC2 MTP+Graph bootstrap")
        world, rank = dist.get_world_size(), dist.get_rank()
        members = list(range(world))
        device = torch.device("npu", torch.npu.current_device())

        cfg_raw = Path(config_path).read_bytes()
        cfg = json.loads(cfg_raw)
        if (
            get_pp_group().world_size != 1
            or dist.get_process_group_ranks(get_tp_group().device_group) != members
            or dist.get_process_group_ranks(get_ep_group().device_group) != members
        ):
            raise ValueError("MC2 MTP+Graph requires PP1 and full-world ordered TP=EP")

        spec_cfg = getattr(runner.vllm_config, "speculative_config", None)
        num_spec = int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0)
        if num_spec <= 0:
            raise ValueError("MC2 MTP+Graph overlay requires speculative decoding (MTP)")
        seq_len = num_spec + 1
        max_num_seqs = int(getattr(runner.vllm_config.scheduler_config, "max_num_seqs", 64))
        max_rows = max(int(cfg.get("max_rows_per_source", max_num_seqs * seq_len)), max_num_seqs * seq_len)
        max_reqs = max_rows // seq_len
        conv_width_init = 3 + num_spec
        min_rows = int(os.environ.get("MC2_MTPGRAPH_MIN_ROWS", "36"))

        layers = mod._layer_list(runner.model)
        ids = [layer.layer_idx for layer in layers]

        sp_flags = [bool(getattr(layer, "is_sequence_parallel", False)) for layer in layers]
        if len(set(sp_flags)) != 1:
            raise ValueError(f"inconsistent is_sequence_parallel across fused layers: {sp_flags}")
        is_sp = sp_flags[0]

        tp_buf_mb = int(os.environ.get("MC2_TP_HCCL_BUFFSIZE", "32"))
        ep_buf_mb = int(os.environ.get("MC2_EP_HCCL_BUFFSIZE", "128"))
        use_pg_opts = os.environ.get("MC2_HCCL_USE_PG_OPTIONS", "1") == "1"

        control = dist.new_group(ranks=members, backend="gloo")
        tp = _new_hccl_group(members, "mc2_aiv_tp", tp_buf_mb, use_pg_opts)
        ep = _new_hccl_group(members, "mc2_aiv_ep", ep_buf_mb, use_pg_opts)
        digest_agreement(cfg_raw, torch.device("cpu"), control, "MC2 MTP+Graph config")

        tp_name, ep_name = HcclDomainInspector().inspect((tp, ep), device, rank, world)
        for group, count in ((tp, world), (ep, world)):
            ping = torch.ones(16, dtype=torch.float32, device=device)
            dist.all_reduce(ping, group=group)
            if not bool(torch.all(ping == count).item()):
                raise ValueError("HCCL domain warmup mismatch")
        digest_agreement(json.dumps(tp_name).encode("utf-8"), device, tp, "MC2 TP domain name")
        digest_agreement(json.dumps(ep_name).encode("utf-8"), device, ep, "MC2 EP domain name")
        torch.npu.synchronize(device)

        mm = importlib.import_module("cann_ops_transformer_custom.ops.attention.mega_kernel_mc2")
        tp_alg = cfg.get("tp_algorithm", "AllReduce=level0:fullmesh")
        ep_alg = cfg.get("ep_algorithm", "AlltoAll=level0:fullmesh;level1:pairwise")
        prop_rounds = admission_control(1, world, True)
        groups = (tp_name, ep_name, tp_alg, ep_alg, rank, prop_rounds)

        heads = int(layers[0].self_attn.local_num_heads)
        zero_copy = os.environ.get("MC2_ZERO_COPY_STATE", "0") == "1"
        res = _SharedGraphResources(
            heads=heads,
            max_rows=max_rows,
            max_reqs=max_reqs,
            conv_width=conv_width_init,
            device=device,
            world=world,
            is_sp=is_sp,
            zero_copy=zero_copy,
        )

        layer_meta: dict[int, dict[str, Any]] = {}
        for ordinal, layer in enumerate(layers):
            orig_sp = getattr(layer, "is_sequence_parallel", False)
            try:
                if orig_sp:
                    layer.is_sequence_parallel = False
                weights = map_static_weights(
                    layer,
                    ep_rank=rank,
                    ep_world=world,
                    allow_nz=cfg.get("allow_nz") is True,
                    expert_postprocessed=True,
                )
            finally:
                if orig_sp:
                    layer.is_sequence_parallel = orig_sp
            weights = _reuse_or_align_weights(weights, device, check_abi_tensor, aligned_copy)
            attrs = _extract_attrs(layer, world, stage=30)
            int_attrs, float_attrs = _pack_attrs(attrs)
            layer_meta[layer.layer_idx] = {
                "ordinal": ordinal,
                "weights": weights,
                "int_attrs": int_attrs,
                "float_attrs": float_attrs,
                "handles": {},
            }

        shared_widths = [int(layer_meta[l.layer_idx]["weights"]["expert_down_weight"].shape[1]) for l in layers]
        if len(set(shared_widths)) != 1:
            raise ValueError(f"inconsistent shared expert width across fused layers: {shared_widths}")
        shared_width = shared_widths[0]
        disable_tp_flags = [
            bool(getattr(getattr(getattr(l.mlp, "shared_experts", None), "down_proj", None), "disable_tp", False))
            for l in layers
        ]
        rep_attr_flags = [
            bool(getattr(getattr(l.mlp, "shared_experts", None), "weights_replicated", False))
            for l in layers
        ]
        replicated_shared = (world > 1) and (shared_width == 2048) and (
            any(disable_tp_flags) or any(rep_attr_flags) or is_sp
        )
        os.environ["MEGAKERNEL_REPLICATED_SHARED"] = "1" if replicated_shared else "0"

        l0 = layers[0]
        l0_meta = layer_meta[l0.layer_idx]
        l0_inputs = _build_input_list(
            MC2_INPUT_NAMES, l0_meta["weights"], res, max_rows, max_reqs, seq_len, ordinal=0, is_group_entry=True
        )
        l0_outputs = res.outputs_for(0, max_rows)
        ws_bytes = mm.mega_kernel_mc2_workspace_size(
            l0_inputs, l0_outputs, l0_meta["int_attrs"], l0_meta["float_attrs"], *groups
        )
        res.workspace = torch.empty((max(int(ws_bytes), 1),), dtype=torch.uint8, device=device)

        stats = {
            "layers": len(layers),
            "warmup_hits": 0,
            "graph_captures": 0,
            "fallback_nondecode": 0,
            "fallback_small_batch": 0,
            "logged_sample": False,
            "verified_step_idx_sharing": False,
        }
        runner._mc2_mtpgraph_state = {
            "res": res,
            "layer_meta": layer_meta,
            "stats": stats,
            "groups": groups,
            "control": control,
            "tp": tp,
            "ep": ep,
        }

        _ensure_custom_ops_registered()

        fused_ids = set(ids)
        tp_src = dist.get_global_rank(tp, 0)
        for layer in layers:
            is_group_entry = (layer.layer_idx - 1) not in fused_ids
            next_is_fused = (layer.layer_idx + 1) in fused_ids
            _install_layer_adapter(
                layer,
                layer_meta[layer.layer_idx],
                res,
                groups,
                mm,
                seq_len,
                max_rows,
                min_rows,
                rank,
                world,
                stats,
                is_group_entry=is_group_entry,
                next_is_fused=next_is_fused,
                is_sp=is_sp,
                tp_group=tp,
                tp_src=tp_src,
            )

        orig_capture = runner.capture_model

        def wrapped_capture_model(*args, **kwargs):
            ret = orig_capture(*args, **kwargs)
            if rank == 0:
                buckets = sorted(layer_meta[layers[0].layer_idx]["handles"].keys())
                st_vals = {k: int(v.abs().max().item()) for k, v in res.status_buffers.items()}
                logger.warning(
                    "MC2 MTP+Graph capture summary: layers=%d min_rows=%d is_sp=%s replicated_shared=%s shared_width=%d "
                    "buckets=%s ws_mb=%.1f captures=%d warmups=%d small_batch=%d nondecode=%d status=%s",
                    len(layers),
                    min_rows,
                    is_sp,
                    replicated_shared,
                    shared_width,
                    buckets,
                    res.workspace.numel() / (1024 * 1024),
                    stats["graph_captures"],
                    stats["warmup_hits"],
                    stats["fallback_small_batch"],
                    stats["fallback_nondecode"],
                    st_vals,
                )
            return ret

        runner.capture_model = wrapped_capture_model
        if rank == 0:
            logger.warning(
                "MC2 MTP+Graph overlay initialized: layers=%d heads=%d seq_len=%d conv_width=%d "
                "max_rows=%d min_rows=%d is_sp=%s replicated_shared=%s shared_width=%d ws_mb=%.1f "
                "tp_buf_mb=%d ep_buf_mb=%d use_pg_opts=%s",
                len(layers),
                heads,
                seq_len,
                conv_width_init,
                max_rows,
                min_rows,
                is_sp,
                replicated_shared,
                shared_width,
                res.workspace.numel() / (1024 * 1024),
                tp_buf_mb,
                ep_buf_mb,
                use_pg_opts,
            )
        torch.npu.synchronize(device)
        return ids

    mod.install_runner_hooks = overlay_install_runner_hooks
    mod.uninstall_runner_hooks = overlay_uninstall_runner_hooks
    mod.bootstrap = overlay_bootstrap


def _build_input_list(
    mc2_input_names: tuple[str, ...],
    static_weights: dict[str, Any],
    res: _SharedGraphResources,
    rows: int,
    num_reqs: int,
    seq_len: int,
    *,
    ordinal: int,
    is_group_entry: bool,
    conv_state_override: torch.Tensor | None = None,
    recurrent_state_override: torch.Tensor | None = None,
) -> list[Any]:
    d: dict[str, Any] = {name: None for name in mc2_input_names}
    d.update(static_weights)
    if is_group_entry:
        x_t = res.shared_inputs["x"].narrow(0, 0, rows)
        h_out_t = res.shared_inputs["post_h_out"].narrow(0, 0, rows)
        h_post_t = res.shared_inputs["post_h_post"].narrow(0, 0, rows)
        h_res_t = res.shared_inputs["post_h_res"].narrow(0, 0, rows)
    else:
        prev_bank = res.banks[(ordinal - 1) & 1]
        x_t = prev_bank[15].narrow(0, 0, rows).view(rows, 4, 4096)
        h_out_t = prev_bank[37].narrow(0, 0, rows)
        h_post_t = prev_bank[17].narrow(0, 0, rows)
        h_res_t = prev_bank[18].narrow(0, 0, rows)

    conv_in = (
        conv_state_override
        if conv_state_override is not None
        else (res.shared_inputs["prov_conv"] if res.zero_copy else res.shared_inputs["prov_conv"].narrow(0, 0, num_reqs))
    )
    rec_in = (
        recurrent_state_override
        if recurrent_state_override is not None
        else (res.shared_inputs["prov_rec"] if res.zero_copy else res.shared_inputs["prov_rec"].narrow(0, 0, rows))
    )
    d.update(
        x=x_t,
        post_h_out=h_out_t,
        post_h_post=h_post_t,
        post_h_res=h_res_t,
        state_indices=res.shared_inputs["state_indices"].narrow(0, 0, rows),
        cu_seqlens=res.get_cu_seqlens(rows, seq_len),
        conv_state=conv_in,
        recurrent_state=rec_in,
    )
    return [d[name] for name in mc2_input_names]


def _install_layer_adapter(
    layer: Any,
    lmeta: dict[str, Any],
    res: _SharedGraphResources,
    groups: tuple[Any, ...],
    mm: Any,
    seq_len: int,
    max_rows: int,
    min_rows: int,
    rank: int,
    world: int,
    stats: dict[str, Any],
    *,
    is_group_entry: bool,
    next_is_fused: bool,
    is_sp: bool,
    tp_group: Any,
    tp_src: int,
) -> None:
    from vllm.forward_context import get_forward_context
    from vllm_ascend.models.glm5next.mega_kernel_abi import MC2_INPUT_NAMES
    from vllm_ascend.models.glm5next.ops.mhc_ops import hc_contract

    original = layer.forward
    ordinal = lmeta["ordinal"]
    handles = lmeta["handles"]
    layer_idx = int(layer.layer_idx)
    is_final_layer = (layer_idx == layer.num_hidden_layers - 1)
    xray_layer = int(os.environ.get("MC2_DEBUG_COMPARE_LAYER", "-1"))

    def _run_layer_impl(
        positions: Any,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        post: torch.Tensor | None,
        comb: torch.Tensor | None,
        *,
        skip_xray: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        fc = get_forward_context()
        attn_meta_map = getattr(fc, "attn_metadata", None)
        metadata = attn_meta_map.get(layer.self_attn.prefix) if isinstance(attn_meta_map, dict) else None
        if (
            metadata is None
            or residual is None
            or post is None
            or comb is None
            or getattr(metadata, "pcp_context", None) is not None
            or getattr(metadata, "num_prefills", -1) != 0
            or getattr(metadata, "num_decodes", -1) != 0
            or getattr(metadata, "num_spec_decodes", 0) <= 0
            or getattr(metadata, "spec_state_indices_tensor", None) is None
            or getattr(metadata, "spec_decode_metadata", None) is None
        ):
            stats["fallback_nondecode"] += 1
            return original(positions, hidden_states, residual, post, comb)

        rows = int(positions.shape[0])
        sp_rows = int(hidden_states.shape[0])
        if 0 < rows < min_rows:
            stats["fallback_small_batch"] += 1
            return original(positions, hidden_states, residual, post, comb)

        if rows <= 0 or rows > max_rows or rows % seq_len != 0:
            stats["fallback_nondecode"] += 1
            return original(positions, hidden_states, residual, post, comb)

        if is_sp and (sp_rows <= 0 or sp_rows * world < rows or sp_rows * world - rows >= world):
            stats["fallback_nondecode"] += 1
            return original(positions, hidden_states, residual, post, comb)

        capturing = torch.npu.is_current_stream_capturing()
        uniform_len = getattr(metadata, "uniform_spec_sequence_length", None)
        if not capturing and uniform_len is not None and uniform_len != seq_len:
            stats["fallback_nondecode"] += 1
            return original(positions, hidden_states, residual, post, comb)

        conv_state, recurrent_state = layer.self_attn.kv_cache[0], layer.self_attn.kv_cache[1]
        conv_width = int(conv_state.shape[1])
        if conv_width != res.conv_width:
            stats["fallback_nondecode"] += 1
            return original(positions, hidden_states, residual, post, comb)

        conv_meta = metadata.spec_decode_metadata.spec_causal_conv1d
        num_reqs = rows // seq_len

        conv_alias = None
        rec_alias = None
        if res.zero_copy:
            zc_cache = lmeta.get("zc_cache")
            conv_ptr = int(conv_state.data_ptr())
            rec_ptr = int(recurrent_state.data_ptr())
            if zc_cache is None:
                conv_stride0 = int(conv_state.stride(0))
                rec_stride0 = int(recurrent_state.stride(0))
                if res.zc_strides is None:
                    res.zc_strides = (conv_stride0, rec_stride0)
                elif res.zc_strides != (conv_stride0, rec_stride0):
                    raise RuntimeError(
                        f"MC2 zero-copy inconsistent strides at layer={layer_idx}: "
                        f"got {(conv_stride0, rec_stride0)} vs expected {res.zc_strides}"
                    )
                conv_alias = _make_contiguous_alias(conv_state)
                rec_alias = _make_contiguous_alias(recurrent_state)
                lmeta["zc_cache"] = (conv_alias, rec_alias, conv_ptr, rec_ptr, conv_stride0, rec_stride0)
                if rank == 0 and not res.zc_logged:
                    res.zc_logged = True
                    logger.warning(
                        "MC2 MTP+Graph ZERO_COPY_STATE enabled: conv_shape=%s stride0=%d rec_shape=%s stride0=%d skip_dcache=%s",
                        tuple(conv_state.shape),
                        conv_stride0,
                        tuple(recurrent_state.shape),
                        rec_stride0,
                        os.environ.get("MEGAKERNEL_SKIP_ENTRY_DCACHE", "0"),
                    )
            else:
                conv_alias, rec_alias, cached_cptr, cached_rptr, conv_stride0, rec_stride0 = zc_cache
                if not capturing and (conv_ptr != cached_cptr or rec_ptr != cached_rptr):
                    raise RuntimeError(
                        f"MC2 zero-copy kv_cache pointer changed at layer={layer_idx}"
                    )

        handle = handles.get(rows)
        if handle is None:
            if capturing:
                raise RuntimeError(
                    f"MC2 MTP+Graph handle for layer={layer_idx} rows={rows} was not prepared before capture"
                )
            if res.zero_copy:
                os.environ["MEGAKERNEL_CONV_SLOT_STRIDE"] = str(res.zc_strides[0])
                os.environ["MEGAKERNEL_REC_SLOT_STRIDE"] = str(res.zc_strides[1])
            else:
                os.environ.pop("MEGAKERNEL_CONV_SLOT_STRIDE", None)
                os.environ.pop("MEGAKERNEL_REC_SLOT_STRIDE", None)
            inputs = _build_input_list(
                MC2_INPUT_NAMES,
                lmeta["weights"],
                res,
                rows,
                num_reqs,
                seq_len,
                ordinal=ordinal,
                is_group_entry=is_group_entry,
                conv_state_override=conv_alias,
                recurrent_state_override=rec_alias,
            )
            outputs = res.outputs_for(ordinal, rows)
            handle = mm.prepare_mega_kernel_mc2(
                inputs,
                outputs,
                lmeta["int_attrs"],
                lmeta["float_attrs"],
                *groups,
                res.workspace,
            )
            handles[rows] = handle

        conv_slots = conv_meta.cache_indices[:num_reqs]
        if conv_slots.ndim == 2:
            conv_slots = conv_slots[:, 0]
        rec_slots = metadata.spec_state_indices_tensor[:num_reqs, :seq_len]
        if conv_slots.shape[0] != num_reqs or rec_slots.shape[0] != num_reqs:
            stats["fallback_nondecode"] += 1
            return original(positions, hidden_states, residual, post, comb)

        if rank == 0 and not stats["logged_sample"] and not capturing:
            stats["logged_sample"] = True
            cidx = conv_slots[: min(8, num_reqs)].detach().cpu().tolist()
            nat_s = conv_meta.num_accepted_tokens[: min(8, num_reqs)].detach().cpu().tolist()
            sidx = rec_slots[: min(4, num_reqs), :seq_len].detach().cpu().tolist()
            logger.warning(
                "MC2 MTP+Graph sample warmup: rows=%d conv=%s%s rec=%s%s conv_idx=%s nat=%s spec_rec=%s",
                rows,
                tuple(conv_state.shape),
                tuple(conv_state.stride()),
                tuple(recurrent_state.shape),
                tuple(recurrent_state.stride()),
                cidx,
                nat_s,
                sidx,
            )

        if ordinal == 0:
            nat = conv_meta.num_accepted_tokens[:num_reqs].to(torch.int32)
            init_off = (nat - 1).clamp(0, conv_width - 3)
            res.step_init_off.narrow(0, 0, num_reqs).copy_(init_off)
        else:
            init_off = res.step_init_off.narrow(0, 0, num_reqs)
        valid_req = (conv_slots > 0) & (rec_slots[:, 0] > 0)
        safe_conv_i32 = torch.where(valid_req, conv_slots, 0).to(torch.int32)
        valid_rec_mask = valid_req.unsqueeze(1) & (rec_slots > 0)
        safe_rec_i32 = torch.where(valid_rec_mask, rec_slots, 0).reshape(rows).to(torch.int32)

        idx_buf = res.shared_inputs["state_indices"].narrow(0, 0, rows)
        if res.zero_copy:
            packed_c = torch.where(valid_req, safe_conv_i32 * 16 + init_off, -1)
            idx_buf[:, 0].copy_(packed_c.unsqueeze(1).expand(num_reqs, seq_len).reshape(rows))
            rec_idx = torch.where(valid_rec_mask, safe_rec_i32.view(num_reqs, seq_len), -1).reshape(rows)
            idx_buf[:, 1].copy_(rec_idx)
        else:
            gather_rec_mask = (
                valid_rec_mask & (res.row_arange[:seq_len].view(1, seq_len) == init_off.unsqueeze(1))
            ).reshape(rows)
            local_conv = res.req_arange[:num_reqs]
            packed_c = torch.where(valid_req, local_conv * 16 + init_off, -1)
            idx_buf[:, 0].copy_(packed_c.unsqueeze(1).expand(num_reqs, seq_len).reshape(rows))
            local_rec = res.row_arange[:rows].view(num_reqs, seq_len)
            idx_buf[:, 1].copy_(torch.where(valid_req.unsqueeze(1), local_rec, -1).reshape(rows))

        if not res.zero_copy:
            prov_conv = res.shared_inputs["prov_conv"].narrow(0, 0, num_reqs)
            prov_rec = res.shared_inputs["prov_rec"].narrow(0, 0, rows)
            _gather_into(conv_state, safe_conv_i32, valid_req, prov_conv)
            _gather_into(recurrent_state, safe_rec_i32, gather_rec_mask, prov_rec)

        if not skip_xray and xray_layer == layer_idx and not capturing and not stats.get("debug_compared"):
            stats["debug_compared"] = True
            bak_h = hidden_states.detach().clone()
            bak_r = residual.detach().clone()
            bak_p = post.detach().clone()
            bak_c = comb.detach().clone()
            bak_conv = conv_state.detach().clone()
            bak_rec = recurrent_state.detach().clone()

            ref_h, ref_r, ref_p, ref_c = original(positions, bak_h, bak_r, bak_p, bak_c)
            ref_conv = conv_state.detach().clone()
            ref_rec = recurrent_state.detach().clone()

            conv_state.copy_(bak_conv)
            recurrent_state.copy_(bak_rec)
            torch.npu.synchronize(res.device)

            mc2_h, mc2_r, mc2_p, mc2_c = _run_layer_impl(
                positions, hidden_states, residual, post, comb, skip_xray=True
            )
            torch.npu.synchronize(res.device)

            def _diff(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
                af, bf = a.float(), b.float()
                d = (af - bf).abs().max().item()
                denom = float(bf.norm().item()) + 1e-8
                rel = float((af - bf).norm().item()) / denom
                return float(d), rel

            dh, rh = _diff(mc2_h, ref_h)
            dr, rr = _diff(mc2_r, ref_r)
            dc, _ = _diff(conv_state, ref_conv)
            drec, _ = _diff(recurrent_state, ref_rec)
            st_vals = {k: int(v.abs().max().item()) for k, v in res.status_buffers.items()}
            out_b = res.outputs_for(ordinal, rows)
            def _s(t: torch.Tensor) -> str:
                tf = t.float()
                return f"max={tf.abs().max().item():.3g},mean={tf.abs().mean().item():.3g}"
            if rank in (0, 1):
                logger.warning(
                    "MC2_XRAY rank=%d layer=%d rows=%d sp_rows=%d is_sp=%s rep_shared=%s status=%s | "
                    "dh=%.4f(rel=%.4f) dr=%.4f(rel=%.4f) dconv=%.4f drec=%.4f | "
                    "y=[%s] proj=[%s] convY=[%s] attn=[%s] gated=[%s] oPart=[%s] ffnRes=[%s] out37=[%s] ref_h=[%s]",
                    rank, layer_idx, rows, sp_rows, is_sp,
                    os.environ.get("MEGAKERNEL_REPLICATED_SHARED", "0"),
                    st_vals, dh, rh, dr, rr, dc, drec,
                    _s(out_b[0]), _s(out_b[5]), _s(out_b[6]), _s(out_b[7]),
                    _s(out_b[11]), _s(out_b[12]), _s(out_b[15]), _s(out_b[37]), _s(ref_h),
                )
            return mc2_h, mc2_r, mc2_p, mc2_c

        if is_group_entry:
            if is_sp:
                pad_rows = sp_rows * world
                local_pack = res.sp_local_pack.narrow(0, 0, sp_rows)
                full_pack = res.sp_full_pack.narrow(0, 0, pad_rows)
                _sp_pack_local(hidden_states, residual, post, comb, local_pack)
                dist.all_gather_into_tensor(full_pack, local_pack, group=tp_group)
                _sp_unpack_full(
                    full_pack,
                    rows,
                    res.shared_inputs["post_h_out"],
                    res.shared_inputs["x"],
                    res.shared_inputs["post_h_post"],
                    res.shared_inputs["post_h_res"],
                )
            else:
                # Bitwise re-replicate group-entry activations from TP rank 0 (100% graph-capturable)
                n_h = rows * 4096
                n_r = rows * 16384
                n_p = rows * 8
                n_c = rows * 32
                flat = res.resync_buf.narrow(0, 0, n_h + n_r + n_p + n_c)
                flat[:n_h].copy_(hidden_states.contiguous().view(torch.int16).reshape(n_h))
                flat[n_h : n_h + n_r].copy_(residual.contiguous().view(torch.int16).reshape(n_r))
                flat[n_h + n_r : n_h + n_r + n_p].copy_(post.contiguous().view(torch.int16).reshape(n_p))
                flat[n_h + n_r + n_p :].copy_(comb.contiguous().view(torch.int16).reshape(n_c))
                dist.broadcast(flat, src=tp_src, group=tp_group)
                res.shared_inputs["post_h_out"].narrow(0, 0, rows).copy_(
                    flat[:n_h].view(torch.bfloat16).reshape(rows, 4096)
                )
                res.shared_inputs["x"].narrow(0, 0, rows).copy_(
                    flat[n_h : n_h + n_r].view(torch.bfloat16).reshape(rows, 4, 4096)
                )
                res.shared_inputs["post_h_post"].narrow(0, 0, rows)[:, :4].copy_(
                    flat[n_h + n_r : n_h + n_r + n_p].view(torch.float32).reshape(rows, 4)
                )
                res.shared_inputs["post_h_res"].narrow(0, 0, rows)[:, :16].copy_(
                    flat[n_h + n_r + n_p :].view(torch.float32).reshape(rows, 16)
                )

        out = handle.run_on_current_stream()

        if not res.zero_copy:
            scatter_states(conv_state, prov_conv, safe_conv_i32)
            scatter_states(recurrent_state, prov_rec, safe_rec_i32)

        if capturing:
            stats["graph_captures"] += 1
        else:
            stats["warmup_hits"] += 1

        if is_final_layer:
            out_post = res.compact_post[ordinal & 1].narrow(0, 0, rows)
            out_comb = res.compact_comb[ordinal & 1].narrow(0, 0, rows)
            out_post.reshape(rows, 4).copy_(out[17][:, :4])
            out_comb.reshape(rows, 16).copy_(out[18][:, :16])
            final_hidden = hc_contract(
                layer.hc_post(out[37], out[15].view(rows, 4, 4096), out_post, out_comb),
                layer.n,
            )
            if is_sp:
                final_hidden = _sp_slice_final(final_hidden, rows, sp_rows, rank, world, res)
            return final_hidden, None, None, None

        if next_is_fused:
            if is_sp:
                if sp_rows * world == rows:
                    sp_start = rank * sp_rows
                    return (
                        out[37].narrow(0, sp_start, sp_rows),
                        out[15].view(rows, 4, 4096).narrow(0, sp_start, sp_rows),
                        res.compact_post[ordinal & 1].narrow(0, 0, sp_rows),
                        res.compact_comb[ordinal & 1].narrow(0, 0, sp_rows),
                    )
                return _sp_slice_exit(
                    out[37],
                    out[15].view(rows, 4, 4096),
                    out[17],
                    out[18],
                    rows,
                    sp_rows,
                    rank,
                    world,
                    res,
                    ordinal,
                )
            return (
                out[37],
                out[15].view(rows, 4, 4096),
                out[17][:, :4].unsqueeze(-1),
                out[18][:, :16].view(rows, 4, 4),
            )

        if is_sp:
            return _sp_slice_exit(
                out[37],
                out[15].view(rows, 4, 4096),
                out[17],
                out[18],
                rows,
                sp_rows,
                rank,
                world,
                res,
                ordinal,
            )

        out_post = res.compact_post[ordinal & 1].narrow(0, 0, rows)
        out_comb = res.compact_comb[ordinal & 1].narrow(0, 0, rows)
        out_post.reshape(rows, 4).copy_(out[17][:, :4])
        out_comb.reshape(rows, 16).copy_(out[18][:, :16])
        return out[37], out[15].view(rows, 4, 4096), out_post, out_comb

    _LAYER_DISPATCHERS[layer_idx] = _run_layer_impl

    if is_final_layer:
        def forward_mtp_graph(
            positions: Any,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None = None,
            post: torch.Tensor | None = None,
            comb: torch.Tensor | None = None,
        ):
            if residual is None or post is None or comb is None:
                stats["fallback_nondecode"] += 1
                return original(positions, hidden_states, residual, post, comb)
            out_h = torch.ops.vllm.glm5next_mc2_final_layer_forward(
                positions, hidden_states, residual, post, comb, layer_idx
            )
            return out_h, None, None, None
    else:
        def forward_mtp_graph(
            positions: Any,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None = None,
            post: torch.Tensor | None = None,
            comb: torch.Tensor | None = None,
        ):
            if residual is None or post is None or comb is None:
                stats["fallback_nondecode"] += 1
                return original(positions, hidden_states, residual, post, comb)
            out_h, out_r, out_p, out_c = torch.ops.vllm.glm5next_mc2_layer_forward(
                positions, hidden_states, residual, post, comb, layer_idx
            )
            return out_h, out_r, out_p, out_c

    layer.forward = forward_mtp_graph
