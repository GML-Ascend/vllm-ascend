import os
import sys
import numpy as np
import torch
import torch_npu

ACL_FORMAT_FRACTAL_NZ = 29


def _pack_int4_to_int8(weight: torch.Tensor) -> torch.Tensor:
    shape = weight.shape
    w = weight.reshape(-1, 2)
    w0 = w[:, :1]
    w1 = w[:, 1:]
    w_packed = torch.bitwise_or(torch.bitwise_left_shift(w1, 4), w0 & 0b00001111)
    return w_packed.reshape(shape[:-1] + (shape[-1] // 2,)).clone()


def _scale_f32_to_int64(scale_1d_or_2d: torch.Tensor) -> torch.Tensor:
    return scale_1d_or_2d.detach().float().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF


def _convert_expert_tensor(w_i8: torch.Tensor, scale: torch.Tensor):
    # w_i8: [N, K] int8, scale: [N, 1] or [N]
    if scale.ndim == 1:
        scale = scale.unsqueeze(-1)
    w_f32 = w_i8.float() * scale.float()
    s4 = (w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0).float()
    w_q4 = (w_f32 / s4).round().clamp(-8, 7).to(torch.int8)
    w_t = w_q4.transpose(0, 1).contiguous()  # [K, N]
    s_t = s4.transpose(0, 1).contiguous()    # [1, N]
    bias = (8.0 * (w_t.float() * s_t).sum(dim=0)).contiguous()  # [N] fp32
    s_u64 = _scale_f32_to_int64(s_t.reshape(-1))  # [N] int64
    w_nz = torch_npu.npu_format_cast(_pack_int4_to_int8(w_t), ACL_FORMAT_FRACTAL_NZ)
    return w_nz, s_u64, bias


def patch_w8a8_dynamic(mod) -> None:
    if os.environ.get("GLM5_MOE_W4A8", "0") == "0":
        return
    cls = getattr(mod, "AscendW8A8DynamicFusedMoEMethod", None)
    if cls is None or getattr(cls, "_w4a8_patched", False):
        return

    from vllm.config import get_current_vllm_config
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
    from vllm_ascend.quantization.methods.base import QuantType

    orig_process = cls.process_weights_after_loading
    orig_get_fused = cls.get_fused_mc2_weights
    orig_get_mlp = cls._get_mlp_weights
    orig_apply_gmm1_act = cls.apply_gmm1_act_quant
    orig_apply_gmm1 = cls.apply_gmm1
    orig_apply_gmm2 = cls.apply_gmm2
    orig_get_eplb = getattr(cls, "get_eplb_weight_views", None)

    _logged = [False]
    _layer_cnt = [0]

    def _maybe_convert_group_list(mlp_compute_input: MoEMlpComputeInput):
        group_list = mlp_compute_input.group_list
        group_list_type = mlp_compute_input.group_list_type
        if group_list_type == 0:
            group_list = torch.cat([group_list[:1], torch.diff(group_list, dim=0)])
            group_list_type = 1
        return group_list, group_list_type

    def patched_process(self, layer):
        w13 = getattr(layer, "w13_weight", None)
        w2 = getattr(layer, "w2_weight", None)
        if (
            w13 is None
            or w2 is None
            or w13.dtype != torch.int8
            or getattr(self, "quant_type", None) != QuantType.W8A8
        ):
            return orig_process(self, layer)

        w13_s = layer.w13_weight_scale
        w2_s = layer.w2_weight_scale
        E = w13.shape[0]
        w13_w_list, w13_s_list, w13_b_list = [], [], []
        w2_w_list, w2_s_list, w2_b_list = [], [], []
        for e in range(E):
            wnz, su64, b = _convert_expert_tensor(w13.data[e], w13_s.data[e])
            w13_w_list.append(wnz)
            w13_s_list.append(su64)
            w13_b_list.append(b)
            w2nz, s2u64, b2 = _convert_expert_tensor(w2.data[e], w2_s.data[e])
            w2_w_list.append(w2nz)
            w2_s_list.append(s2u64)
            w2_b_list.append(b2)

        layer.cann_mega_moe_w13_weight_list = w13_w_list
        layer.cann_mega_moe_w2_weight_list = w2_w_list
        layer.cann_mega_moe_w13_weight_scale_list = w13_s_list
        layer.cann_mega_moe_w2_weight_scale_list = w2_s_list
        layer.cann_mega_moe_w13_scale_bias_list = w13_b_list
        layer.cann_mega_moe_w2_scale_bias_list = w2_b_list
        if getattr(self, "use_expert_weight_list", False):
            layer.w13_weight_list = w13_w_list
            layer.w2_weight_list = w2_w_list
            layer.w13_weight_scale_list = w13_s_list
            layer.w2_weight_scale_list = w2_s_list
            layer.w13_scale_bias_list = w13_b_list
            layer.w2_scale_bias_list = w2_b_list
        layer._online_w4a8 = True

        for attr in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_weight_offset",
            "w2_weight_offset",
            "w13_weight_scale_fp32",
        ):
            if hasattr(layer, attr):
                delattr(layer, attr)
        _layer_cnt[0] += 1
        if _layer_cnt[0] % 8 == 0:
            torch.npu.empty_cache()

        self.quant_type = QuantType.W4A8
        self.is_per_channel_weight = True
        if not _logged[0]:
            _logged[0] = True
            print(
                f"[moe_w4a8_overlay] converted routed experts online W8A8->W4A8_NZ (E={E})",
                file=sys.stderr,
                flush=True,
            )

    def patched_get_fused(self, layer):
        if not getattr(layer, "_online_w4a8", False):
            return orig_get_fused(self, layer)
        use_mega_moe = _EXTRA_CTX.use_mega_moe
        shared_fusion = getattr(layer, "ascend_megamoe_shared_fusion", None) if use_mega_moe else None
        shared = shared_fusion.weights if shared_fusion is not None else None
        return MoEWeights(
            w1=layer.cann_mega_moe_w13_weight_list,
            w2=layer.cann_mega_moe_w2_weight_list,
            w1_scale=layer.cann_mega_moe_w13_weight_scale_list,
            w2_scale=layer.cann_mega_moe_w2_weight_scale_list,
            w1_scale_bias=layer.cann_mega_moe_w13_scale_bias_list,
            w2_scale_bias=layer.cann_mega_moe_w2_scale_bias_list,
            shared_w1=shared.w1 if shared is not None else None,
            shared_w2=shared.w2 if shared is not None else None,
            shared_w1_scale=shared.w1_scale if shared is not None else None,
            shared_w2_scale=shared.w2_scale if shared is not None else None,
        )

    def patched_apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput):
        layer = mlp_compute_input.layer
        if not getattr(layer, "_online_w4a8", False):
            return orig_apply_gmm1(self, mlp_compute_input)
        hidden_states = mlp_compute_input.hidden_states
        hidden_states, pertoken_scale = self._quant_hidden_states(hidden_states, mlp_compute_input.dynamic_scale)
        group_list, group_list_type = _maybe_convert_group_list(mlp_compute_input)
        return torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=[w.view(torch.int32) for w in layer.cann_mega_moe_w13_weight_list],
            scale=[s.unsqueeze(0) for s in layer.cann_mega_moe_w13_weight_scale_list],
            bias=layer.cann_mega_moe_w13_scale_bias_list,
            per_token_scale=[pertoken_scale],
            split_item=2,
            group_type=0,
            group_list=group_list,
            group_list_type=group_list_type,
            output_dtype=torch.bfloat16,
        )[0]

    def patched_apply_gmm1_act_quant(self, mlp_compute_input: MoEMlpComputeInput):
        layer = mlp_compute_input.layer
        if not getattr(layer, "_online_w4a8", False):
            return orig_apply_gmm1_act(self, mlp_compute_input)
        h = patched_apply_gmm1(self, mlp_compute_input)
        act = torch_npu.npu_swiglu(h, dim=-1)
        return torch_npu.npu_dynamic_quant(act, dst_type=torch.int8)

    def patched_apply_gmm2(self, mlp_compute_input: MoEMlpComputeInput, hidden_states, act_out_scale):
        layer = mlp_compute_input.layer
        if not getattr(layer, "_online_w4a8", False):
            return orig_apply_gmm2(self, mlp_compute_input, hidden_states, act_out_scale)
        group_list, group_list_type = _maybe_convert_group_list(mlp_compute_input)
        return torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=[w.view(torch.int32) for w in layer.cann_mega_moe_w2_weight_list],
            scale=[s.unsqueeze(0) for s in layer.cann_mega_moe_w2_weight_scale_list],
            bias=layer.cann_mega_moe_w2_scale_bias_list,
            per_token_scale=[act_out_scale],
            split_item=2,
            group_type=0,
            group_list=group_list,
            group_list_type=group_list_type,
            output_dtype=torch.bfloat16,
        )[0]

    cls.process_weights_after_loading = patched_process
    cls.get_fused_mc2_weights = patched_get_fused
    cls.apply_gmm1_act_quant = patched_apply_gmm1_act_quant
    cls.apply_gmm1 = patched_apply_gmm1
    def patched_get_eplb_weight_views(layer):
        if getattr(layer, "_online_w4a8", False):
            return [
                layer.w13_weight_list,
                layer.w2_weight_list,
                layer.w13_weight_scale_list,
                layer.w2_weight_scale_list,
                layer.w13_scale_bias_list,
                layer.w2_scale_bias_list,
            ]
        if orig_get_eplb is not None:
            return orig_get_eplb(layer)
        raise AttributeError("orig_get_eplb not available")

    cls.apply_gmm2 = patched_apply_gmm2
    cls.get_eplb_weight_views = staticmethod(patched_get_eplb_weight_views)
    cls._w4a8_patched = True
