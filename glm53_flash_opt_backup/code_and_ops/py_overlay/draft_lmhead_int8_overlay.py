import os
import torch
import torch_npu
from vllm.distributed import tensor_model_parallel_all_gather


def _ensure_int8_cache(head):
    w = head.weight
    ptr = w.data_ptr()
    cache = getattr(head, "_draft_int8_cache", None)
    if cache is not None and cache[0] == ptr:
        return cache[1], cache[2]
    if torch.npu.is_current_stream_capturing():
        return None, None
    with torch.no_grad():
        w_nd = torch_npu.npu_format_cast(w.detach(), 2)
        w_f32 = w_nd.float()
        scale = w_f32.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
        w_int8 = (w_f32 / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        w_t_nd = w_int8.t().contiguous()
        w_t_nz = torch_npu.npu_format_cast(w_t_nd, 29)
        scale_f32 = scale.to(torch.float32).contiguous()
    head._draft_int8_cache = (ptr, w_t_nz, scale_f32)
    print(f"[draft_lmhead_int8_overlay] cached INT8 NZ draft lm_head: shape={tuple(w.shape)}", flush=True)
    return w_t_nz, scale_f32


def patch_mtp_module(module):
    if os.environ.get("GLM5_DRAFT_LMHEAD_INT8", "0") == "0":
        return
    cls = getattr(module, "Glm5NextMultiTokenPredictor", None)
    if cls is None or getattr(cls, "_draft_lmhead_int8_patched", False):
        return

    orig_compute_logits = cls.compute_logits
    orig_get_top_tokens = cls.get_top_tokens

    def wrapped_compute_logits(self, hidden_states, spec_step_idx=0):
        idx = spec_step_idx % self.num_mtp_layers
        _ensure_int8_cache(self._mtp_layers[idx].shared_head.head)
        return orig_compute_logits(self, hidden_states, spec_step_idx)

    def wrapped_get_top_tokens(self, hidden_states, spec_step_idx=0):
        idx = spec_step_idx % self.num_mtp_layers
        head = self._mtp_layers[idx].shared_head.head
        w_nz, w_scale = _ensure_int8_cache(head)
        if w_nz is None:
            return orig_get_top_tokens(self, hidden_states, spec_step_idx)

        lp = self.logits_processor
        if lp.scale <= 0.0 and lp.scale != 1.0:
            return orig_get_top_tokens(self, hidden_states, spec_step_idx)

        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, orig_shape[-1])
        xq, xs = torch_npu.npu_dynamic_quant(x)
        logits = torch_npu.npu_quant_matmul(
            xq,
            w_nz,
            w_scale,
            pertoken_scale=xs,
            output_dtype=torch.bfloat16,
        )
        if getattr(head, "bias", None) is not None:
            logits = logits + head.bias
        if lp.soft_cap is not None:
            logits = torch.tanh(logits / lp.soft_cap) * lp.soft_cap
        if lp.scale != 1.0:
            logits = logits * lp.scale
        lp._mask_outside_vocab(logits, head)

        local_max_vals, local_max_indices = logits.max(dim=-1)
        global_indices = local_max_indices + head.shard_indices.org_vocab_start_index
        tp_size = head.tp_size
        if tp_size == 1:
            return global_indices.view(orig_shape[:-1])

        local_pair = torch.stack([local_max_vals.float(), global_indices.float()], dim=-1)
        gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
        gathered = gathered.view(x.shape[0], tp_size, 2)
        max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
        return top_tokens.squeeze(-1).to(torch.int64).view(orig_shape[:-1])

    cls.compute_logits = wrapped_compute_logits
    cls.get_top_tokens = wrapped_get_top_tokens
    cls._draft_lmhead_int8_patched = True
    print("[draft_lmhead_int8_overlay] patched Glm5NextMultiTokenPredictor", flush=True)
