# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import typing
from collections.abc import Callable, Iterable

import torch
import torch.nn as nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.deepseek_mtp import SharedHead
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MixtureOfExperts
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import direct_register_custom_op

import vllm_ascend.envs as envs
from vllm_ascend.ops.triton.linearnorm.fused_eh_norm import fused_eh_norm
from vllm_ascend.utils import is_rot_weight_used

_ACL_FORMAT_FRACTAL_ND = 2
_ACL_FORMAT_FRACTAL_NZ = 29


def _ensure_draft_lmhead_int8_cache(head: nn.Module) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    try:
        import torch_npu
    except ImportError:
        return None, None
    weight = head.weight
    ptr = weight.data_ptr()
    cache = getattr(head, "_draft_int8_cache", None)
    if cache is not None and cache[0] == ptr:
        return cache[1], cache[2]
    if torch.npu.is_current_stream_capturing():
        return None, None
    with torch.no_grad():
        w_nd = torch_npu.npu_format_cast(weight.detach(), _ACL_FORMAT_FRACTAL_ND)
        w_f32 = w_nd.float()
        scale = w_f32.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
        w_int8 = (w_f32 / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        w_t_nz = torch_npu.npu_format_cast(w_int8.t().contiguous(), _ACL_FORMAT_FRACTAL_NZ)
        scale_f32 = scale.to(torch.float32).contiguous()
    head._draft_int8_cache = (ptr, w_t_nz, scale_f32)
    return w_t_nz, scale_f32

from .model import (
    Glm5NextDecoderLayer,
    Glm5NextMLAAttention,
    Glm5NextMoE,
    _try_load_fp8_indexer_wk,
    get_spec_layer_idx_from_weight_name,
)


def glm5next_mtp_eh_norm(
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    # Keep the Triton launch opaque to Dynamo. The current Ascend generated-code
    # cache can retain process-local kernel_side_table indices for directly
    # captured launches, which cannot be replayed in a fresh process.
    return fused_eh_norm(positions, inputs_embeds, previous_hidden, enorm_weight, hnorm_weight, eps)


def glm5next_mtp_eh_norm_fake(
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return inputs_embeds.new_empty((inputs_embeds.shape[0], 2 * inputs_embeds.shape[1]))


direct_register_custom_op(
    op_name="glm5next_mtp_eh_norm",
    op_func=glm5next_mtp_eh_norm,
    mutates_args=[],
    fake_impl=glm5next_mtp_eh_norm_fake,
)


class Glm5NextMultiTokenPredictorLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_text_config
        self.config = config
        quant_config = vllm_config.quant_config

        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)

        # Reserve room for the incomplete pool tail and align the sparse MLA
        # buffer width to BLOCK_N=128.
        topk_tokens = config.index_topk
        assert topk_tokens is not None
        kpool = config.index_kpool
        assert kpool is not None
        buffer_width = topk_tokens + (kpool - 1 if kpool > 1 else 0)
        sparse_topk_block_n = 128
        buffer_width = ((buffer_width + sparse_topk_block_n - 1) // sparse_topk_block_n) * sparse_topk_block_n
        topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            buffer_width,
            dtype=torch.int32,
            device=current_platform.device_type,
        )
        self.shared_head = SharedHead(config=config, prefix=prefix, quant_config=quant_config)
        # MTP layers sit past the base model's hidden layers; parse the index
        # from the prefix (e.g. "...layers.32") so the decoder builds an MLA
        # (DSA) layer rather than KDA for the MTP path.
        layer_idx = int(prefix.rsplit(".", 1)[-1])
        self.mtp_block = Glm5NextDecoderLayer(
            vllm_config=vllm_config,
            config=config,
            layer_idx=layer_idx,
            prefix=prefix,
            topk_indices_buffer=topk_indices_buffer,
            is_mtp_layer=True,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_index: int = 0,
    ) -> torch.Tensor:
        assert inputs_embeds is not None
        # Fused: zero pos-0 embeds + enorm(embeds) + hnorm(prev) + cat -> [N, 2H].
        eh_input = torch.ops.vllm.glm5next_mtp_eh_norm(
            positions,
            inputs_embeds,
            previous_hidden_states,
            self.enorm.weight,
            self.hnorm.weight,
            self.enorm.variance_epsilon,
        )
        hidden_states = self.eh_proj(eh_input)
        # Fuse the residual add and final RMSNorm. Glm5NextMoE already performs
        # its all-reduce, so no collective is needed here. The post-norm result
        # feeds both draft logits and the next recycled hidden state.
        hidden_states, residual, _, _ = self.mtp_block(positions=positions, hidden_states=hidden_states, residual=None)
        hidden_states, _ = self.shared_head.norm(hidden_states, residual=residual)
        return hidden_states, hidden_states


class Glm5NextMultiTokenPredictor(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = config.num_nextn_predict_layers
        self.layers = torch.nn.ModuleDict(
            {
                str(idx): Glm5NextMultiTokenPredictorLayer(vllm_config, f"{prefix}.layers.{idx}")
                for idx in range(
                    self.mtp_start_layer_idx,
                    self.mtp_start_layer_idx + self.num_mtp_layers,
                )
            }
        )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        # Plain list for the per-propose lookup: ModuleDict[str(...)] builds a
        # string and hashes it on every draft step.
        self._mtp_layers = list(self.layers.values())
        self._mtp_mla_attns = []
        for layer in self._mtp_layers:
            self_attn = layer.mtp_block.self_attn
            assert isinstance(self_attn, Glm5NextMLAAttention)
            self._mtp_mla_attns.append(self_attn.mla_attn)
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def set_skip_topk(self, skip: bool):
        # index_share_for_mtp_iteration: step 0 computes top-k, steps 1+ reuse.
        for mla_attn in self._mtp_mla_attns:
            mla_attn.skip_topk = skip

    def compact_topk_indices(self, slot_ids: torch.Tensor):
        """Gather the top-k index rows at ``slot_ids`` to the front of the buffer."""
        num_slots = slot_ids.numel()
        for mla_attn in self._mtp_mla_attns:
            topk_indices_buffer = mla_attn.topk_indices_buffer
            assert topk_indices_buffer is not None
            topk_indices_buffer[:num_slots] = topk_indices_buffer[slot_ids]

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        current_step_idx = spec_step_idx % self.num_mtp_layers
        return self._mtp_layers[current_step_idx](
            input_ids,
            positions,
            previous_hidden_states,
            inputs_embeds,
            current_step_idx,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self._mtp_layers[current_step_idx]
        if envs.VLLM_ASCEND_DRAFT_LMHEAD_INT8:
            _ensure_draft_lmhead_int8_cache(mtp_layer.shared_head.head)
        # hidden_states is already post-final-norm (produced in the layer
        # forward and recycled as-is); apply the LM head only, without a
        # second RMSNorm.
        return self.logits_processor(mtp_layer.shared_head.head, hidden_states)

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self._mtp_layers[current_step_idx]
        head = mtp_layer.shared_head.head
        if envs.VLLM_ASCEND_DRAFT_LMHEAD_INT8:
            w_nz, w_scale = _ensure_draft_lmhead_int8_cache(head)
            logits_processor = self.logits_processor
            if w_nz is not None and not (logits_processor.scale <= 0.0 and logits_processor.scale != 1.0):
                import torch_npu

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
                if logits_processor.soft_cap is not None:
                    logits = torch.tanh(logits / logits_processor.soft_cap) * logits_processor.soft_cap
                if logits_processor.scale != 1.0:
                    logits = logits * logits_processor.scale
                logits_processor._mask_outside_vocab(logits, head)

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
        # Vocab-parallel argmax for the greedy draft: per-rank head projection
        # + local argmax + a [batch, 2*tp] (value, index) reduce, instead of
        # materializing and all-gathering full [N, vocab] logits per draft
        # step. Tie-breaking matches the full argmax (shards are contiguous
        # and rank-ordered, so the lowest-rank winner is the lowest global
        # index), so greedy draft tokens are unchanged.
        return self.logits_processor.get_top_tokens(head, hidden_states)


@support_torch_compile
class Glm5NextMTP(nn.Module, DeepseekV2MixtureOfExperts):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.config = vllm_config.model_config.hf_text_config
        self.quant_config = vllm_config.quant_config
        self.model = Glm5NextMultiTokenPredictor(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        self.is_rot_weight_used = is_rot_weight_used(vllm_config)
        if self.is_rot_weight_used:
            self.rot = nn.Linear(self.config.hidden_size, self.config.hidden_size, bias=False)
        self.set_moe_parameters()

    def set_moe_parameters(self):
        self.num_moe_layers = self.config.num_nextn_predict_layers
        self.num_expert_groups = self.config.n_group
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in self.model.layers.values():
            mlp = layer.mtp_block.mlp
            if isinstance(mlp, Glm5NextMoE):
                example_moe = mlp
                self.moe_mlp_layers.append(mlp)
                self.moe_layers.append(mlp.experts)
        self.extract_moe_parameters(example_moe)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        # Apply the checkpoint-exported correction before MTP's hnorm,
        # matching the quantized AscendDeepSeekMTP input path.
        if self.is_rot_weight_used:
            hidden_states = self.rot(hidden_states)
        return self.model(input_ids, positions, hidden_states, inputs_embeds, spec_step_idx)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        return self.model.compute_logits(hidden_states, spec_step_idx)

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        # Greedy-draft path used when use_local_argmax_reduction is enabled:
        # vocab-parallel argmax, no full-vocab logits.
        return self.model.get_top_tokens(hidden_states, spec_step_idx)

    def _rewrite_spec_layer_name(self, spec_layer: int, name: str) -> str:
        spec_layer_weight_names = [
            "embed_tokens",
            "enorm",
            "hnorm",
            "eh_proj",
            "shared_head",
        ]
        shared_weight_names = ["embed_tokens"]
        spec_layer_weight = False
        shared_weight = False
        for weight_name in spec_layer_weight_names:
            if weight_name in name:
                spec_layer_weight = True
                if weight_name in shared_weight_names:
                    shared_weight = True
                break
        if not spec_layer_weight:
            name = name.replace(f"model.layers.{spec_layer}.", f"model.layers.{spec_layer}.mtp_block.")
        elif shared_weight:
            name = name.replace(f"model.layers.{spec_layer}.", "model.")
        return name

    def _maybe_set_own_lm_head(self, loaded_weights: set[str]) -> None:
        """Record whether the checkpoint shipped an MTP head.

        Glm5NextMultiTokenPredictorLayer always constructs ``shared_head``, so
        module existence does not prove head ownership. GLM-5.3-Flash ships no
        MTP head, leaving ``shared_head.head`` at its allocation-time contents;
        recording that lets the proposer share the target ``lm_head`` instead of
        deciding from those values.
        """
        own_head_weight = f"model.layers.{self.model.mtp_start_layer_idx}.shared_head.head.weight"
        self.has_own_lm_head = own_head_weight in loaded_weights

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if (quant_config := getattr(self, "quant_config", None)) is not None:
            weights = quant_config.get_cache_scale_mapper().apply(weights)

        stacked_params_mapping = [
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            ("fused_qkv_a_proj", "q_a_proj", 0),
            ("fused_qkv_a_proj", "kv_a_proj_with_mqa", 1),
            ("wk_weights_proj", "wk", 0),
            ("wk_weights_proj", "weights_proj", 1),
        ]
        # ``__init__`` -> ``set_moe_parameters`` -> ``extract_moe_parameters``
        # sets this for real deployments. Modules built without ``__init__``
        # (weight-loading tests, PP-missing-layer stubs) simply have no
        # redundant slots.
        num_redundant_experts = getattr(self, "num_redundant_experts", 0)
        expert_params_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts,
            num_redundant_experts=num_redundant_experts,
        )

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        # Reordering loaders can split an FP8 indexer wk weight/scale pair
        # across load_weights() calls; keep the pending buffer on the model.
        _pending_wk_fp8 = getattr(self, "_pending_indexer_wk_fp8", {})
        self._pending_indexer_wk_fp8 = _pending_wk_fp8
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            # This is an MTP input transform, not a decoder-layer weight.
            # Handle it before filtering out weights outside the MTP layers.
            if name == "rot.weight":
                if self.is_rot_weight_used:
                    default_weight_loader(self.rot.weight, loaded_weight)
                    loaded_params.add(name)
                continue
            # Multimodal (Glm5NextForConditionalGeneration) checkpoints prefix
            # the text-tower weights with "model.language_model."; the MTP head
            # is built as a text-only model (model.layers.*), so strip the
            # prefix to match.
            if name.startswith("model.language_model."):
                name = name.replace("model.language_model.", "model.", 1)
            # The target embedding is absent on the last PP stage. Load a
            # local copy before filtering for MTP layers, while allowing an
            # MTP-specific embedding to take precedence in either file order.
            if name == "model.embed_tokens.weight":
                if name not in loaded_params:
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                continue
            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if spec_layer is None:
                continue
            name = self._rewrite_spec_layer_name(spec_layer, name)

            if _try_load_fp8_indexer_wk(
                name,
                loaded_weight,
                _pending_wk_fp8,
                params_dict,
                loaded_params,
            ):
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                name_mapped = name.replace(weight_name, param_name)
                if (param_name == "fused_qkv_a_proj") and name_mapped not in params_dict:
                    continue
                else:
                    name = name_mapped
                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                is_expert_weight = False
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping  # type: ignore[assignment]
                    if weight_name not in name:
                        continue
                    is_expert_weight = True
                    name_mapped = name.replace(weight_name, param_name)
                    param = params_dict[name_mapped]
                    weight_loader = typing.cast(Callable[..., bool], param.weight_loader)
                    success = weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        name = name_mapped
                        break
                else:
                    if is_expert_weight:
                        continue
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    name = maybe_remap_kv_scale_name(name, params_dict)  # type: ignore[assignment]
                    if name is None:
                        continue
                    if spec_layer != self.model.mtp_start_layer_idx and ".layers" not in name:
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)

        loaded_layers: set[int] = set()
        for param_name in loaded_params:
            spec_layer = get_spec_layer_idx_from_weight_name(self.config, param_name)
            if spec_layer is not None:
                loaded_layers.add(spec_layer)
        for layer_idx in range(
            self.model.mtp_start_layer_idx,
            self.model.mtp_start_layer_idx + self.model.num_mtp_layers,
        ):
            if layer_idx not in loaded_layers:
                raise ValueError(f"MTP speculative decoding layer {layer_idx} weights missing from checkpoint.")
        if self.is_rot_weight_used and "rot.weight" not in loaded_params:
            raise ValueError("GLM5-Next MTP requires rot.weight when the quantization config sets is_rot_used.")
        self.has_own_embed_tokens = "model.embed_tokens.weight" in loaded_params
        self._maybe_set_own_lm_head(loaded_params)
        return loaded_params
