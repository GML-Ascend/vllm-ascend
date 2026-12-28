# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
from dataclasses import replace
from functools import partial
from itertools import takewhile
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from .expert_offload_config import validate_expert_offload_layer
from .expert_offload_utils import ExpertMapBuffer, ExpertWeightView, PreparedExpertTensor
from .expert_weight_transfer import TorchExpertTransfer
from .pressure import MissReporter
from .sparse_pipeline import SparsePipeline
from .tiered_policy import TieredPolicy, write_profile

if TYPE_CHECKING:
    from vllm_ascend.distributed.expert_transfer.dspark_expert_pool import DSparkExpertPool
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

ACL_MEMCPY_DEVICE_TO_HOST = 2
EXPERTS_PER_HOST_CHUNK = 32


class MXFPExpertAdapter:
    """Reuse native MXFP post-processing for bounded expert chunks."""

    tensor_names: tuple[str, ...] = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    output_names: tuple[str, ...] = tensor_names

    def __init__(self, layer, quant_scheme):
        self.quant_scheme = quant_scheme
        self.activation = layer.activation

    def load_experts(self, host_store, expert_ids, device) -> dict[str, torch.Tensor]:
        expert_indices = torch.tensor(expert_ids, dtype=torch.long, device="cpu")
        temporary_layer = torch.nn.Module()
        temporary_layer.activation = self.activation
        for name in self.tensor_names:
            # One bounded chunk, never all layers' experts on the NPU.
            checkpoint_tensor = host_store.tensors[name].index_select(0, expert_indices).to(device)
            setattr(temporary_layer, name, torch.nn.Parameter(checkpoint_tensor, requires_grad=False))
        self.quant_scheme.process_weights_after_loading(temporary_layer)
        return {name: getattr(temporary_layer, name).detach() for name in self.output_names}

    def allocate_weights(self, host_store, num_experts, device) -> dict[str, torch.Tensor]:
        """Allocate once through the native scheme using a bounded raw prototype."""
        if not host_store.prepared:
            return self.load_experts(host_store, range(num_experts), device)
        temporary_layer = torch.nn.Module()
        temporary_layer.activation = self.activation
        for name in self.tensor_names:
            prototype = host_store.prototypes[name]
            checkpoint_tensor = prototype.expand(num_experts, *prototype.shape[1:]).contiguous().to(device)
            setattr(temporary_layer, name, torch.nn.Parameter(checkpoint_tensor, requires_grad=False))
        self.quant_scheme.process_weights_after_loading(temporary_layer)
        return {name: getattr(temporary_layer, name).detach() for name in self.output_names}


class TieredExpertAdapter(MXFPExpertAdapter):
    """Pack TP-local weights with native Ascend postprocessing, including NZ padding."""

    def __init__(self, layer, quant_scheme):
        super().__init__(layer, quant_scheme)
        self.tensor_names = ("w13_weight", "w2_weight")
        self.output_names = self.tensor_names
        if hasattr(layer, "w13_weight_scale"):
            self.tensor_names += ("w13_weight_scale", "w2_weight_scale", "w13_weight_offset", "w2_weight_offset")
            self.output_names += ("w13_weight_scale_fp32", "w2_weight_scale")


class HostExpertStore:
    """Owned checkpoint tensors and prepared physical bytes."""

    def __init__(self, layer, names: tuple[str, ...]):
        self.names = names
        self.num_experts = layer.local_num_experts
        self.tensors: dict[str, torch.Tensor] = {}
        self.prepared: dict[str, PreparedExpertTensor] = {}
        self.prototypes: dict[str, torch.Tensor] = {}

    def copy_from_layer(self, layer, *, pin_memory: bool = True) -> None:
        for name in self.names:
            tensor = getattr(layer, name).detach()
            # Own the CPU bytes independently of the checkpoint mmap.
            self.tensors[name] = tensor.pin_memory() if pin_memory else tensor.clone()

    def convert_to_native_layout(self, adapter, device) -> None:
        """Convert each expert once, retaining its complete physical storage on CPU.

        Only one conversion bundle is live on the NPU. Physical copies bypass
        ND interpretation of NZ padding and preserve packed scale strides.
        Native tensors must start at their storage base and have a consistent
        physical size across experts; zero-offset layout views are supported.
        Raw checkpoint tensors are retired after the complete layer succeeds.
        """
        import acl  # type: ignore[import-not-found]
        import torch_npu

        prepared: dict[str, PreparedExpertTensor] = {}
        width = EXPERTS_PER_HOST_CHUNK if isinstance(adapter, TieredExpertAdapter) else 1
        for expert_id in range(0, self.num_experts, width):
            count = min(width, self.num_experts - expert_id)
            expert_weights = adapter.load_experts(self, tuple(range(expert_id, expert_id + count)), device)
            # Loading only: complete format conversion before reading its storage.
            torch.npu.current_stream(device).synchronize()
            for name, tensor in expert_weights.items():
                # Include native padding in weights and packed scale storage.
                # A shifted pointer cannot copy the complete physical allocation.
                if tensor.storage_offset() != 0:
                    raise ValueError(
                        f"expert offload requires zero-offset native tensors; {name} for expert {expert_id} "
                        f"has storage offset {tensor.storage_offset()}"
                    )
                size = int(torch_npu.get_storage_size(tensor)) * tensor.element_size()
                expert_bytes, remainder = divmod(size, count)
                if remainder or not 0 < size <= tensor.untyped_storage().nbytes():
                    raise ValueError(f"invalid native storage size for {name} of expert {expert_id}: {expert_bytes}")
                if expert_id > 0 and expert_bytes != prepared[name].expert_bytes:
                    raise ValueError(f"inconsistent native expert storage size for {name} of expert {expert_id}")
                if expert_id == 0:
                    # The host allocator rounds large pinned allocations up to a
                    # power of two. Splitting 288 experts into 32-expert chunks
                    # avoids reserving space for 512 experts in every GLM layer.
                    host_chunks = tuple(
                        torch.empty(
                            (min(EXPERTS_PER_HOST_CHUNK, self.num_experts - start), expert_bytes),
                            dtype=torch.uint8,
                            device="cpu",
                            pin_memory=True,
                        )
                        for start in range(0, self.num_experts, EXPERTS_PER_HOST_CHUNK)
                    )
                    prepared[name] = PreparedExpertTensor(
                        data=host_chunks[0],
                        expert_bytes=expert_bytes,
                        extra_data=host_chunks[1:],
                    )
                # ACL reads the storage as bytes, never interpreting NZ as ND.
                chunk, row = prepared[name].source_chunk(expert_id)
                error = acl.rt.memcpy(
                    chunk[row].data_ptr(),
                    size,
                    tensor.data_ptr(),
                    size,
                    ACL_MEMCPY_DEVICE_TO_HOST,
                )
                if error:
                    raise RuntimeError(f"expert preparation device-to-host copy failed: ACL error {error}")
            del tensor, expert_weights
        # A single raw expert is sufficient to allocate a full pool through the
        # exact quantization scheme, including native semantic dtype metadata.
        self.prototypes = {name: tensor[:1].clone() for name, tensor in self.tensors.items()}
        self.prepared = prepared
        self.tensors.clear()


class LayerOffloadBinding:
    """Constructed with its target layer; the runner adopts it after loading."""

    def __init__(self, layer, quant_scheme, expert_offload_config):
        validate_expert_offload_layer(expert_offload_config, layer.local_num_experts, layer.top_k)
        if layer.moe_config.is_sequence_parallel or layer.moe_config.has_bias:
            raise ValueError(
                "expert offload has no slot transfer/dispatch support for sequence-parallel or biased experts"
            )
        self.layer_name = layer.layer_name
        self.num_experts = layer.local_num_experts
        self.num_slots = expert_offload_config.num_device_experts
        self.top_k = layer.top_k
        self.device = torch.device(layer.moe_config.device)
        self.options = expert_offload_config
        adapter = TieredExpertAdapter if self.options.tiered else MXFPExpertAdapter
        self.adapter = adapter(layer, quant_scheme)
        self.policy = None
        self.ready = None
        if self.options.tiered and self.options.eviction_policy == "heat":
            path = self.options.prior_path
            prior = json.loads(Path(path).read_text()).get(self.layer_name) if path else None
            self.policy = TieredPolicy(self.num_experts, self.num_slots, prior, bool(self.options.profile_path))
        self.host_store = HostExpertStore(layer, self.adapter.tensor_names)
        self.slot_to_expert: tuple[int, ...]
        self.manager: ExpertOffloadManager | None = None
        self._uses_dspark_expert_pool = False
        self.resident: dict[str, torch.Tensor] = {}
        self.mapping: ExpertMapBuffer | None = None
        self.topk_ids_cpu: torch.Tensor

    @property
    def dspark_expert_pool(self) -> DSparkExpertPool | None:
        if self._uses_dspark_expert_pool and self.manager is not None:
            return self.manager.dspark_expert_pool
        return None

    def initialize_storage(self, layer) -> None:
        self.host_store.copy_from_layer(layer, pin_memory=self.device.type == "npu" and not self.options.tiered)
        order = self.policy.seed if self.policy else tuple(range(self.num_slots))
        self.resident = self.adapter.load_experts(self.host_store, order, self.device)
        if self.device.type == "npu":
            torch.npu.current_stream(self.device).synchronize()
            self.host_store.convert_to_native_layout(self.adapter, self.device)
        self.mapping = ExpertMapBuffer(self.num_experts, self.device)
        # Capturable descriptors bound route entries by the resident capacity.
        self.topk_ids_cpu = torch.empty(
            self.num_slots, dtype=torch.int32, device="cpu", pin_memory=self.device.type == "npu"
        )
        # Preserve Parameter objects and their loader metadata.
        for name, tensor in self.resident.items():
            if hasattr(layer, name):
                getattr(layer, name).data = tensor
            else:
                setattr(layer, name, tensor)
        self.slot_to_expert = order
        self.mapping.update(order)
        if self.options.tiered and self.device.type == "npu":
            self.validate_layout(self.resident)
            self.mapping.device_map.copy_(self.mapping.host_map)

    def validate_layout(self, weights):
        import torch_npu

        for name, prepared in self.host_store.prepared.items():
            tensor = weights[name]
            physical = int(torch_npu.get_storage_size(tensor)) * tensor.element_size()
            if tensor.storage_offset() or physical != prepared.expert_bytes * tensor.shape[0]:
                raise ValueError(f"non-uniform native expert layout for {name}")

    def prefetch(self, source, routes, stream):
        selected = self.policy.predict(source, routes, self.slot_to_expert)
        if not selected:
            return
        order, loads = self.policy.plan(self.slot_to_expert, selected, speculative=True)
        if loads:
            stream.wait_stream(torch.npu.current_stream(self.device))
            TorchExpertTransfer.copy_experts(
                self.adapter, self.host_store, self.resident, loads, self.device, stream=stream
            )
            self.ready = stream.record_event()
            self.slot_to_expert = order
            self.mapping.update(order)

    def prepare(self, layer, topk_ids, topk_weights):
        # Loading attaches the manager and creates the map before any forward.
        manager = cast(ExpertOffloadManager, self.manager)
        mapping = cast(ExpertMapBuffer, self.mapping)
        if self.device.type == "npu" and torch.npu.is_current_stream_capturing():
            padding = get_forward_context().is_padding
            if padding is not None:
                padding = padding[: topk_ids.shape[0], None]
                # Real rows form the prefix. Reuse the first row's IDs so padding
                # needs no extra expert loads and still maps to valid slots.
                topk_ids = torch.where(padding, topk_ids[:1], topk_ids)
                topk_weights = topk_weights.masked_fill(padding, 0)
            return (
                ExpertWeightView(layer, self.resident),
                self.prepare_graph(topk_ids),
                topk_weights,
                manager.get_comm(self, layer.moe_config, self.num_slots),
            )
        if self.ready is not None:
            torch.npu.current_stream(self.device).wait_event(self.ready)
            self.ready = None
        if not manager.has_prefill:
            # Only resident selection needs routes on the CPU; prefill loads all experts.
            if manager.pipeline is not None and manager.pipeline.native is not None:
                # Copy the router's native integers, avoiding a second cast on the NPU.
                selected_expert_ids = set(topk_ids.detach().cpu().reshape(-1).tolist())
            else:
                selected_expert_ids = set(topk_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1).tolist())
            if self.options.tiered and (
                min(selected_expert_ids, default=0) < 0 or max(selected_expert_ids, default=0) >= self.num_experts
            ):
                raise ValueError("router produced out-of-range expert ID")
            if manager.pipeline is not None:
                weights = manager.pipeline.prepare(self, selected_expert_ids)
                return (
                    ExpertWeightView(layer, weights),
                    topk_ids,
                    topk_weights,
                    manager.get_comm(self, layer.moe_config, self.num_experts),
                )
            if len(selected_expert_ids) <= self.num_slots:
                if self.options.lookahead:
                    manager.lookahead(self, selected_expert_ids)
                # The blocking route D2H above also fences the previous use of this host map.
                slot_to_expert, expert_loads = self.plan_expert_loads(selected_expert_ids)
                self.load_resident(slot_to_expert, expert_loads)
                return (
                    ExpertWeightView(layer, self.resident),
                    mapping.remap(topk_ids),
                    topk_weights,
                    manager.get_comm(self, layer.moe_config, self.num_slots),
                )
        # Prefill and decode batches exceeding resident capacity use all experts.
        return (
            ExpertWeightView(layer, manager.full_pool.load_layer(self)),
            topk_ids,
            topk_weights,
            manager.get_comm(self, layer.moe_config, self.num_experts),
        )

    def plan_expert_loads(self, selected_expert_ids: set[int]) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        if self.policy:
            return self.policy.plan(self.slot_to_expert, selected_expert_ids)
        slot_to_expert = list(self.slot_to_expert)
        missing_expert_ids = sorted(selected_expert_ids - set(slot_to_expert))
        # Keep hits and replace unneeded experts in slot order.
        replaceable_slots = [
            slot for slot, expert_id in enumerate(slot_to_expert) if expert_id not in selected_expert_ids
        ]
        expert_loads = tuple(zip(missing_expert_ids, replaceable_slots))
        for expert_id, slot in expert_loads:
            slot_to_expert[slot] = expert_id
        return tuple(slot_to_expert), expert_loads

    def load_resident(self, slot_to_expert, expert_loads) -> None:
        """Update slots and their map after every weight/scale copy completes."""
        if self.policy and not expert_loads:
            return
        TorchExpertTransfer.copy_experts(self.adapter, self.host_store, self.resident, expert_loads, self.device)
        self.slot_to_expert = slot_to_expert
        cast(ExpertMapBuffer, self.mapping).update(slot_to_expert)

    @torch.inference_mode()
    def update_graph(self, num_topk_ids) -> None:
        try:
            manager = cast(ExpertOffloadManager, self.manager)
            # Each graph supplies its own fixed length; unused tail entries are stale.
            selected_expert_ids = set(self.topk_ids_cpu[:num_topk_ids].tolist())
            slot_to_expert, expert_loads = self.plan_expert_loads(selected_expert_ids)
            # Report threads have their own current device/stream state.
            torch.npu.set_device(self.device)
            with torch.npu.stream(manager.graph_load_stream):
                self.load_resident(slot_to_expert, expert_loads)
        except Exception:
            # torch_npu reports and clears callback exceptions. Do not let the
            # graph continue with partially overwritten weights and an old map.
            logger.exception("Expert offload graph callback failed for %s; terminating worker", self.layer_name)
            os._exit(1)

    def prepare_graph(self, topk_ids):
        num_topk_ids = topk_ids.numel()
        # Convert on the device so D2H writes directly into pinned storage.
        self.topk_ids_cpu[:num_topk_ids].copy_(topk_ids.reshape(-1).to(self.topk_ids_cpu.dtype), non_blocking=True)
        torch.npu._launch_host_func(torch.npu.current_stream(self.device), self.update_graph, num_topk_ids)
        return cast(ExpertMapBuffer, self.mapping).remap(topk_ids)


class FullExpertPool:
    """Reuse two full-layer buffers, prefetching on a separate stream."""

    def __init__(self):
        self.tensors: dict[str, torch.Tensor] = {}
        self.buffers: list[dict[str, torch.Tensor]] = []
        self.owners: list[LayerOffloadBinding | None] = []
        self.bindings: list[LayerOffloadBinding] = []
        self.load_stream = None
        self.compute_stream = None
        self.inflight = False
        self.has_prefill = True
        self.graph_residency_pending = False

    def allocate(self, bindings) -> None:
        self.bindings = list(bindings)
        first_binding, *remaining_bindings = self.bindings
        expert_layout = self._expert_layout(first_binding)
        for binding in remaining_bindings:
            if self._expert_layout(binding) != expert_layout:
                raise ValueError(
                    "expert offload requires identical expert layouts for the shared full pool; "
                    f"{binding.layer_name} differs from {first_binding.layer_name}"
                )
        # Allocate in the scheme's native format, including scale strides.
        self.buffers = [
            first_binding.adapter.allocate_weights(
                first_binding.host_store, first_binding.num_experts, first_binding.device
            )
            for _ in range(2)
        ]
        if isinstance(first_binding.adapter, TieredExpertAdapter):
            for weights in self.buffers:
                first_binding.validate_layout(weights)
        self.tensors = self.buffers[0]
        if first_binding.device.type == "npu":
            self.load_stream = torch.npu.Stream(device=first_binding.device)
        self.owners = [None] * len(self.buffers)

    @staticmethod
    def _expert_layout(binding):
        if binding.device.type == "npu":
            import torch_npu

        return (
            binding.num_experts,
            binding.adapter.quant_scheme.quant_type,
            {
                name: (
                    tuple(tensor.shape[1:]),
                    tuple(tensor.stride()),
                    tensor.dtype,
                    torch_npu.get_npu_format(tensor) if binding.device.type == "npu" else None,
                    binding.host_store.prepared[name].expert_bytes if binding.host_store.prepared else None,
                )
                for name, tensor in binding.resident.items()
            },
        )

    def set_batch_phase(self, has_prefill):
        if not has_prefill:
            # Decode can replace resident bytes that a look-ahead copy still reads.
            self.drain()
        self.has_prefill = has_prefill

    def drain(self):
        if self.inflight:
            assert self.load_stream is not None
            self.load_stream.synchronize()
            self.inflight = False

    def load_layer(self, binding):
        if binding.device.type == "npu":
            # Join graph callbacks before reading their resident bytes and slot map.
            if binding.manager.graph_streams and self.graph_residency_pending:
                torch.npu.synchronize(binding.device)
                self.graph_residency_pending = False
            compute = torch.npu.current_stream(binding.device)
            if self.compute_stream is not None and self.compute_stream != compute:
                compute.wait_stream(self.compute_stream)
            if self.inflight:
                compute.wait_stream(self.load_stream)
            self.compute_stream = compute

        index = self.bindings.index(binding)
        slot = index % len(self.buffers)
        self._load(binding, slot)
        following = index + 1
        if self.load_stream is not None and self.has_prefill and following < len(self.bindings):
            # Snapshot past computation before the caller submits this layer's
            # MoE. Load the next layer into the other buffer concurrently.
            if self.owners[1 - slot] is not self.bindings[following]:
                self.load_stream.wait_stream(self.compute_stream)
                self.inflight = True
                self._load(self.bindings[following], 1 - slot, stream=self.load_stream)
        return self.buffers[slot]

    def _load(self, binding, slot, *, stream=None):
        if self.owners[slot] is binding:
            return
        resident_ids = set(binding.slot_to_expert)
        host_loads = tuple(
            (expert_id, expert_id) for expert_id in range(binding.num_experts) if expert_id not in resident_ids
        )
        # Invalidate before submission: even a partial transfer destroys the old layer.
        self.owners[slot] = None
        TorchExpertTransfer.copy_experts(
            binding.adapter,
            binding.host_store,
            self.buffers[slot],
            host_loads,
            binding.device,
            resident_weights=binding.resident,
            resident_loads=tuple(enumerate(binding.slot_to_expert)),
            stream=stream,
        )
        self.owners[slot] = binding


class ExpertOffloadManager:
    """Own expert storage and transfers for serialized MRV2 eager/graph execution."""

    def __init__(self):
        self.bindings: dict[str, LayerOffloadBinding] = {}
        self.dspark_expert_pool: DSparkExpertPool | None = None
        self.full_pool = FullExpertPool()
        self.comm_methods = {}
        self.verify_graph_eligible = True
        self.graph_load_stream = None
        self.graph_streams = set()
        self.reporter = None
        self.profile_path = None
        self.steps = 0
        self.prefetch_stream = None
        self.pipeline: SparsePipeline | None = None

    def lookahead(self, binding, routes):
        layers = self.full_pool.bindings
        index = layers.index(binding)
        depth = binding.options.lookahead
        for previous in layers[max(0, index - depth) : index]:
            for expert in previous.policy.last:
                binding.policy.transitions[previous.layer_name, expert] = routes
        for following in layers[index + 1 : index + depth + 1]:
            following.prefetch(binding.layer_name, routes, self.prefetch_stream)

    @property
    def has_prefill(self):
        return self.full_pool.has_prefill

    @has_prefill.setter
    def has_prefill(self, value):
        self.full_pool.set_batch_phase(value)

    @staticmethod
    def _verify_graph_eligible(batch_state, *, num_speculative_tokens: int) -> bool:
        rows = batch_state.num_scheduled_tokens
        drafts = batch_state.num_draft_tokens_np
        verify_width = num_speculative_tokens + 1
        return (
            drafts is not None
            and len(rows) == len(drafts) > 0
            and not any(batch_state.is_prefilling_np)
            and all(count == num_speculative_tokens for count in drafts)
            and all(count == verify_width for count in rows)
        )

    def prepare_batch(self, batch_state) -> None:
        # Dummy batches have no request state and use the full expert pool.
        self.has_prefill = batch_state is None or batch_state.has_prefill
        if self.pipeline is not None:
            if self.has_prefill:
                self.pipeline.drain()
            elif self.pipeline.min_requests:
                self.pipeline.begin_batch(len(batch_state.num_scheduled_tokens))
        if self.reporter and not self.has_prefill:
            self.reporter.report(self.bindings.values())
        if self.profile_path and not self.has_prefill:
            self.steps += 1
            if self.steps % 128 == 0:
                write_profile(self.profile_path, self.bindings.values())
        pool = self.dspark_expert_pool
        if pool is not None:
            # Both real and dummy forwards pass this hook before input staging.
            # Capture preparation may explicitly enable the pool again.
            pool.active = False
        self.verify_graph_eligible = (
            pool is None
            or batch_state is None
            or self._verify_graph_eligible(batch_state, num_speculative_tokens=pool.num_speculative_tokens)
        )

    def can_dispatch_graph(self, uniform_token_count: int | None) -> bool:
        return self.dspark_expert_pool is None or uniform_token_count in (None, 1) or self.verify_graph_eligible

    def dispatch_graph(
        self,
        dispatch_fn,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        # Pool graphs capture pure verification routing. Recheck the current
        # batch before selecting one, including prefill promoted to decode.
        if not self.can_dispatch_graph(uniform_token_count):
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=num_active_loras,
                num_ubatches=num_ubatches,
            )
        return dispatch_fn(
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras,
            max_query_len=max_query_len,
            num_ubatches=num_ubatches,
        )

    def prepare_inputs(self, input_batch) -> None:
        if self.dspark_expert_pool is not None:
            self.dspark_expert_pool.prepare(input_batch)

    def prepare_capture(self, input_batch) -> None:
        if self.dspark_expert_pool is not None:
            self.dspark_expert_pool.prepare_capture(input_batch)

    def shutdown(self) -> None:
        if self.pipeline is not None:
            self.pipeline.drain()
        self.unsubscribe_graph_streams()
        if self.reporter:
            self.reporter.sock.close()
        if self.profile_path:
            write_profile(self.profile_path, self.bindings.values())
        self.dspark_expert_pool = None

    def capture_stream(self, _desc):
        # Use the actual NPU stream rather than torch_cuda_wrapper's CUDA cache.
        stream = torch.npu.current_stream(self.device)
        if stream not in self.graph_streams:
            torch.npu._subscribe_report(stream)
            self.graph_streams.add(stream)
        return stream

    def unsubscribe_graph_streams(self) -> None:
        torch.npu.synchronize()
        for stream in self.graph_streams:
            torch.npu._unsubscribe_report(stream)
        self.graph_streams.clear()

    def _supports_graph_descriptor(self, desc) -> bool:
        """Bound distinct routes by the padded size, including dummy/padding rows."""
        return (
            bool(self.bindings)
            and desc.uniform_token_count is not None
            and desc.uniform_token_count > 0
            and desc.num_tokens % desc.uniform_token_count == 0
            and all(0 < desc.num_tokens * binding.top_k <= binding.num_slots for binding in self.bindings.values())
        )

    def prepare_graph_capture(self, graph_manager, needs_capture) -> None:
        if self.dspark_expert_pool is not None:
            dispatch_fn = graph_manager.dispatch
            # Keep the policy local to this target graph manager. Repeated
            # initialization must not add another check to every dispatch.
            if not isinstance(dispatch_fn, partial) or dispatch_fn.func != self.dispatch_graph:
                graph_manager.dispatch = partial(self.dispatch_graph, dispatch_fn)
        # Capture and dispatch must use the same padded descriptor capacity.
        graph_manager._capture_descs = {
            mode: [desc for desc in descs if self._supports_graph_descriptor(desc)]
            for mode, descs in graph_manager._capture_descs.items()
        }
        graph_manager._candidates = {
            key: [desc for desc in descs if self._supports_graph_descriptor(desc)]
            for key, descs in graph_manager._candidates.items()
        }
        # Main also dispatches uniform decode through a request-indexed table.
        # Capacity excludes a suffix; keep the surviving indices unchanged.
        if hasattr(graph_manager, "_decode_descs"):
            graph_manager._decode_descs = {
                key: list(takewhile(self._supports_graph_descriptor, descs))
                for key, descs in graph_manager._decode_descs.items()
            }
        if needs_capture():
            self.device = graph_manager.device
            self.graph_load_stream = torch.npu.Stream(device=graph_manager.device)
            graph_manager._capture_stream = self.capture_stream
            graph_manager.capture = partial(self.capture, graph_manager.capture)
            graph_manager.run_fullgraph = partial(self.run_fullgraph, graph_manager.run_fullgraph)

    def run_fullgraph(self, replay_fn, *args, **kwargs):
        # A prompt tail can replay a decode graph even when has_prefill is True.
        self.full_pool.drain()
        self.full_pool.graph_residency_pending = True
        return replay_fn(*args, **kwargs)

    def capture(self, capture_fn, *args, **kwargs):
        self.has_prefill = False
        self.full_pool.graph_residency_pending = True
        return capture_fn(*args, **kwargs)

    def initialize(self, model) -> None:
        self.bindings = {
            binding.layer_name: binding
            for layer in model.modules()
            if (binding := getattr(layer, "_expert_offload_binding", None)) is not None
        }
        if not self.bindings:
            raise ValueError("expert offload is enabled but found no layers with expert offload bindings")
        for binding in self.bindings.values():
            binding.manager = self
        self.full_pool.allocate(self.bindings.values())
        first = next(iter(self.bindings.values()))
        if isinstance(first.adapter, TieredExpertAdapter):
            if first.options.lookahead or first.options.sparse_pipeline:
                self.prefetch_stream = torch.npu.Stream(device=first.device)
            if first.options.sparse_pipeline:
                self.pipeline = SparsePipeline(
                    self.full_pool, self.prefetch_stream, first.options.lookahead, first.options.prefetch_min_requests
                )
                if first.options.native_sparse_copy:
                    from .native_staging import NativeStaging

                    self.pipeline.native = NativeStaging(self.full_pool)
            if first.options.profile_path and torch.distributed.get_rank() == 0:
                self.profile_path = first.options.profile_path
            logger.info(
                "Tiered expert cache: %d layers, %d/%d slots, lookahead=%d",
                len(self.bindings),
                first.num_slots,
                first.num_experts,
                first.options.lookahead,
            )

    def initialize_dspark_expert_pool(self, runner: NPUModelRunner) -> None:
        """Allocate one optional pool inside the offload loading-memory window."""
        self.dspark_expert_pool = None
        for binding in self.bindings.values():
            binding._uses_dspark_expert_pool = False
        offload_config = runner.ascend_config.expert_offload_config
        protected_positions = offload_config.protected_positions
        suffix_experts = offload_config.suffix_experts
        if protected_positions is None and suffix_experts is None:
            return

        # Import only for enabled pools; router compatibility imports MoE code.
        from vllm_ascend.distributed.expert_transfer.dspark_expert_pool import DSparkExpertPool, supports_router

        layers = [
            layer
            for layer in runner.model.modules()
            if getattr(layer, "_expert_offload_binding", None) is not None and supports_router(layer)
        ]
        if not layers:
            raise ValueError("dspark_expert_pool found no supported target routed expert layer")
        assert protected_positions is not None and suffix_experts is not None
        assert runner.speculative_config is not None and runner.speculative_config.num_speculative_tokens is not None
        assert offload_config.num_device_experts is not None
        self.dspark_expert_pool = DSparkExpertPool(
            runner.device,
            runner.max_num_tokens,
            protected_positions,
            suffix_experts,
            num_speculative_tokens=runner.speculative_config.num_speculative_tokens,
            num_device_experts=offload_config.num_device_experts,
        )
        for layer in layers:
            binding = layer._expert_offload_binding
            binding._uses_dspark_expert_pool = True
            layer.router._expert_pool_binding = binding

    def get_comm(self, binding, moe_config, num_physical_experts):
        # Lazy import avoids an initialization cycle with quantization and routed experts.
        from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl

        comm_key = (binding.layer_name, num_physical_experts)
        if comm_key not in self.comm_methods:
            execution_moe_config = replace(
                moe_config, num_experts=num_physical_experts, num_local_experts=num_physical_experts
            )
            self.comm_methods[comm_key] = AllGatherCommImpl(execution_moe_config)
        return self.comm_methods[comm_key]


def initialize_expert_offload(runner: NPUModelRunner) -> None:
    """Attach the manager and account for the shared pool after native loading."""
    expert_offload_manager = ExpertOffloadManager()
    memory_allocated_before = torch.npu.memory_allocated(runner.device)
    expert_offload_manager.initialize(runner.model)
    if runner.ascend_config.expert_offload_config.wait_admission and torch.distributed.get_rank() == 0:
        expert_offload_manager.reporter = MissReporter(runner.vllm_config.instance_id)
    expert_offload_manager.initialize_dspark_expert_pool(runner)
    runner.model._expert_offload_manager = expert_offload_manager
    # The shared pool is allocated after the parent's loading profiler.
    runner.model_memory_usage += torch.npu.memory_allocated(runner.device) - memory_allocated_before
