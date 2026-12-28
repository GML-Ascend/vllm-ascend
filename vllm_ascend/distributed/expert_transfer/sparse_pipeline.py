# SPDX-License-Identifier: Apache-2.0
"""Sparse decode in the full pool's native, logical expert order."""

from __future__ import annotations

import torch

from .expert_weight_transfer import TorchExpertTransfer


class SparsePipeline:
    """One outstanding next-layer prediction. No speculative residency changes."""

    def __init__(self, pool, stream, budget, min_requests=0):
        self.pool = pool
        self.native = None
        self.stream = stream
        self.min_requests = min_requests
        self.max_budget = budget
        self.budget = 0 if min_requests else budget
        self.pending = None
        self.previous = None
        self.active = False

    def begin_batch(self, requests: int) -> None:
        """Count live requests, never MTP rows or padded tokens."""
        if not self.min_requests:
            return
        # Enter at the configured width. Hysteresis avoids thrashing while
        # requests arrive and finish near the threshold.
        if requests >= self.min_requests:
            budget = self.max_budget
        elif requests <= self.min_requests // 2:
            budget = 0
        else:
            return
        if budget != self.budget:
            self.drain()
            self.budget = budget
            for binding in self.pool.bindings:
                binding.policy.recent.fill(0)
                binding.policy.history.clear()
                binding.policy.last = set()

    def drain(self):
        if self.active:
            self.stream.synchronize()
            self.active = False
        self.pending = self.previous = None

    def _stage(self, binding, slot, host_ids, hits=()):
        self.pool.owners[slot] = None
        self.active = True
        if self.native is not None:
            return self.native.stage(binding, self.stream, host_ids, hits)
        TorchExpertTransfer.copy_experts(
            binding.adapter,
            binding.host_store,
            self.pool.buffers[slot],
            tuple((e, e) for e in sorted(host_ids)),
            binding.device,
            resident_weights=binding.resident,
            resident_loads=hits,
            stream=self.stream,
        )
        return self.pool.buffers[slot]

    def prepare(self, binding, selected):
        # The caller's blocking route D2H fences both previous consumers of
        # these buffers. Host loads and predictions share one FIFO.
        layers = self.pool.bindings
        index = layers.index(binding)
        slot = index % 2
        staged = set()
        if self.pending is not None:
            target, predicted = self.pending
            self.pending = None
            if target is binding:
                staged = predicted
        resident = binding.slot_to_expert
        cold = selected.difference(resident)
        hits = tuple((i, e) for i, e in enumerate(resident) if e in selected)
        assembled = self._stage(binding, slot, cold - staged, hits)
        compute = torch.npu.current_stream(binding.device)

        # Only admit demanded rows hotter than a victim. Copy from the
        # assembled view *after* the old slots have been read. MoE and
        # promotion both read immutable logical rows.
        policy = binding.policy
        source = self.previous if self.budget and index else None
        order, promotions = policy.observe_sparse(resident, selected, cold, staged, source)
        compute.wait_stream(self.stream)
        if promotions:
            TorchExpertTransfer.copy_experts(
                binding.adapter,
                binding.host_store,
                binding.resident,
                (),
                binding.device,
                resident_weights=assembled,
                resident_loads=promotions,
                stream=compute if self.native is not None else self.stream,
            )
            binding.slot_to_expert = order
            binding.mapping.update(order)
        self.previous = selected
        if self.budget and index + 1 < len(layers):
            successor = layers[index + 1]
            predicted = successor.policy.forecast(selected, successor.slot_to_expert, self.budget)
            if predicted:
                self._stage(successor, 1 - slot, predicted)
                self.pending = (successor, predicted)
                successor.policy.issued += len(predicted)
        return assembled
