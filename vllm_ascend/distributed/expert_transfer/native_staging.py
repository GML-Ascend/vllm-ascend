# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prevalidated physical copy plans for A3 tiered eager execution."""

from pathlib import Path

import torch


class NativeStaging:
    """Own immutable per-layer scales and cached NZ row descriptors."""

    def __init__(self, pool):
        # The loader already validated padding and row sizes for both the
        # shared execution buffers and the per-layer resident tensors.
        torch.ops.load_library(str(Path(__file__).resolve().parents[2] / "libomok_a3.so"))
        self.plans = {}
        for i, binding in enumerate(pool.bindings):
            slot = i % 2
            weights = dict(pool.buffers[slot])
            names, chunks = [], []
            for name, prepared in binding.host_store.prepared.items():
                target = weights[name]
                pages = [prepared.data, *prepared.extra_data]
                # Unpadded contiguous W8A8 scales fit in a small per-layer
                # table. They are indexed by logical ID even after promotion.
                if name in ("w13_weight_scale_fp32", "w2_weight_scale") and self._dense(target, prepared):
                    scales = torch.empty_like(target)
                    raw = scales.view(torch.uint8).view(binding.num_experts, prepared.expert_bytes)
                    offset = 0
                    for page in pages:
                        raw[offset : offset + page.shape[0]].copy_(page, non_blocking=True)
                        offset += page.shape[0]
                    weights[name] = scales
                else:
                    names.append(name)
                    chunks.append(pages)
            self.plans[id(binding)] = (
                torch.classes._C_ascend.OmokExpertPlan(
                    chunks, [weights[k] for k in names], [binding.resident[k] for k in names]
                ),
                weights,
            )
        torch.npu.current_stream().synchronize()

    @staticmethod
    def _dense(tensor, prepared):
        import torch_npu

        return (
            tensor.is_contiguous()
            and tensor.numel() * tensor.element_size() == prepared.num_experts * prepared.expert_bytes
            and torch_npu.get_npu_format(tensor) in (0, 2)
        )

    def stage(self, binding, stream, cold, hits):
        plan, weights = self.plans[id(binding)]
        # H2D (including prior predictions) and D2D write disjoint logical
        # rows. The compute stream joins the transfer stream before any
        # promotion or GMM can consume the assembled view.
        if cold:
            with torch.npu.stream(stream):
                plan.stage(sorted(cold), [])
        if hits:
            slots, ids = zip(*hits)
            plan.stage(list(ids), list(slots))
        return weights
