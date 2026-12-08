"""Non-invasive overlay for workload-aware KPool indexer TP row sharding."""

from __future__ import annotations

import logging
import os

import torch
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.v1.attention.backend import CommonAttentionMetadata

logger = logging.getLogger("kpool_dynamic_shard_overlay")

_PATCHED = False


def patch_indexer_kpool() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    from vllm.config import CUDAGraphMode
    from vllm_ascend.attention import indexer_kpool as ik

    min_rows_per_rank = int(os.environ.get("KPOOL_SHARD_MIN_ROWS_PER_RANK", "16"))
    min_work_pairs = int(os.environ.get("KPOOL_SHARD_MIN_WORK", str(64 * 1024 * 1024)))

    def dynamic_row_sharding_supported(self, num_rows: int, graph_capture: bool) -> bool:
        return (
            self.tp_size > 1
            and self.pcp_size == 1
            and self.vllm_config.parallel_config.decode_context_parallel_size == 1
            and not graph_capture
            and self.vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL
            and num_rows >= min_rows_per_rank * self.tp_size
        )

    def dynamic_build_indexer_row_shard(
        self, common_attn_metadata: CommonAttentionMetadata, graph_capture: bool
    ):
        num_rows = int(common_attn_metadata.num_actual_tokens)
        if not self._indexer_row_sharding_supported(num_rows, graph_capture):
            return None
        num_reqs = common_attn_metadata.num_reqs
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1].to(
            dtype=torch.int64, device="cpu"
        )
        query_lens_cpu = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
        if common_attn_metadata._seq_lens_cpu is not None:
            seq_lens_source = common_attn_metadata._seq_lens_cpu
        elif common_attn_metadata.seq_lens_cpu is not None:
            seq_lens_source = common_attn_metadata.seq_lens_cpu
        else:
            seq_lens_source = common_attn_metadata.seq_lens.cpu()
        seq_lens_cpu = seq_lens_source[:num_reqs].to(dtype=torch.int64, device="cpu")

        if num_rows < ik.MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK * self.tp_size:
            work_pairs = int((query_lens_cpu * seq_lens_cpu).sum().item())
            if work_pairs < min_work_pairs:
                return None

        sizes = ik.balanced_indexer_row_shard(
            seq_lens_cpu,
            query_lens_cpu,
            self.compress_ratio,
            self.tp_size,
            min_rows_per_rank,
        )
        if sizes is None:
            return None

        rank = get_tensor_model_parallel_rank()
        start = int(sum(sizes[:rank]))
        stop = start + sizes[rank]
        request_starts = query_start_loc_cpu[:-1]
        local_starts = (start - request_starts).clamp(min=0).minimum(query_lens_cpu)
        local_stops = (stop - request_starts).clamp(min=0).minimum(query_lens_cpu)
        local_lens = local_stops - local_starts
        active = local_lens > 0
        if not bool(active.any()):
            return None
        local_query_lens = local_lens[active]
        active_indices = torch.nonzero(active, as_tuple=False).flatten()
        active_indices_dev = active_indices.to(common_attn_metadata.seq_lens.device)
        tail_trim_dev = (query_lens_cpu[active] - local_stops[active]).clamp(min=0).to(
            device=common_attn_metadata.seq_lens.device, dtype=torch.int64
        )
        local_visible_dev = (
            common_attn_metadata.seq_lens[:num_reqs].index_select(0, active_indices_dev).to(torch.int64) - tail_trim_dev
        )
        block_table = common_attn_metadata.block_table_tensor[:num_reqs].index_select(
            0, active_indices.to(common_attn_metadata.block_table_tensor.device)
        )
        return ik.AscendIndexerKPoolRowShard(
            start=start,
            stop=stop,
            sizes=sizes,
            positions=common_attn_metadata.positions[start:stop],
            cum_query_lens=torch.cumsum(local_query_lens, dim=0).to(self.device),
            seq_lens=(local_visible_dev // self.compress_ratio).to(self.device),
            pool_tail=(local_visible_dev % self.compress_ratio).to(self.device),
            block_table=block_table,
        )

    ik.AscendIndexerKPoolMetadataBuilder._indexer_row_sharding_supported = dynamic_row_sharding_supported
    ik.AscendIndexerKPoolMetadataBuilder._build_indexer_row_shard = dynamic_build_indexer_row_shard
    logger.warning(
        "KPOOL_DYNAMIC_SHARD overlay enabled: min_rows_per_rank=%d min_work_pairs=%d",
        min_rows_per_rank,
        min_work_pairs,
    )
