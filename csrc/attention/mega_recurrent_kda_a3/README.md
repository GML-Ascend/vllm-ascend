# GLM-5.3-Flash KDA on Atlas A3

This optional prototype targets single-node TP4 with 16 local heads, dimension 128,
BF16 SD convolution and VK caches, mHC and eager MTP3 verification. The default
configuration does not load either shared library.

## Build and run

Activate the same environment used by the vLLM Ascend worker. Source CANN first.
The reference build uses CANN 9.2.1, torch-npu 2.10.0.post7 and dav-2201.
Run from an editable vllm-ascend checkout with its standard operators already built.

```bash
bash csrc/attention/mega_recurrent_kda_a3/build.sh
python3 -m pytest -q --noconftest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mega_recurrent_kda.py
torchrun --standalone --nproc-per-node=4 benchmarks/benchmark_omok_kda.py
```

The build installs `libmega_kda_a3.so` and `libomok_a3.so` together in
`vllm_ascend/`. Pass an output directory as the first argument to target
a separate plugin installation. Rebuild when switching CANN or torch.
Use the following options with the GLM launcher, merging with any existing
expert offload settings in the same JSON object.

```bash
--tensor-parallel-size 4 --enforce-eager \
--speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
--additional-config '{"ascend_fusion_config":{"enable_omok_kda":true}}'
```

The extension is required when the model selects this path. Keep
`enable_mega_recurrent_kda` disabled for an unambiguous comparison against
the original path. If both flags are enabled, normal dispatch can still select
the separate Triton kernel when OMOK declines a batch.

## Execution and state ownership

- One AIV block owns a request and head for up to four consecutive tokens.
  The 191 KiB arena holds the FP32 state, dot product workspace, BF16 state
  snapshot, activation ring and weights. The convolution, SiLU, Q/K
  normalization, bounded decay, beta and recurrent update run in one
  dispatch. The state stays in FP32 between tokens, with one BF16 VK
  snapshot per scheduled token.
- Pass valid disjoint page lists with slot zero reserved. The previous accepted
  count selects both the history offset and the input state even on a short
  final step. Only the first page owns the six convolution rows. Page and row
  strides are in elements. No host read of device metadata is needed.
- Full batches of 1 and 4 requests use a layer-local NPU graph after one
  eager warmup. Capture runs on a side stream with zero-length rows. A shared
  graph pool requires serial layer execution and stable model weights. Each
  replay copies new input activations, mHC tensors, query boundaries, page
  tables and accepted counts into graph-owned buffers. Budget HBM and
  warm up both shapes before measuring. A change of cache addresses triggers
  recapture.
- The graph spans mHC, input normalization, the merged QKV/beta/f/g projection,
  both gate projections, the AscendC operator, gated RMSNorm, output projection
  with its TP collective, and post-attention/pre-FFN mHC and normalization.
  The first three consecutive dense KDA layers also execute their FFNs
  and associated collectives in one shared replay when there is no KV
  transfer connector or intervening auxiliary output. Each layer gets
  separate live page indices. Other eligible layers use a graph per layer.
  These operations still use multiple device kernels. Expert residency,
  routing, MoE, MLA and draft execution remain outside the graph.
- Pure MTP3 batches up to 16 requests outside the captured shapes run the
  fused operator directly. Mixed, prefill, larger and unsupported batches
  follow regular dispatch. Sequence parallelism, PCP and RecoverSSM are
  outside this prototype. The TP smoke test uses synthetic BF16 weights and
  RMSNorm. Use an actual checkpoint for end-to-end performance and accuracy.
- The extension exposes `fuse_norm=True` for kernel experiments. The model
  explicitly calls it with `False` and reuses the original gated RMSNorm in
  the graph. Fusing the last reduction can change BF16 rounding and greedy
  generation. Compare task accuracy separately from cache correctness.
