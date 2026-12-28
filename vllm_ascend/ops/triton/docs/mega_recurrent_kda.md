# mega_recurrent_kda

## Description

GLM-5.3-Flash uses a bounded KDA gate. During MTP3 verification, one Triton program per request and head reads the packed input projection, applies a four-tap causal convolution with SiLU, normalizes Q and K, advances the VK state, and returns a sigmoid-gated RMSNorm result. The unnormalized attention output stays on chip.

For each scheduled token, define `q` and `k` by L2 normalization preserving zero rows, then scale `q` by `dim ** -0.5`. The recurrence uses the following operations.

```text
decay = exp(lower_bound * sigmoid(exp(a_log) * (gate + dt_bias)))
state = state * decay[None, :]
state += outer(sigmoid(beta) * (v - state @ k), k)
u = bf16(state @ q)
output = rms_norm(u, norm_weight, rms_norm_eps) * sigmoid(out_gate)
```

On Atlas A3, each program holds two 64-by-128 tiles in FP32. Splitting on V avoids a transpose. Convolution and recurrence load the history at the previous accepted position before any write. Each token writes a BF16 snapshot to its own page. Only the scheduled prefix is updated, including when the previous accepted width exceeds the current length.

## Parameters

All arguments are required. B denotes requests, T scheduled tokens, H local heads, D head dimension and P = H × D.

| Parameter | Direction | Description | Data type | Shape |
| --- | --- | --- | --- | --- |
| qkv | input | Raw Q, K and V in projection order | BF16 | T × 3P |
| conv_weight | input | Oldest tap first | BF16 | 4 × 3P |
| conv_state | in/out | SD history on the first page of each row | BF16 | pages × 6 × 3P |
| recurrent_state | in/out | Per-token VK snapshots | BF16 | pages × H × D × D |
| gate | input | Decay projection | BF16 | 1 × T × H × D |
| beta | input | Raw per-head beta | BF16 | 1 × T × H |
| a_log | input | Per-head decay scale in log space | FP32 | H elements |
| dt_bias | input | Decay bias | FP32 | P |
| out_gate | input | Output gate projection | BF16 | T × H × D |
| norm_weight | input | Shared RMSNorm scale | BF16 or FP32 | D |
| query_start_loc | input | Exclusive prefix sums starting at zero, ending at T | int32 | B + 1 |
| state_indices | input | Writable physical page IDs per request | int32 | B × 4 |
| num_accepted_tokens | input | Previous accepted width including the bonus token | int32 | B |
| lower_bound | attribute | Bounded sigmoid coefficient | float | scalar |
| rms_norm_eps | attribute | RMSNorm epsilon | float | scalar |
| return value | output | Gated attention projection input | BF16 | T × H × D |

## Constraints

- The GLM dispatcher selects eager, pure MTP3 verification for B from 2 through 16, H = 16 and D = 128. No graph padding, RecoverSSM, PCP or separate input-projection TP. Prefills, mixed batches and other devices use the existing path.
- Each valid row schedules 1 to 4 tokens and has an accepted width from 1 to 4. Page zero is reserved. The scheduler must supply valid, non-overlapping writable pages and a valid source page for each row.
- QKV and beta can share strided projection rows. State pages and index rows may have gaps. The VK matrix and head dimensions are dense. The other inputs are contiguous on the same device.
- Batch size affects the launch grid. The row lengths and page IDs are device values. Head geometry, cache and projection strides, gate bound and norm epsilon specialize the kernel. Changes in layout, pointer alignment or dtype can trigger compilation. The first eligible call compiles lazily on a cold cache. No warmup registration is required for eager execution.

## Origin and Differences

This is an A3 Triton implementation inspired by [CANN MegaRecurrentKda](https://gitcode.com/cann/ops-megakernel/tree/master/models/kimi_k3/mega_recurrent_kda/) and the [OMOK design](https://mp.weixin.qq.com/s/5I2CBwMopPhJw3sRvXYKEQ). It applies fusion within a GLM layer. The 950 Kimi K3 implementation has different projection and replay-state contracts. GLM keeps its packed input GEMM, two-stage gate projections, output GEMM and TP collective. The kernel uses vLLM's physical pages directly and requires no Kimi weight conversion or replay buffers.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mega_recurrent_kda.py
pytest -q tests/ut/models/test_glm5next_kda_dispatch.py
```

The NPU reference runs native causal convolution, recurrent KDA and gated RMSNorm on full rows and compares their causal prefixes. All output and scheduled state elements must pass BF16 rtol and atol of 2^-6. Convolution histories, unscheduled pages, null page and page gaps must match exactly.

## Example

On A3 TP4 with GLM-5.3-Flash, add the following options to the normal serving command.

```bash
--enforce-eager --mamba-ssm-cache-dtype bfloat16 \
--speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
--additional-config '{"ascend_fusion_config":{"enable_mega_recurrent_kda":true}}'
```
