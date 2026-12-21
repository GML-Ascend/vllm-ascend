# Packed Q/K normalization for chunk KDA

GLM-5.3-Flash prefill splits a packed convolution output into Q, K and V.
Each token spans three projections. Making Q and K contiguous before FLA
copies both projections, then Prepare normalizes each head. The Triton
wrapper `chunk_kda_qk_norm` combines each copy with normalization in one
pass. It leaves the projection and the recurrent decode path unchanged.

## Contract and fallback

- The wrapper reads one NPU BF16 view of shape `[1, S, 16, 128]` with
  token, head and channel strides `[6144, 128, 1]`. Q and K can have
  different storage offsets. The output is a new contiguous BF16 tensor.
- Each row uses `x / sqrt(sum(x * x) + 1e-6)` with FP32 accumulation.
  The last tile masks invalid rows. Neither the input nor the state is
  modified by normalization.
- Dispatch requires the A3 capability, Triton, 2176–16384 tokens, BF16
  V and gate, FP32 sigmoid beta and VK state, a gate lower bound of −5
  and host sequence and chunk metadata. The bounds limit extra launch
  overhead for short requests and exclude untested longer requests.
- The KDA caller turns off FLA's internal Q/K normalization only after
  normalizing both inputs. Other inputs and callers keep their original
  paths. Set `--additional-config '{"enable_chunk_kda_qk_norm":false}'`
  at startup to restore the original path for all workloads.

## Preserving the FLA algorithm

The workload is the local head count times the sum of the per-sequence
chunk counts, with 64 tokens per chunk rounded up independently. At 4096
or more chunk-head pairs, call the combined FLA forward operator. Below
4096, disabling internal normalization can select a different algorithm.
Call Prepare, H and Finalize explicitly with inference-only intermediates,
BSND output and V-first state. If the package lacks a stage, keep the
original in-kernel normalization for that workload.

## Launch and validation

One program per vector core strides over tiles of 64 complete head rows.
The grid uses worker-initialized device properties. Head count, width,
token stride and tile size are compile-time constants. The row count is
a runtime scalar excluded from specialization. Q and K share the same
kernel and no additional warmup plan is required. The first eligible call
may compile the kernel on a cold cache.

The single-card test `test_chunk_kda_qk_norm.py` checks the packed input
against an FP32 reference with BF16 tolerances, including zero rows,
nonzero offsets and a partial tile. It compares output and final state
for both FLA paths with independent initial-state copies. For timing,
warm up each path, alternate the opt-out and default paths on the same
packed inputs, and include all contiguous copies and stages in the NPU
event interval. Check compilation counts separately from steady-state
latency when varying the token count.
