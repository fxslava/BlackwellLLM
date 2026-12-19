# Private CPU routed expert contract

Wave 1 design freeze. Engine `62ed0f7b97a7060f8de425408e67fda20a06fd1e`,
Golden `5c473a48e41f3d443486185fecd90946c23e1028`, NVIDIA Qwen4-35B-A3B-NVFP4
`00b1f612ea8c24739c2fc38d010d92ce54349e22`. This is a private decode
operator for one routed row. Keep the public model path closed, the default
build weight-free and the production router unchanged. The lifecycle and
scheduler sections describe the intended interface, not a shipping scheduler.

## Bytes and arithmetic

[Record](../src/core/q4_record.h) and Golden `scripts/check_q4.py::decode`
agree on three independent, contiguous planes per field group. Read the
12 indexed extents via the existing loader. A single expert can span shards
(layer 33, expert 48). No single-file assumption or alignment cast is valid
for a generic input record. Read scalar bytes with memcpy.

| Projection | N outputs | K inputs | Packed byte offset | Block byte offset | Pair byte offset |
|---|---:|---:|---:|---:|---:|
| down | 2048 | 512 | 0 | 1572864 | 1769472 |
| gate | 512 | 2048 | 524288 | 1638400 | 1769480 |
| up | 512 | 2048 | 1048576 | 1703936 | 1769488 |

One record has 1,769,496 raw bytes and stride 1,769,504. Do not consume
the eight padding bytes. Each pair is little-endian FP32
`(input_scale, weight_scale_2)`. Require positive finite scales. Weight
blocks use E4M3FN codes 1 through 126, including subnormals. Validate
before trusting a record, either once at immutable admission or in the
checked operation. Reject nonfinite inputs and results. Discard failed
jobs entirely.

* Generic matrix views have positive N and K, K divisible by 16, exact
  non-overlapping extents, natural element alignment, and row-major order.
  Check size products before indexing. Handle row tile tails and last
  complete 16-element blocks without overreads. Reject partial K blocks.
* Weight byte `r*(K/2)+j/2` uses low nibble for even j. E2M1 bit 3
  supplies sign, including negative zero. Magnitudes in code order are
  `0, .5, 1, 1.5, 2, 3, 4, 6`. Decode each weight as
  `FP32(e2m1 * FP32(e4m3fn[r*(K/16)+j/16] * weight_scale_2))`.
* Follow [activation conversion](../src/kernels/q4_gemm.cu) and Golden
  `scripts/check_q4_stage.py::quantize`. Use IEEE FP32, round nearest
  ties to even, preserve signed zero and gradual underflow. Require
  `g = input_scale >= 512 * FLT_MIN` and finite `(g * 448) * 6`.
  For each group of 16, divide peak magnitude by `(6.f * g)`. Replace
  a rounded zero quotient with 1. Clamp to [2^-9, 448], round to E4M3FN,
  decode and multiply by g to obtain f. Multiply each x by the rounded
  reciprocal `1.f / f`, clamp to [-6, 6], round to E2M1 and restore
  `FP32(code_value * f)`. Keep packed and scale codes available for tests.
* GEMV uses that restored row and decoded weights with FP32 accumulation.
  There is no second input multiplier. Golden `expert_chain` independently
  widens decoded operands for FP64 dots then rounds each projection to
  FP32. For hardware-order diagnostics, Golden `q4_rounding.cu` accumulates
  adjacent pairs by FP32 FMA in lane `(j/2)%32`, then reduces with strides
  16, 8, 4, 2 and 1. Neither diagnostic permits a lower precision serving
  accumulator.
* [Forward](../src/core/q4_forward.h) prepares gate and up from the same
  routed activation. Share conversion only when the two input scales
  match. Their weights, local scales and partial sums remain independent.
  Compute `(gate / (1.f + expf(-gate))) * up` in that order. Convert
  the resulting 512 values with the down input scale, then run down.
* Preserve top-eight IDs and scores. Validate the entire row before any
  submission as [ExclusiveExperts](../src/core/q4_offload.h) does. Each
  branch returns an unweighted FP32 down vector. Start routed output at
  zero and accumulate `score[original_rank] * down` once per selected ID
  in ascending expert ID order, including GPU contributors. No worker
  writes a shared accumulator. No partial publication on error. Shared
  expert, residual and subsequent layers remain downstream engine work.

## Execution design

Use an ISA-neutral checked entry, scalar reference and a separately
targeted SIMD implementation. Gate SIMD by CPUID and OS vector state
before entry. Keep activation preparation separate from packed row dots.
Prepare at most two 2048-float gate/up rows and one 512-float down row.
Stream packed weights and scale bytes, unpack in registers, reuse the
activation across a small output row tile and defer horizontal reduction
to the end of each row. Keep the 512-element intermediate local. Benchmark
the shared-input path against independent preparation before enabling any
more extensive fusion. Never expand the bank into another permanent format.

Use a bounded persistent pool. Compare one worker per expert, multiple
workers on disjoint output row ranges, sequential work and several
independent teams. A team shares prepared read-only input. Gate and up
for each row must be ready before its SwiGLU. All intermediate values
required for each 16-element scale group must be complete before down
preparation. All down rows depend on the complete prepared intermediate.
Use fixed row partitions, no cross-worker reduction within a dot and no
blocking nested work submitted to a saturated pool. Retain owner and DMA
dispatch capacity. Choose team sizes by measured end-to-end latency.
Keep ownership and work distribution independent of the model-specific
record adapter for other formats and dimensions.

## Ownership and asynchronous handoff

The baseline [cache](../src/core/moe_storage.cpp) has one engine owner.
`acquire_record` can migrate a record, and `swap_in` overwrites its old
RAM buffer with a victim or frees it. A prior residency query cannot
guarantee pointer validity. Keep a single authoritative cache.

1. The owner acquires a read lease by (layer, expert) only when healthy,
   exclusively in RAM and stable. Reject disk-only, missing, moving or
   GPU-owned records. The lease pins the actual immutable byte extent.
   Exclude migration of that key until the final reader leaves. Independent
   keys may still move. Never hand a copied bank to a worker.
2. Submit the lease with an owned or equivalently pinned input row,
   route identity, cancellation state and result handle. Workers may only
   read immutable data and write private output. No cache, CUDA or router
   calls from a worker. Cancellation must drain running users before
   storage reuse. Propagate exceptions, stop accepting on shutdown and
   join workers. A cancelled or failed row cannot reach the collector.
3. On the owner, join completions before reduction. Account for CPU usage
   separately from GPU hits, misses, slot age and DMA bytes. Count a route
   once across retries. A successful CPU execution must preserve RAM
   ownership. Keep submission counters distinct from completion counters.
   Drain before reset or generation rollover. Any future stale generation
   must be rejected before publication.

The generational session should expose the following owner-side data.
The snapshot informs estimates. Recheck under lease or slot reservation
at submission.

| Interface | Required data |
|---|---|
| Inspect key | layer, ID, generation, RAM/VRAM/transition, ready event, active readers, protected slot state |
| Estimate | CPU time by worker count, cache state and concurrency, GPU resident time, host staging, H2D, victim wait and D2H, simultaneous DMA slowdown |
| Inspect resources | free workers and team sizes, available GPU slots, outstanding transfers, earliest independent readiness |
| Record usage | route frequency, last use, backend, completion status, predicted reuse and avoided eviction cost |
| Submit and join | immutable lease or reserved GPU slot, generation, original route rank and score, input lifetime, completion event or future, cancellation and result lifetime |

Measure from router and input readiness to the ordered routed join. A
migrated GPU task waits for both slot safety and transfer completion.
CPU and resident GPU work may run independently within this interval.
A protected slot is unavailable for eviction. Report activation transfers
separately. Do not count unrelated decoder layers as overlap, and do not
infer a policy from isolated kernel throughput.

## Acceptance

Follow [the existing test matrix](testing/qwen4-test-matrix.md). Require
exact dequantized values, exact activation codes and scale bytes for
identical inputs, exact IDs, finite values and deterministic collection.
For every nonzero reference row use relative L2 below 1e-5 **and** max
absolute error below 2e-5 times absolute reference peak plus 1e-6.
An all-zero reference requires numeric zero. Apply to individual projections,
the connected chain and weighted output. Record first divergent block
and input if reduction order moves a value across a later quantization
boundary. Keep the original result visible and the failed gate closed.
