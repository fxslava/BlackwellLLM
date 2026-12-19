# Hybrid routed expert verification

Frozen before implementation on Engine 84564f0 / Golden 6890ab6,
CPU 8fd24fc / 62dc296, revision 00b1f612ea8c24739c2fc38d010d92ce54349e22.
This plan extends the [decoder and migration matrix](testing/qwen4-test-matrix.md)
and CPU 8fd24fc docs/cpu_expert_verification.md. Planned checks are not
evidence of a pass. Public generation remains NO-GO.

## Numerical acceptance

* Preserve exact top-eight IDs, order, index choices and original rank-to-score
  mapping. Compare router logits within absolute 2e-5 and scores within 2e-6
  against independent references. No score modification in dispatch. Check
  that every ID contributes exactly once in ascending ID order. Start from zero,
  use individual unweighted FP32 down rows and the existing weighted join.
* Require finite inputs and outputs. For every nonzero reference row compute
  errors in FP64 and require **both** relative L2 < 1e-5 and max absolute error
  < 2e-5 times absolute reference peak + 1e-6. All-zero references require
  numeric zero. Apply to gate, up, product, down, weighted, joined, layer,
  hidden and complete logit rows. Require exact weight decode and exact
  quantization codes, scale bytes and restored values including signed zero
  for identical inputs. Preserve bitwise GPU-only synchronous vs asynchronous
  control and bitwise repeats with identical assignments and arithmetic,
  including reversed completion order.
* In Golden extend Q4Stage, check_q4_stage.py and existing decoder replay.
  Compare GPU control, CPU-only routed rows where eligible, fixed and dynamic
  against one another and independent references. Retain independent FP64
  dots rounded to FP32 for expert diagnostics. Include zero, sparse, dense,
  split-shard (33,48) and real decoder inputs across layers and contexts.
  Run the unchanged ordered 1812 checks for [9707,11,1879,0] including all
  248320 logits per position. Keep portable NumPy diagnostics separate.
  Compare uninterrupted, ragged, forced last token, reset and abort at layer 39
  then retry. Check committed KV, selections, histories and tails. Extend to
  the existing text, code and multilingual replay (21+28+18 steps).
* Log first failure by sequence, position, layer, route, projection and block,
  worst errors, route changes and first changed discrete decision. Recheck
  quantization on identical product inputs to localize differences. Captured
  input replay cannot qualify a failing uninterrupted comparison.

## Engine synthetic ownership

The suite owner extends existing hosts only. Preserve draft guards, synthetic
inputs, deterministic synchronization and small temporary fixtures. Keep
shared regressions active with drafts OFF. No checkpoint reads in Engine.

| Existing host | Required checks |
|---|---|
| moe_config, offload_pool, moe_router | Public guards, rejected duplicates and invalid route before work, ties, capacity exact and one byte short, generation rollback, committed position and histories after retry |
| moe_ffn | Retain CPU scalar, ISA dispatch and SIMD checks. Vary equal and distinct input scales. Check shared preparation, cancellation before and during jobs, stopped/occupied workers, bounded admission, worker failure, drain and successful retry, no nested starvation |
| moe_storage CPU | Deterministic assignments, all-hot and all-cold, migrating and leased records, mixed IDs and scores, queue pressure, ties, deadline and tail changes, fixed caps and GPU fallback. Compare dynamic estimates against bounded enumeration under the same cost model |
| moe_storage CUDA | One-slot and constrained pools, competing same-key migration rejected, unrelated migration during CPU read, exclusive ownership, payload conservation, no false promotion, access history, generation and event protection, DSV2 regression |
| moe_storage CUDA and moe_ffn | Single activation readback and batched result upload when needed, no hybrid copies on GPU-only rows, sentinels and repeated buffer reuse after completion. Perturb finish order. Fail allocation, cancel or inject failure at input transfer, worker, GPU migration, compute, result copy and precommit. Check no partial publication, drain, reset, shutdown, retry and forward progress |

Run separate disconnected draft and default Release builds, the
[existing selections](../.claude/skills/q4-test-maintenance/SKILL.md) and serial
integration. Record discovery, counts, skips, logs, paired revisions and dirty
state. Run focused host ASan, race instrumentation where supported and CUDA
memcheck and synccheck serially. Repeat deterministic contention, failure and
drain tests if race instrumentation is unavailable. Unsupported instrumentation
is not a clean sanitizer result. Missing, empty or skipped checks cannot pass.

## Connected decision record

Golden owns timings and real inputs. Freeze calibration separately from held-out
text, code and multilingual prompts. Match model, forced IDs, residency reset,
warm-up, memory budget and timing boundaries for asynchronous GPU, CPU-first,
fixed and dynamic. Reproduce the 104.1 ms warm baseline under matching conditions
before claiming speedup. Report raw counts and repeated unprofiled decode P50,
P95, tokens/s and first-token timing separately from traced layer decomposition.
Require repeatable held-out decode improvement and no P95 regression for the
respective speed and tail gates. Report inconclusive results as NO-GO for release.

Reconcile CPU + GPU route counts, completed migrations and bytes. Measure CPU
and GPU lateness, queue, transfers, join, critical resource, peak budgets and
overlap by dependency timestamps. Exclude overlapping work from additive totals.
Record separate decisions for execution, activation transport, assignment,
ownership, connected parity, persistent state, speed, tail, memory/concurrency
and maintainability/DSV2. Require independent implementation reviews and final
architect review before checkpoint.

## Local validation

Validated the reviewed working tree on Windows, Ryzen 5 7500F and RTX 5070.
MSVC 14.43, CUDA 13.2, Release. The default configuration has no Golden path
and drafts OFF. The draft build is isolated in out/build/q4-verify.
No selected test skipped.

| Selection | Passed |
|---|---:|
| Default CPU / CUDA / serial synthetic integration | 29 / 14 / 13 |
| Draft CPU / CUDA / serial synthetic integration | 50 / 38 / 13 |
| Q4CudaMigration, Q4CudaOffload, Q4CpuOffload repeated ten times | 160 |
| Compute Sanitizer memcheck Q4Cuda* and MoeStorage | 28, zero errors |
| Compute Sanitizer synccheck Q4Cuda* | 25, zero errors |

Local logs are out/hybrid-*.log. The MSVC host ASan probe under
out/cpu-asan exercises real team, SIMD and lease code with a host-only block
fixture. It passed 224 valid batches, 24 cancellations, 24 bad records,
384 shape/alias rejections and 24 single jobs, with 1,408 completed expert
rows. MSVC rejected /fsanitize=thread (D9002). Repeated contention and
drain checks supplement this gap. No live device loss was induced.

Golden HYBRID_REFERENCE.md records 192 routed experts on six layers and
four positions, plus four split-shard probes. All 784 quantizer comparisons
passed. The independent ordered four-position decoder reported zero
failures. CPU-first, fixed-four and dynamic each reproduced the synchronous
capture exactly in uninterrupted, split and abort/retry execution. The
longer held-out results and limitations are recorded separately in the
[handoff](handoffs/qwen4-drafts.md).

## Superseding short-context results

Use the [short-context acceptance record](handoffs/qwen4-drafts.md)
and Golden GENERATION_RESULTS.md for the corrected model. The first
approval above concerned the earlier arithmetic path. Do not extrapolate
the former bitwise agreement to the sigmoid gate. The new t2/L6 expert
143 CPU vs GPU and t3/L0 expert 111 FP64 differences block parity.
