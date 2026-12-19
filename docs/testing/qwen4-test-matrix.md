# Private Q4 acceptance matrix

Starting pair `4148371` / `7d6d85b`, model `00b1f612ea8c24739c2fc38d010d92ce54349e22`.
This is the test plan for the [operator contracts](qwen4-fusion.md).
The [handoff](../handoffs/qwen4-drafts.md) records actual runs and their scope.
The test-suite owner maintains the existing synthetic hosts, helpers, registration and filters.
Kernel owners supply equations, view bounds, legal aliasing and stream dependencies before changing code.
Golden owns reference code, tokenizer vectors, weights, staged plans and real comparisons.

## Extend existing validation hosts

Paths abbreviate `tests/validation/test_<host>.cpp`. The middle column describes starting coverage.
The right column lists obligations to check as each path becomes available.

| Host | Existing evidence | Required extensions |
|---|---|---|
| moe_ffn | Packed low/even nibble, all codes, two groups, FP32 accumulation, rejected views and invalid scale recovery | Activation M=1 and multiple rows, K=16/32/512/2048, reject unpadded tails, exact FP8 scale bytes, FP4 signs including −0, all midpoints and neighbors, saturation, zero group, tiny scale and nearest reciprocal boundary. Compare unpacked FP32 and subsequent GEMM with unit activation multiplier. |
| rmsnorm | Direct, in-place, unit offset, partial alias refusal, disjoint static four-stream permutation | Distinct tokens and streams, asymmetric BF16 projections, round-to-nearest-even boundaries, zero input, RMS axis and epsilon, gate and mix before reduction, residual from original streams, block injection and final collapse independently. |
| embedding | Raw bytes, file switching, range errors and two-token history across splits and rewind | First two positions, reset and EOS, repeated and extreme valid IDs, all hash heads with integer overflow and modulo probes, part transitions, FP8 scaling, projection and injection. Split across convolution history boundaries. |
| rope, full_attention_chunk | Partial rotation, untouched suffix, batched dense attention vs row sweep and FP64 | Index Q/K split, raw key group means before normalization, absolute group and query positions, causal groups, valid IDs and padding. Exercise prefix lengths 1, 3, 4, 5 and 2047–2052, including group completion, selection overflow, ties and future keys with larger scores. Compare incremental cache contents and replay. |
| moe_router, moe_storage | Stable ties, invalid rows, grouped dispatch, one-slot consumer drain, cancellation, retry, LRU and padding | Retain shared ExpertCache. Exercise repeated IDs across rows, changing routes, stale-slot reads and a delayed final consumer. Compare one-slot and resident execution, ownership counts, host reads and writebacks. |
| moe_config, offload_pool | Public refusal, joint intervals, planner overflow, cursor rollback, pool allocation failure, capacity, exhaustion and retry | Reject incomplete ranges before writes. Inject failures at each new allocation and transfer boundary where supported. Verify committed cursor and all mutable caches after cancel, reset and successful retry. |

Use `Q4Cpu*` and `Q4Cuda*` for new private cases behind `BLACKWELL_Q4_DRAFTS`.
Keep shared regressions active with drafts off. Use deterministic synthetic inputs and existing CUDA fixtures.
Check null, short, oversized, unaligned, overflowing and partially overlapping views before enqueue.
Check legal exact aliases against disjoint results and verify immutable inputs and surrounding sentinels.
For explicit stream APIs, order producer, operation and consumer on the caller's nonblocking stream.
Read device status only after completion, reject invalid results and retry on the same buffers.
Keep existing exclusive-cache consumers on the legacy stream until explicit cross-stream fencing passes review.
Compare batched execution byte-for-byte against the same operator run rowwise for identical reduction order.

## Independent Golden ladder

1. Verify all metadata and four finalized shards by size and SHA-256. Match headers to all indexed keys, offsets, dtypes, shapes, bounds and file identity. Reject missing or partial inputs.
2. Verify weight decoding against independent numeric types and activation codes against the pinned ModelOpt path. Check input, local and global scales separately, including wrong-direction negative controls.
3. Use `check_q4_stage.py` Layer0, Ple and Both. Require exact expert IDs, logit errors ≤2e-5 and score errors ≤2e-6. Preserve the existing HC norm probe bound of 2e-6 × (1 + |actual|). Explicit PLE reads require exact bytes and scaled values. These probes alone cannot validate trained HC or PLE.
4. Compare connected intermediates at every scale conversion, injection, route, branch and ordered residual join. Localize the first mismatch before downstream comparisons.
5. Cover layer 0 linear attention, layer 1 PLE and layer 3 full attention individually. Compare hidden outputs and state, including convolution and recurrence.
6. Exercise real layer 33 expert 48 across shards 3 and 4 plus distinct layers. Require the split record reader and all down, gate and up outputs against independent FP64 dots. For each nonzero reference row require relative L2 <1e-5 and max absolute error <2e-5 × reference peak + 1e-6. This is projection coverage only.
7. Replay multiple tokens as single prefill, ragged chunks and forced decode. Compare causal selections, raw tails, KV, histories and state after each commit. Test cancellation, reset and replay from a retained prefix for non-rewindable state.
8. Run the internal multi-layer prefix through the first full-attention layer with hot and one-slot cache variants. Validate peak device, host and pinned usage, including the 1,536 MiB free device reserve. Keep public entry points closed.

Pin precision and per-intermediate thresholds before accepting new comparisons. Reject nonfinite results.
Require exact discrete choices on unambiguous rows and document any policy for exact ties separately.
Retain an unfused path for three-way comparisons with Golden. Measure connected traces, launch counts,
traffic, temporary allocations, registers, occupancy and graph replay before accepting a fusion.
Separate acquisition, operator, decoder, replay, fusion, internal execution and public release decisions.

## Run evidence

Follow [Q4 test maintenance](../../.claude/skills/q4-test-maintenance/SKILL.md) and Golden's README.
Keep the normal build disconnected, drafts off and Golden empty. Use the separate draft verification build.
Run both CPU and GPU selections, the existing synthetic integration label, memcheck on
`Q4Cuda*.*:MoeStorage.*` and synccheck on `Q4Cuda*.*`. Serialize GPU work. Check discovery,
exit status, completed case counts and sanitizer error summaries. A missing, empty or skipped
requested case cannot pass. Record engine and Golden HEADs and local changes, model revision,
layer, tensor selection, shapes, seed or deterministic input IDs, execution mode, reference precision,
acceptance criteria, worst absolute and relative L2 errors, selection agreement and first failure.
Store real verification artifacts only in Golden.

## Session Q4 decoder acceptance

Frozen before implementation at 01ffbca / eefb267. Extend Q4CpuNgram,
Q4CudaPagedKV, Golden Q4Stage.Ngram and the same opt-in Q4Stage host.
Use [9707,11,1879,0] unpadded. Gate A checks multilingual and EOS hashes,
bytes and projection, first-touch and repeated ranges, cancellation,
reinit, eviction and ordered DMA. Report OS I/O separately from physical reads.
Gate B checks HC inputs and joins, PLE, attention, index IDs, both expert
branches and output, especially layers 0/1/3/33/39. Gate C checks t0.
Gate D uses t0..2 then forced t3, completing the first index group. Compare
all four positions and 248320 logits per position. Require finite values,
exact choices and top-eight order, relative L2 <1e-5 AND maximum absolute
error <2e-5 times reference peak + 1e-6 for every continuous row, plus
router maximum 2e-5 and score maximum 2e-6. Require byte-exact uninterrupted
vs split after reset and after injected failure at the last layer.

Keep portable NumPy and independent ordered FP32 reports separate. The
second diagnostic was added after the portable mismatch to distinguish
rounding effects at discrete FP4 boundaries. It changes no tolerances.
Captured-input localization never qualifies as uninterrupted parity.
Retain existing long-context selection probes. Four rows alone cannot
verify ranking between multiple complete groups. Never infer upstream
serving precision or public readiness from a hardware-order match.

### Portable follow-up

Preserve the frozen inputs, reference, exact choices, finite checks, per-row
bounds and all 1812 comparisons. Run the unchanged default q4_decoder.py
against out/q4-portable, produced by BLACKWELL_Q4_NUMPY=1 in Q4Stage.Decoder.
Run --ordered separately against out/q4-decoder from the default session.
Never mix captures across policy, model or input. Preserve the earlier
cross-policy failure for diagnosis. Recheck reset, split, cancellation,
retry and complete top-eight order. Test PortablePanelAndWideAccumulatorRounding
in the existing Q4CudaGemm host, including rejection beyond the four-token
context. A portable pass applies to the tested arithmetic policy only.

## Generational migration acceptance

Frozen before implementation against the ordered control on Engine 62ed0f7
and Golden 5c473a4. All original numerical limits and public guards apply.

| Existing host | Acceptance |
|---|---|
| Q4CpuDecoder, Q4CpuOffload | Exact budget, pinned cap and one-byte short rejection. Generation depth 0/1/2, stable frequency and recency, sequence reset, duplicate promotion, deadlines, stale handles and backpressure. |
| Q4CudaMigration in moe_storage | No lease reentry. Persistent hits across layers and tokens, single and undersized pools, protected fallback, chronological victims and all payload bytes. Inject after save, upload, consumption and before commit. Fail allocation, cancel and retry, verify owners and unchanged source reads. |
| MoeStorage and existing regression filters | Keep disk, synchronous exclusive and public guards. Run both draft and weight-free Release selections, serial integration and focused Compute Sanitizer. |
| Golden Q4Stage.Decoder | Preload once. Check aligned bytes including split (33,48). Replay text/code/multilingual, 21+28+18 steps, each sequence cold. Require bitwise IDs, scores, index IDs, every layer output, final hidden and complete logits against synchronous controls. Reconcile hits, victims and stride bytes against q4_routes.py per access and totals per sequence. |
| Golden ordered oracle and lifecycle | Rehash shards, run unchanged independent four-row reference, require all 1812 comparisons. Replay uninterrupted, split, abort at layer 39, retry and reset. Keep NumPy diagnostic separate. |
| Golden timing and CPM | Time identical tokens with post-range logits comparison. Separate first run from repeats and unprofiled from profiled. Require four prefill and four decode ranges, correlated event dependencies, 960 expert GEMMs per step and exact critical-path wall sum. Never add overlapping union times. |

One-slot fallback is a correctness stress test. Policy selection uses
observed demand history only. Offline optimal is a bound, never a dispatch input.

## Short-context generation freeze

Baseline 8452d97 / 0a77427 after fast-forward, pinned model 00b1f612.
Use the hybrid verification and both arithmetic gates above unchanged.
Architecture and test-owner reviews required before local checkpoints.
Extend existing validation hosts and the external Q4Stage.Decoder only.
Use explicit draft builds, disconnected defaults and serialized GPU runs.

| Gate | Required observations |
|---|---|
| A | Four-token ordered replay 1812 checks. Compare independent NumPy separately. Compare full finite teacher-forced logits, exact greedy/top-eight, routes, selection and layer states. First different layer and discrete choice must be reported. |
| B | Native segmented Qwen4 text, no automatic BOS. Verify roles, literal delimiters, Unicode, multi-turn continuation, system message, both EOS IDs, stop, cancellation, retry and exact stream. Never infer public compatibility from token IDs. |
| C | One sequence with total capacity 384. Account for committed history, prompt including formatting and maximum new tokens before mutation. Test 16 + 32, 64 + 64, 128 + 128 and 256 + 128, exact fill and overflow by one. EOS ends free generation early. Count only observed positions. |
| D | Compare split and uninterrupted state, reset, interrupted prefill and decode, retry, allocation failures, residency conservation, bounded host, pinned and device memory. Record latency distribution and busy time separately from parity runs. |

For numerical comparisons accumulate errors in FP64. For every nonzero
reference row require relative L2 < 1e-5 **and** maximum absolute error
< 2e-5 times absolute peak + 1e-6. All-zero rows require zero. Router and
score limits are 2e-5 and 2e-6. Require exact discrete choices, lower ID
first on ties, exact quantization for identical inputs and exact repeat
streams. Compare CPU-first with GPU-only and dynamic under identical
conditions. No comparison can promote a failed independent gate.

Smoke v1 uses reasoning effort off, greedy and at most 12 selections
including EOS. Score seven exact trimmed answers with EOS (BLUE, cobalt,
3, 42, compact true JSON, China in Chinese, Mira). Require 7/7 for
each policy. Measure target-token NLL, greedy agreement, top-eight and
distribution changes independently of smoke scores. This is a local
regression suite. Neither ordered replay nor the smoke suite establishes
native BF16 serving parity. Unmeasured paths remain gated.

## Precision rerun

Retain every short-context bound above. Extend the existing CPU GEMV
host with a widened cancellation-sensitive sum. On a nonblocking CUDA
stream check the FP32 routed product, E4M3 bytes, packed E2M1 nibbles
and restored down input against host results. Rebuild the external CPU
adapter. Check both the old L6/E143 activation crossing and the L0/E111
gate/up rounding case. Require the FP64 reference, both four-token
controls, all mixed-policy lifecycle checks and fresh connected GPU
controls. Keep the native BF16 comparison separate and use the same
numeric and discrete gates on its cached first chat and all 21 teacher
logit rows. Demand all seven trimmed answers plus EOS for every policy.
Never substitute cross-policy reproducibility for independent accuracy.

## BF16 private selection

- Preserve ordered captures and NumPy diagnostics. Reject ambiguous
  flags and mismatched or stale arithmetic tags. A BF16 descriptor
  remains fixed for the session even through policy changes.
- Require the same strict row limits and exact route, index and ranking
  comparisons against the cached native reference. Report promoted
  NumPy separately. Keep every failure visible and the public guard in
  place for any failed quality or native check.
- Require the original seven exact trimmed answers with EOS, full
  UTF-8 streams, 12 exact free runs across modes, all teacher logits,
  reset, cancellation, retry and the existing 384-position admission.
- Verify weighted accumulation in ascending order, BF16 multiplication
  and addition, GDN epsilon and small magnitudes, PLE status, rounded
  probabilities, rotary casts and the local-scale expert epilogue.
  Repeat the original draft-off regression checks and sanitizers.

## Isolated QSA work

See the [QSA contract](../QSA_CONTRACT.md) and
[private handoff](../handoffs/qwen4-qsa.md). Golden QSA_TESTS.md freezes
the subsystem and purpose axes, discrete checks, thresholds and reference
provenance. Keep legacy gates unchanged. Use separate verification,
performance and quality selectors. Hardware-dependent results are recorded
in Golden QSA_RESULTS.md.

## Development consolidation

Use the [development report](../handoffs/develop-verification.md)
and paired Golden DEVELOP.md. Count integration regression, native fidelity,
quality and performance independently. Preserve same-mode replay checks
and report the INT8-to-BF16 difference separately. Existing failures
remain binding for release.
