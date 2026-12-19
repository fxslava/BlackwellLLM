# Private Qwen4 QSA results

Local codex/q4-qsa-kv. Engine 7af909c and Golden fa72da4 before changes,
2918e36 and 126fc44 at freeze, Engine b1da99e for the implementation.
Windows Release, MSVC 14.43.34808, CUDA 13.2, RTX 5070, driver 595.79.
Use [the frozen matrix and commands](QSA_TESTS.md). The model is revision
00b1f612ea8c24739c2fc38d010d92ce54349e22, checked offline against four shards.
No public admission or weight changes.

## Verification

The Engine regression filter passed 101/101 before implementation and
109/109 after, including eight new page tests. These cover checked geometry,
versioned leases, COW, capacity, rollback, stream publication, both tiers,
codec bytes, native replay, FP64 gated fixtures and resumed original prefill
after mixed decode. Existing GQA and recurrent tests passed. Additional
standalone GQA checks passed 4/4 and 2/2. Their original layouts remain in
place. No Qwen3.5 real-weight or shared-store conversion claim.

Checkpoint configuration SHA256
1066b73057d266cc59c722ba2c0372f79c9928e9a0b95d15c91bdf78e9ad4e79
and Transformers 5.27.0 modeling_qwen4_moe.py SHA256
6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce
were reviewed independently. See [upstream text model](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
and [checkpoint](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4).
The phase-aware private path uses 16 queries mapped eight per KV head,
width 256. The 4 × 128 query indexer uses one pooled key, groups of four,
FP32 scoring, 512 full groups and a tail of at most three. Equal-score
ordering is locally stable by lower group ID. Upstream topk ties are unspecified.

Golden used real layer-3 projections with deterministic seed 417 inputs at
1, 3, 4, 5 and 2047 through 2055. Exact device vs CPU group ranks were
4609/4609 in both preparation modes. FP32 and native BF16 indexer maximum
score errors were 1.90735e-6 and 9.53674e-7. Native ragged and fresh device
states matched bytewise. All tokens remained visible through 2051.
At 2052, 513 groups compete for 512 places, leaving 2048 unique IDs.
At 2055 the tail restores 2051 selected IDs. These are isolated attention
probes on projected inputs, outside the full-model generation suite.

Paged BF16 matched the existing gated kernel bitwise on both sets of IDs.
At 2055 mixed decode also matched the existing kernel on independently
reconstructed BF16 rows. Inputs were 128 encoded pages and three original
tail rows. The independent small FP64 fixtures use the same BF16 boundaries.
No lossy reader is admitted during prefill. The first-policy INT8 fixture
also passed an injected failure after a sealed-page decode and compared
all retry logits against a clean same-phase continuation.

## Generation and quality

All three policy fixtures passed in each full run. Each pair of evaluators
exited 1 for the original NumPy, native and quality failures. Initial stale
captures were regenerated before the freeze. Native was regenerated again
after the capture-tag check changed. The first NumPy error remains t0/L0
router, maximum 0.02162552. Preserve the exact compact JSON and lowercase
cobalt requirements. The model still returned fenced JSON and capitalized
Cobalt. All policies agreed within each KV mode.

| Mode | Exact tasks | Target hits | NLL | Native top-1 / ordered top-eight | Native KL | Native max delta |
|---|---:|---:|---:|---:|---:|---:|
| Native reference | — | 20/21 | 0.145594 | — | — | — |
| Original Engine | 5/7 | 19/21 | 0.232370 | 20/21 and 0/21 | 0.0850481 | 8.34375 |
| GPU paged BF16 | 5/7 | 19/21 | 0.232370 | 20/21 and 0/21 | 0.0850481 | 8.34375 |
| RAM originals with INT8 decode | 5/7 | 19/21 | 0.232144 | 20/21 and 0/21 | 0.0851017 | 8.34375 |

All 21 rows remained outside native numerical bounds in all Engine modes.
Against original Engine BF16, GPU paged BF16 matched the trace, all teacher
logits and all 12 greedy runs including EOS in each policy. INT8 agreed
on 21/21 teacher top-1 and 7/21 ordered top-eight, with KL(BF16 ∥ INT8)
0.0001083214 and maximum logit delta 5.3984375. Only p16 changed its
greedy sequence in each policy. Full token arrays, EOS, trace comparison
and deltas are in each ignored matched.json. Numerical INT8 execution is
judged against the same representation. Quality remains a separate gate.


For the GPU expert policy, changing only residency preserved the teacher
file, first-chat trace and all 12 token sequences and EOS for each encoding.
This isolates the p16 difference to the INT8 path in these comparisons.
The supplemental RAM BF16 and GPU INT8 runs are one-policy controls.
In the 321-token retrieval probe, GPU BF16 and RAM INT8 each returned
BLUE (62158) and EOS (248046) twice. This is one beginning-key test
within the 384-position private limit. No sparse full-model quality claim.

## Performance

Single-device measurements are diagnostic. The 2055-position synthetic
hidden-state fixture uses real layer-3 projections and the actual FP32
indexer path. The table gives microseconds, including a separate 100-launch
batch for mean and host submission, then 100 event intervals after warmup.
The host time for the indexer includes all enqueue calls. Short intervals
include event overhead. Do not compare profiled runs to these timings.

| Operation | Mean | p50 | p95 | Host enqueue |
|---|---:|---:|---:|---:|
| Indexer | 28.19 | 21.02 | 54.98 | 8.29 |
| Existing selected native | 151.39 | 145.41 | 151.84 | 1.61 |
| Paged BF16 decode | 303.58 | 297.98 | 425.98 | 1.70 |
| Mixed decode | 335.39 | 323.46 | 329.92 | 1.60 |
| Pack 16 rows | 3.54 | 4.10 | 8.26 | 2.23 |

A first measured version reloaded descriptors per value row and took
689.23 µs BF16 and 687.44 µs mixed. Moving descriptor selection outside
each page's V loop preserved verification but the new path still costs
about twice the existing sparse attention time. Nsight Compute measured
16.67% and 16.66% achieved occupancy for the first paged and mixed launches,
respectively. The resident-block prediction is 83.33%. Nsight Systems
recorded 3404 memcpy operations and 3560 kernels on one stream in the
decoder rollback/continuation fixture. No H2D/D2H interval intersected
a kernel. This observation is limited to that fixture.

Full model, GPU expert policy, 1024 slots, p256 and 128 generated tokens.
Prompt rate uses the last prompt logit callback before final tile publication.
Decode uses 127 observed inter-token intervals. Peak working set is sampled
from the process peak counters. VRAM is the maximum whole-device sample at
100 ms resolution. Pinned bytes cover reported expert and session allocations.
Traffic includes page payloads, descriptors and status, excluding expert
traffic. All page and pinned counts are bytes. Allocation budgets exclude
allocator/driver overhead. Single runs do not establish significant speedups.

| KV placement | Prompt tok/s | Decode tok/s | RAM MiB | VRAM MiB | Reported pinned | Page device | Page pinned | Page H2D | Page D2H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 17.06 | 14.35 | 17628 | 9203 | 28443360 | — | — | — | — |
| GPU BF16 | 16.60 | 13.91 | 17628 | 9346 | 28689124 | 8192388 | 245764 | 768000 | 528 |
| RAM BF16 | 16.59 | 13.89 | 17636 | 9377 | 36553444 | 2752900 | 8110084 | 1321973760 | 7864848 |
| GPU INT8 | 16.62 | 13.91 | 17628 | 9347 | 28689324 | 12186188 | 245964 | 768000 | 1488 |
| RAM INT8 | 16.41 | 13.82 | 17636 | 9497 | 36553644 | 6746700 | 8110284 | 504084480 | 7865808 |

Original rows use 2048 bytes per layer per token. The optional 1040-byte
representation adds 3993600 bytes for 384 tokens over ten layers. Original
pages remain available. RAM mode repeatedly uploads older pages to a
one-layer device staging region. Compression reduces this traffic during
decode but adds storage and publication cost. Exact aggregate host admission
for all private session metadata and pinned memory remains open.

Independent 64-token prefill, GPU expert policy, one warmup then two
measurements per shape in 1/64/64/1 order. Mean whole-commit rates
for one-row calls and a 64-row tile respectively were 14.40 and 14.55
tok/s legacy, 14.17 and 14.23 GPU BF16, 14.27 and 14.15 RAM BF16.
RAM H2D bytes dropped from 31482880 to 25600 because the active tile
stays resident. Computation within each tile remains token-serial.

## Reproduction additions

Use the [matrix](QSA_TESTS.md) for environment, build and capture commands.
Run prefill under legacy, gpu and ram, retrieval under gpu and ram_int8,
then the two residency comparisons. Preserve the pre-change baseline
before replacing executables. Frozen evaluator failures must remain visible.

~~~powershell
foreach ($mode in 'legacy','gpu','ram') {
    $env:QSA_KV=$mode
    python scripts/q4_qsa.py prefill
    if ($LASTEXITCODE) { throw 'Prefill failed' }
}
foreach ($mode in 'gpu','ram_int8') {
    $env:QSA_KV=$mode
    python scripts/q4_qsa.py retrieval
    if ($LASTEXITCODE) { throw 'Retrieval failed' }
}
Remove-Item Env:QSA_KV
# Run in Golden. Profile the child directly so git provenance remains intact.
foreach ($skip in 0,210) {
    "@echo off`r`ncall ncu --kernel-name regex:paged_attend --launch-skip $skip --launch-count 1 --section Occupancy `"%Q4_EXE%`" %*`r`nexit /b %errorlevel%" |
        Set-Content -Encoding ascii out/profile-qsa.cmd
    python scripts/q4_semantics.py --mode IndexerPerf --exe out/profile-qsa.cmd
    if ($LASTEXITCODE) { throw 'Occupancy capture failed' }
}
Set-Location D:\Projects\BlackwellLLM-QSA
& 'C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.2.1/target-windows-x64/nsys.exe' profile --sample=none --cpuctxsw=none --trace=cuda --export=sqlite --output=out/qsa-continuation-%p out/qsa/tests/Release/validation_tests.exe --gtest_filter=Q4CudaPages.DecoderRollbackRetryDecodeAndPromptContinuation
~~~

Count overlaps in the exported SQLite file with this query.

~~~sql
SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN CUPTI_ACTIVITY_KIND_MEMCPY m ON k.end > m.start AND m.end > k.start
WHERE m.copyKind IN (1,2)
~~~

## Acceptance ledger

GO is scoped to the private single-sequence experiment on this device.

| Gate | Decision | Evidence or limitation |
|---|---|---|
| 1 Common attention contract | GO | Explicit backend layouts, phase and borrowed page views |
| 2 Shared KV storage | GO | Checked pools, versions, leases, rollback and COW. Reuse across other models remains untested |
| 3 GQA compatibility | GO | Unchanged native callers and specialized weight-free regressions |
| 4 Real Qwen4 QSA semantics | GO | Real layer-3 projections, exact selection and sparse transition |
| 5 Dedicated QSA kernels | GO | Numerical gate passed, latency gate separate |
| 6 Original BF16 prefill | GO | Exact bytes and original-only admission |
| 7 Chunked prefill | GO | Transactions, recurrent state, retry and continuation within private limit |
| 8 RAM-backed storage | GO | Residency pairs exact with GPU expert placement |
| 9 INT8 codec | GO | Exact scalar pack, 1040-byte layout and bounded publication |
| 10 Mixed attention | GO | Single normalization, independent reconstruction and FP64 fixtures |
| 11 End-to-end generation regression | NO-GO for release | BF16 regression comparison GO. Native and quality gates still fail, INT8 changes p16 |
| 12 Performance and memory | NO-GO | Slower sparse kernels, serialized staging, additive compressed storage |
| 13 SOLID/DRY | GO | Architect approved private boundaries, GQA remains on its original layouts |
| 14 Test maintainability | GO | Separate selectors, reproducible scoped fixtures and frozen controls |
| 15 Integration readiness | NO-GO | Keep public guards and current limits. Resolve parity, quality, aggregate admission and performance first |
