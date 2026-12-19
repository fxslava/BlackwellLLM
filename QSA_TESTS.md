# Qwen4 QSA test contract V1

Frozen before implementation on codex/q4-qsa-kv at Engine 7af909c and Golden fa72da4.
Use model 00b1f612ea8c24739c2fc38d010d92ce54349e22 offline, read-only.
The test-suite owner maintains both axes, registration, fixtures, baselines and commands.
Kernel owners supply equations, valid ranges, stream dependencies, failure modes and required coverage.
Record approved changes in Engine docs/QSA_CONTRACT.md before modifying tests.
Preserve existing gates including the [BF16 report](BF16_RESULTS.md) and Engine docs/testing/qwen4-test-matrix.md.
No public admission changes. A missing, skipped, empty or stale run leaves that gate open.

## Regression baseline

The isolated pre-change BF16 Q4Stage.Decoder captures under out/bf16 passed one fixture
per policy (first, gpu, dynamic). All three GPU/CPU placement policies produced matching SHA-256 digests.

| Artifact per policy | SHA-256 |
| --- | --- |
| First-chat trace | 1466a3f7ae7eb942520d098d049c238ec9cffac42aa792658420a7c7a72ec965 |
| 21 teacher logit rows | 77a565183cc41e0a713043b66234c1736c082ea1122a657b2d40183bc8cb36ca |

Quality was **5/7** with EOS 248046 per task in each policy. Dialogue gave uppercase Cobalt,
JSON came fenced. Keep lowercase cobalt and bare compact JSON mandatory.
Initial evaluation stopped on stale independent data and a missing Transformers module.
Never touch timestamps or suppress errors to recover. Regenerate references and retain both evaluator exits.

Historical [independent results](BF16_RESULTS.md) already failed every native row,
top-1 was 20/21 and ordered top-eight 0/21. Native-to-Engine KL was 0.0850481,
peak logit delta 8.34375, target hits 20 vs 19 and NLL 0.145594 vs 0.232370.
NumPy first diverged at t0/L0 router (0.02162552). Track fresh results separately.
For BF16 compare outputs to the pinned pre-change captures and to independent references.
A repeat of an existing failure still blocks its original gate. Localize any new mismatch independently.

## Matrix by subsystem and purpose

Entries are obligations. Only linked evidence or explicit results count as executed.
Engine verification runs on synthetic data without model dependencies. Golden owns all
real-weight verification, heavy performance and quality evaluations. Use independent
selectors and reports for each purpose. Shared input captures may be replayed by multiple
evaluators. Existing combined generation summaries expose separate checks. Their exit
is an aggregate diagnostic. No timing collected during verification qualifies a performance gate.

| Subsystem | Verification fixture or obligation | Performance observable | Quality workload |
| --- | --- | --- | --- |
| Shared storage | Extend test_offload_pool. Checked geometry, byte budgets, zero/overflow, pool exhaustion, allocation failure and retry | Payload, reserved, slack and peaks by tier | — |
| Page lifecycle | Generation and stale owner, fork/COW, concurrent leases, delayed release, incomplete tail, publication, cancel and retry, restoration of all counters | Lease, COW and recycle cost | — |
| Residency and migration | PinnedHostPool and AsyncOffload plus nonblocking producer, consumer and transfer streams. Round trip exact bytes, transfer failure rollback, teardown while busy | H2D/D2H, staging high water and overlap | — |
| GQA attention | FullAttentionChunkValidation, Q/K split, partial RoPE, append, head map, ragged replay, dense FP64 reference. Keep Qwen3.5 controls isolated | Matched existing vs adapted kernels | — |
| QSA indexer | Extend Q4CudaIndexer and add trained Golden probe. Check group mean, normalization, partial RoPE, absolute positions, FP32 scores, ties, padding and raw tail | Indexer latency by prefix length | — |
| QSA attention | Selected causal map against independent gather and single softmax. Trained Golden indices, malformed, duplicate, future and evicted positions, unequal heads, masked poison | Existing vs specialized latency, occupancy | — |
| BF16 precision | Raw original K/V bytes across pages, tiers and splits. Reject reconstructed prefill before mutation | Storage and read traffic | — |
| INT8 codec | Independent scalar oracle, sign, saturation, ties and neighbors, scale independence, zeros, nonfinite, exact layout, delayed/cancelled publication | Compression cost, queue depth, retained originals | — |
| Mixed attention | Original-only, compressed-only and interleaved pages, tiers and unequal maxima and partitions. Preserve indexer and verify one global normalization | Decode latency per mix | — |
| Chunked prefill | Q4CudaPagedKV plus Golden split replay. One row, ragged, exact-page and crossing groups. Continue after compressed decode using originals | Prefill tokens/s, bytes copied, TTFT | Internal retrieval |
| Recurrent state | Q4CpuDecoder and Q4CudaPagedKV. Compare recurrent, convolution, PLE planes/phase, n-gram IDs, index tails and cursor after commit, abort, cancel, retry and reset | Copy volume, per-chunk cost | Continuation |
| Full-model inference | Q4Stage.Decoder and independent adapters. Check trace, all logit rows, routes, selection, EOS and policy repeat | Free runs and separate profile | Frozen seven tasks, teacher NLL and retrieval |

## Numerical criteria

- Preserve each existing fixture threshold. Compare equivalent-order CPU or GPU replay bitwise on the same platform. For independent comparisons apply q4_generation.row_error with FP64 errors per row. Require relative L2 < 1e-5 and maximum absolute error < 2e-5 × reference peak + 1e-6 for every nonzero row. Require exact zero for all-zero rows, router max ≤ 2e-5 and score max ≤ 2e-6. Reject nonfinite logical values. Check masked sentinels separately. Require exact routes, ordered top-eight, selected IDs and discrete decisions.
- Exercise lengths 1, 3, 4, 5, 2047 through 2052 inclusive and at least one longer sparse case such as 2061. Use real checkpoint projections and actual indexer execution in Golden. Report layer, token inputs and reference arithmetic. Preserve Engine lower-ID-first exact tie order. Surface any upstream tie differences. At length n expect 4 × min(512, floor(n/4)) + n mod 4 unique causal IDs. Group members stay ordered, tail occupies slots 2048–2050 and unused IDs are −1. Require complete history through 2051 and exactly four exclusions at 2052. Assert q maps to KV floor(q/8) and original scale 1/16. Compare an independent FP64 softmax over the unique valid set with the approved precision boundaries.
- INT8 payload is exactly 1040 bytes per token per full layer. Store 1024 signed codes followed by four FP32 scales, both ordered K0, K1, V0, V1. For each 256-wide vector use FP32 nearest-even division of max absolute value by 127, scale 1 for an all-zero vector. Divide by the scale in FP32, round nearest-even to integer and clamp to [−127,127]. Reconstruct via FP32 nearest-even multiplication followed by BF16 nearest-even conversion. Require exact codes, scale bits and BF16 bits against a scalar oracle. Reject nonfinite values, invalid scales and nonfinite reconstruction before publication. Test subnormals explicitly and reject unsupported inputs. Verify pre-BF16 dequantization error ≤ half a scale plus FP32 rounding allowance (two ULPs at vector peak, evaluated in FP64 for normal scales).
- Mixed decode must match the same BF16 attention backend bitwise with independently reconstructed rows replacing only compressed selections under identical reduction order. Also apply the independent row gates to the same representation. Report original-vs-lossy error, KL, ranking changes and behavioral deltas separately. Never let a lossy comparison excuse implementation error. Require original BF16 continuation data to survive unchanged.

## Reproduction on the isolated worktrees

In fresh PowerShell with the existing disconnected Release build, Python 3.11 dependencies,
local rounding DLL and isolated Transformers 5.27.0 environment as in [Generation](GENERATION.md).
Use only the QSA executable. Run one model at a time. Stop on any failed prerequisite.
Preserve out/bf16 before recapture. Preparing a new manifest invalidates old captures.

~~~powershell
Set-Location D:\Projects\BlackwellLLM-Golden-QSA
$engine = 'D:\Projects\BlackwellLLM-QSA'
$env:BLACKWELL_Q4_MODEL = 'F:/AI/models/Qwen4-35B-A3B-NVFP4'
$env:Q4_EXE = "$engine\out\qsa\tests\Release\golden_tests.exe"
$env:OPENBLAS_NUM_THREADS = '4'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:HF_HOME = "$pwd\out\hf-home"
$env:USE_TF = '0'
$env:PYTHONPATH = "$pwd\out\hf527"
& "$engine\out\qsa\tests\Release\validation_tests.exe" '--gtest_filter=Q4Cpu*.*:Q4Cuda*.*:FullAttentionChunkValidation.*:PinnedHostPool.*:AsyncOffload.*:MoEConfig.*'
if ($LASTEXITCODE) { throw 'Synthetic verification failed' }
python scripts/check_q4_stage.py --stage Integrity
if ($LASTEXITCODE) { throw 'Integrity failed' }
python scripts/q4_generation.py prepare
if ($LASTEXITCODE) { throw 'Preparation failed' }
python -u scripts/q4_generation.py independent
if ($LASTEXITCODE) { throw 'NumPy capture failed' }
$env:OPENBLAS_NUM_THREADS = '1'
python -u scripts/q4_native.py run
if ($LASTEXITCODE) { throw 'Native capture failed' }
$env:OPENBLAS_NUM_THREADS = '4'
python -u scripts/q4_generation.py run --bf16
if ($LASTEXITCODE) { throw 'Generation capture failed' }
python scripts/q4_generation.py evaluate --bf16
$generation = $LASTEXITCODE
python scripts/q4_native.py compare --bf16
$parity = $LASTEXITCODE
if ($generation -or $parity) { throw "Generation exit $generation, native exit $parity" }
~~~

Inspect out/bf16/generation-summary.json and native-summary.json separately. Report
fixture count, policy equality, streams, NumPy failures, native failures and quality.
For new cases append actual commands, registration and result locations when implemented.

## Opt-in performance and quality protocols

- Performance. Keep model revision, build flags, placement, 1024 expert slots, four teams and admission fixed. Isolate each process. Record hardware, driver, runtime, warmup, sample count and clocks. Use the existing 16+32, 64+64, 128+128, 256+128 and warm 64+64 repeat, plus internal sparse lengths when possible. Compare one variable at a time across the matrix. Exclude initialization, report TTFT separately and divide observed intervals by elapsed time for decode. For isolated microbenchmarks warm up, time at least 30 repeats with CUDA events and report p50/p95. Measure host submission separately. Collect occupancy and stream overlap using independent profiler runs. Report CPU working set, commit, pinned and device peaks, per-direction bytes and memory retained for originals. Preserve 1536 MiB device reserve. Distinguish sampled process usage from allocator peaks. Mark missing counters unmeasured.
- Quality. Preserve q4_generation.TASKS, reasoning off, greedy, limit 12 including EOS. Require 7/7 exact trimmed answers with valid UTF-8 and EOS per policy. Keep all 12 exact policy runs and warm repeat per representation. Report token sequences, repeated triples, lengths, first divergence, teacher target hits and NLL across 21 rows, top-1, ordered top-eight, KL and maximum logit delta. Compare BF16 and INT8 on identical prompts. For internal retrieval vary the key location across beginning, middle and end with fixed distractors and frozen token IDs. Record actual lengths on either side of sparse eviction and exact answer plus EOS, including resumed conversation. Keep these exploratory scores separate from the seven-task criterion and public 384-position guard.

### Fresh freeze results

The regenerated NumPy and Transformers 5.27.0 references passed freshness.
Both evaluators exited 1. Fixtures, streams and policies passed, 12/12 free runs
matched, quality 5/7 and NumPy router failed at t0/L0. Native failed 21/21 rows
with the same top-1, top-eight, KL, max and NLL as above. Captures archived
under ignored out/pre-bf16. Engine control passed 101/101 with
`validation_tests.exe --gtest_filter=Attention*.*:FullAttentionChunkValidation.*:GatedDeltaChunkValidation.*:KvEvictValidation.*:TurboQuantKv.*:Q4*.*`.

## Wave 3 execution and coverage audit

### Verification registration

Use the PowerShell environment in the reproduction section. Build the isolated
Release targets before running. The linked Golden source is opt-in. The new
Engine cases in tests/validation/test_q4_pages.cpp require BLACKWELL_Q4_DRAFTS
and use no model files. Keep the existing Q4CudaIndexer, offload and decoder
controls. Run the separate GQA checks in Engine docs/testing/qsa-gqa.md.
Only run one GPU workload at a time.

~~~powershell
cmake --build "$engine\out\qsa" --config Release --target validation_tests golden_tests --parallel 4
if ($LASTEXITCODE) { throw 'Release build failed' }
$v = "$engine\out\qsa\tests\Release\validation_tests.exe"
& $v '--gtest_filter=Q4CpuPages.*:Q4CudaPages.*'
if ($LASTEXITCODE) { throw 'Page verification failed' }
& $v '--gtest_filter=Attention*.*:FullAttentionChunkValidation.*:GatedDeltaChunkValidation.*:KvEvictValidation.*:TurboQuantKv.*:Q4*.*'
if ($LASTEXITCODE) { throw 'Combined controls failed' }
python -u scripts/q4_semantics.py --mode Indexer --exe $env:Q4_EXE
if ($LASTEXITCODE) { throw 'Trained sparse verification failed' }
~~~

The combined filter covers the 101 baseline controls and eight page cases.
The decoder case exercises all four page modes over all ten full layers, with a
15-row prompt, cancellation at the page crossing, one-row retry, decode, resumed
prompt and uninterrupted replay. It uses synthetic vectors, one selected ID and
sentinel elements of mutable state. Trained recurrence is covered separately by
the full-model fixture.

Engine replay_pages retains seeded random bitwise comparisons and adds an
independent FP64 oracle for the gated output in the same two tests. The
four-token fixture reverses physical pages, excludes position 1, counts
position 0 once despite a duplicate and admits position 3 only when causal.
Both heads receive distinct nonuniform scores. The host independently
reconstructs INT8 inputs at scale 1, computes one softmax over positions
0 and 2 plus visible 3, and rounds the dot, probabilities, accumulator,
sigmoid and output product at the native BF16 boundaries. Each 256-element
head row must satisfy both frozen error limits. The controlled values avoid
halfway cases and isolate the gate from reduction-order effects. This
covers two-row BF16 prefill, BF16 decode, either page compressed and both
pages compressed. Rebuild and rerun the eight-test filter after this
extension. Earlier results from the same test names cannot attest the oracle.

Golden Q4Stage.Indexer uses seed 417 and trained layer 3 weights on deterministic
synthetic hidden rows. Both FP32 and native BF16 indexer paths probe lengths
1, 3, 4, 5 and 2047 through 2055 inclusive. The native oracle starts at the
BF16-rounded projection boundary. Require exact selected sets, stable device
order, raw tails and bytewise fresh-vs-ragged native replay. Manually check
both rank counters for 4609/4609 and both score maxima against 2e-6. The
inherited stage comparator uses aggregate error and allows overlapping score
intervals. A successful exit alone cannot demonstrate these stricter criteria.

PagedProbe uses a constant gate and an existing native kernel as the bitwise
control. At length 2055 the mixed oracle independently quantizes 2048 sealed
rows and retains seven BF16 rows. The separate NumPy trained attention oracle
uses FP32 pre-gate math. The independent gated FP64 check is synthetic.
The sparse sequence covers the first excluded group plus three tail tokens.
It cannot establish behavior over many evictions or full-model long-context recall.

### Independent performance selection

~~~powershell
python -u scripts/q4_semantics.py --mode IndexerPerf --exe $env:Q4_EXE
if ($LASTEXITCODE) { throw 'Sparse timing failed' }
~~~

IndexerPerf selects its own Q4Stage case with ten warmups, 100 launches for batch and host timing, then 100 individually event-timed launches for nearest-rank p50 and p95. The indexer timing uses the FP32 input path. It times the final one-row operation at
length 2055 and a separate 16-row pack. Inspect the active kernel phase, timing
loop and sample statistics in tests/integration/q4_paged_stage.h for the measured
revision. CUDA occupancy predictions describe resident blocks, not sampled active
warps. Stream averages alone do not provide latency percentiles, transfer overlap,
or peak memory. Sparse performance results require passing verification on the
same source. Measure RAM migration and end-to-end effects separately.

### Full-model quality and parity by representation

Use fresh independent captures and the same plan as the control. Regenerate
the native capture if its adapter changed. Repeat this block for each selected
QSA_KV value from gpu, ram, gpu_int8 and ram_int8. The KV mode is orthogonal to
the three expert placement policies. Each invocation replaces files only for
its selected mode. A partial set of policies cannot pass the full evaluator.

~~~powershell
$env:QSA_KV = 'gpu'
python -u scripts/q4_generation.py run --bf16
if ($LASTEXITCODE) { throw 'Incomplete paged captures' }
python scripts/q4_generation.py evaluate --bf16
$qualityAndReplay = $LASTEXITCODE
python scripts/q4_native.py compare --bf16
$native = $LASTEXITCODE
python scripts/q4_qsa.py compare
$matched = $LASTEXITCODE
$dir = "out/qsa-$env:QSA_KV"
Get-FileHash "$dir/generation-*.trace","$dir/generation-*.f32"
Remove-Item Env:QSA_KV
if ($qualityAndReplay -or $native -or $matched) { throw "Replay/quality $qualityAndReplay, native $native, matched $matched" }
~~~

The matched comparator requires the archived pre-change files under out/pre-bf16.
For a fresh reproduction archive the unmodified BF16 run there before changing
the executable. Preserve existing archives. Compare captures from the same
verified manifest and model revision. The script checks mode, revision, policy,
fixture pass markers, case names, lengths and repeats. It does not authenticate
the binary or tokenized manifest. Keep the executable revision and manifest
hash with each run. Inspect generation-summary.json, native-summary.json and
matched.json under the selected directory. The matched gate requires unchanged
BF16 tokens, EOS, trace and all teacher logits. INT8 reports changed runs,
greedy sequences, NLL, target hits, ranking, maximum delta and KL(control ∥ test).
A zero exit for INT8 only indicates that the comparison completed.

For either INT8 mode the CPU-first policy in the normal generation capture
runs sealed_recovery after lifecycle. This case commits a prompt spanning a
sealed page and one decode, injects a failure at logits during continuation,
checks the committed cursor, retries two prompt tokens plus one decode, and
compares three complete logit rows, emitted tokens and terminal ID with a
fresh replay of the same phases. The lifecycle-only shortcut skips this case.
Require the corresponding first-policy fixture to pass on the revised source.

### Independent full-model experiments

Run each command independently with the prepared manifest, model and executable
from the reproduction section. Select legacy, gpu, ram, gpu_int8 or ram_int8.
The wrapper sets QSA_EXPERIMENT only inside Q4Stage.Decoder, fixes GPU expert
placement and requires exactly one passed fixture with the expected record count.
The standard capture removes QSA_EXPERIMENT from its child environment.

~~~powershell
$env:QSA_KV = 'ram_int8'
python -u scripts/q4_qsa.py prefill
$perf = $LASTEXITCODE
python -u scripts/q4_qsa.py retrieval
$quality = $LASTEXITCODE
Remove-Item Env:QSA_KV
if ($perf -or $quality) { throw "Prefill $perf, retrieval $quality" }
~~~

- Performance uses the fixed p64 input in five trials with chunk sizes 64,
  1, 64, 64 and 1. Inspect out/prefill-MODE.log for wall-clock throughput and
  KV H2D/D2H deltas. Preserve per-trial order to expose cold-start effects.
  These counters describe instrumented KV traffic, excluding other model traffic.
- Quality uses a fixed BLUE retrieval prompt with 275 distractor digits. Require
  more than 256 prompt tokens, room for eight generated tokens within 384,
  the exact answer, EOS and identical tokens and terminal ID after reset.
  Inspect out/retrieval-MODE.log. This checks one location in the existing
  short-context envelope. The multi-location sparse retrieval protocol remains open.
- Standard seven-task generation retains a combined evaluator with separate
  quality and replay checks. Inspect those checks independently. The selector
  above isolates retrieval and prefill from the generation capture.

### Test-owner approval by subsystem

GO is scoped to the listed verification responsibility. A GO for a fixture
does not approve unmeasured configurations, performance or public release.
Use the run record for actual model results and confirm the exact revision.

| Subsystem | Test-owner decision | Scope and remaining limits |
| --- | --- | --- |
| Shared storage | GO | Geometry, tier budgets, exhaustion and retry on deterministic synthetic pages |
| Page lifecycle | GO | Lease retention, COW, concurrent reader, reset, invalid publication and rollback. Exhaustive fault injection remains open |
| Residency and migration | GO | Device and pinned RAM round trips, observed traffic and cancellation. Overlap and saturation remain unverified |
| GQA attention | GO | Existing Qwen3.5 and standalone paged controls only. No claim for GQA through the new storage |
| QSA indexer | GO | Trained layer 3 projection, two arithmetic paths and 13 probes with the manual rank and score checks above |
| QSA attention | GO for kernel replay | Native bitwise replay, synthetic gated FP64 and trained pre-gate checks. No independent gated FP64 claim on trained weights |
| BF16 precision | GO for original storage | Exact append bytes, negative lossy-read cases and original continuation. Independent full-model parity remains blocked |
| INT8 codec | GO | Scalar payload, saturation, ties, zeros, nonfinite, exact scale and code checks, reconstruction through attention |
| Mixed attention | GO for decode replay | Synthetic gated FP64 comparisons across format mixtures and trained sparse replay at 2055 against independently reconstructed input |
| Chunked prefill | GO for private transaction tests | Ragged splits, page crossing, prompt resumption and retry. Record trained evidence per mode |
| Recurrent state | GO for rollback tests | Mutable markers, cursor and n-gram history. Full state-element equivalence remains unproved |
| Full-model inference | NO-GO for release | Existing native and quality failures remain binding. Matched BF16 and INT8 diagnostics are separate gates |

Test maintenance is approved for private iteration. The default tests remain
weight-free, the new sparse probes reuse the existing trained fixture, and the
expensive measurement and retrieval selectors are explicit. Performance and
quality acceptance remain separate from this organizational approval. Keep
generation guarded.

### Additional residency, memory and profiling controls

After both complete suites pass their capture checks (even with failed native
and quality evaluations), run the GPU expert policy in the two opposite
residencies. The supplemental selector checks each against the matching
representation with the same placement. Retain the paired files together.
It does not satisfy the three-policy gate.

~~~powershell
foreach ($mode in 'ram','gpu_int8') {
    $env:QSA_KV=$mode
    python scripts/q4_qsa.py residency
    if ($LASTEXITCODE) { throw 'Residency check failed' }
}
foreach ($mode in 'legacy','gpu','ram','gpu_int8','ram_int8') {
    $env:QSA_KV=$mode
    python scripts/q4_qsa.py footprint
    if ($LASTEXITCODE) { throw 'Missing footprint controls' }
}
Remove-Item Env:QSA_KV
~~~

Footprint reports the p256 prompt rate at the inherited last-logit callback
and observed inter-token decode throughput. It reads legacy data from
out/pre-bf16 and assumes the frozen plan and complete fixture logs. Keep
the standalone prefill measurements separate. See [measured results](QSA_RESULTS.md).
