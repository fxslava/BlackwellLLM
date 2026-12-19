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
