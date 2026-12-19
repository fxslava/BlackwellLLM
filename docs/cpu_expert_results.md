# CPU experts on Ryzen 5 7500F and RTX 5070

**Decision.** Keep the private backend for heterogeneous scheduling experiments.
On this connected Layer 0 replay, four RAM experts ran alongside four resident
GPU experts and were ready at all 63 GPU joins. Their combined median was
830.7 Âµs versus 833.5 Âµs for the resident four alone. Individual runs varied
enough that a small speedup or a zero overhead guarantee is unsupported.
Five or more CPU experts missed some joins. Preserve protected slots and
test a four-worker budget first. No production policy or public generation.

## Provenance and reproduction

Both repositories use local codex/cpu-experts branches. No shared source
tree, model files or generation surface was updated.

| Component | Starting commit | Measured code |
|---|---|---|
| Engine | 62ed0f7b97a7060f8de425408e67fda20a06fd1e | e86598fcaec0979872eb6733f3928e719572dd05 |
| Golden | 5c473a48e41f3d443486185fecd90946c23e1028 | fb5dc7a145f7425c1fc4c54247a650a99648dd57 |

Golden evidence commit 62dc2968ab255a64ef2ecbb67b831c9c6ddf0592 includes
`artifacts/q4-cpu-timings.txt` and the PowerShell replay recipe in README.
Model `F:/AI/models/Qwen4-35B-A3B-NVFP4` revision
`00b1f612ea8c24739c2fc38d010d92ce54349e22`. Golden rehashed four shards
and checked 124,267 tensors including 122,880 expert fields. Layer 0 M=1
uses seed 411, ranks 253,151,159,110,252,74,200,199 from the existing BF16
router. CrossShard uses the same pinned manifest. Inputs are synthetic
distributions on real weights. No natural prompt or decoder activation trace
is claimed.

From the Engine CPU tree, configure two separate offline builds. The dependency
source directories are read only. The existing cache is required only for
these local paths. MSVC 14.43, CUDA 13.2, VS 2022 x64 Release.

```powershell
$env:VCToolsVersion = '14.43.34808'
$g = 'D:/Projects/BlackwellLLM-Golden-CPU'
$b = 'out/build/q4-verify'
$deps = Get-Content ../BlackwellLLM-MoE/out/build/core-Release/CMakeCache.txt | ForEach-Object {
    if ($_ -match '^(FETCHCONTENT_SOURCE_DIR_[^:]+):[^=]+=(.+)$') { "-D$($Matches[1])=$($Matches[2])" }
}
if (!$deps) { throw 'Offline cache missing' }
cmake --preset core-release -B $b -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_UPDATES_DISCONNECTED=ON -DUSE_SILERO_VAD=OFF -DBLACKWELL_Q4_DRAFTS=ON "-DBLACKWELL_GOLDEN_DIR:PATH=$g" @deps
cmake --build $b --config Release --target validation_tests golden_tests integration_tests --parallel 4
cmake --preset core-release -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_UPDATES_DISCONNECTED=ON -DUSE_SILERO_VAD=OFF @deps
cmake --build out/build/core-Release --config Release --target validation_tests integration_tests --parallel 4
```

Check exit status at each step. Run Golden serially with at least 1,536 MiB
free on the GPU. Use the existing [regression filters](../.claude/skills/q4-test-maintenance/SKILL.md)
in each tree. The default cache has draft and legacy flags off, Golden empty.

## Implementation and review

See the [hardware audit](../research/cpu_experts/hardware/README.md),
[design survey](cpu_expert_literature.md), [frozen operator](cpu_expert_contract.md),
[test matrix](cpu_expert_verification.md) and [Max-Plus model](cpu_expert_targets.md).
Three concurrent subagent slots required staggered assignments. The hardware
auditor implemented GEMV. Separate researchers covered literature and
performance. The threading specialist implemented Team. The lead implemented
activation preparation, expert fusion, leases and Golden replay with the
auditor's microbenchmarks. The suite owner extended two existing test hosts
and one shared fixture, and independently reviewed Golden. The architect
approved the contract and reviewed both implementations, tests and probe.
Initial review found activation aliasing and Golden zero-witness and failure
handling issues. The fixes were re-reviewed and approved before checkpoint.

AVX2 uses a byte shuffle of the high bytes of binary16 codes, F16C conversion
and FP32 FMA. AVX-512 builds a temporary 16 KiB table per projection partition
indexed by E4M3FN scale byte and permutes 16 weights per block. The lookup
preserves the two FP32 weight multiplications and signed zero. Horizontal
reduction occurs once per output. Scalar remains available. The selector checks
CPUID and XCR0, including DQ for the wide reduction. No global /arch setting.
Gate and up reuse conversion only with matching scales. Each worker computes
both projections for its rows and the product before synchronized down
conversion. A full record is never expanded or copied into a second bank.

The single owner uses ExclusiveExperts::lease_host then Team::submit with
an immutable raw lease, copied activation and optional stop token. Call
available() before reusing a team. Result futures carry errors and complete
after lease release. An active lease blocks migration of that key before
staging. Other keys stay independent. The cache counts host lease admissions
separately from successful per-key host_completions. CPU completions do not
refresh GPU LRU or imply GPU ownership. Keys retain their counters when
physical buffers swap. The owner keeps original rank, score and generation,
validates the full route and combines successful outputs by ascending ID.
CPU jobs use no CUDA calls. Current cache construction still requires CUDA.
A future scheduler must add generation validation, protected-slot reservations,
usage history and reuse estimates to its own owner. No second residency map.

## CPU measurements

Medians in Âµs. Each CPU cell is the median of three run medians, each with
one warmup and 31 measurements. Projections start with restored input.
Complete experts include quantization, product and down conversion. Unshared
repeats gate and up conversion. Results exclude router weighting. Independent
samples cannot be added to reconstruct the complete path.

| Single thread | Gate | Up | Down | Unshared | Shared |
|---|---:|---:|---:|---:|---:|
| Scalar | 618.1 | 617.2 | 587.7 | 1835.0 | 1828.9 |
| AVX2 | 74.9 | 74.9 | 81.0 | 299.3 | 293.5 |
| AVX-512 | 65.0 | 65.0 | 61.9 | 179.8 | 168.6 |

AVX-512 achieved 10.85Ã— scalar and 1.74Ã— AVX2 on the shared path. Sharing
saved 11.2 Âµs in the wide median, with run-to-run noise. At 168.6 Âµs the
single-thread path represents 5,931 experts/s, 10.5 GB/s of logical record
traffic and 37.3 GFLOP/s counting two operations per weight. The separate
gate table and decode-with-checksum probes took 0.116 Âµs and 33.63 Âµs.
Independent FP32 FMA measured 129.1 GFLOP/s. These are isolated probes,
not a decomposition of elapsed kernel time. Packed hot reads of 16 KiB,
512 KiB and 1,536 KiB measured 229.9, 128.8 and 127.1 GB/s. They span
L1D, private L2 and shared L3 capacities. No cache miss counters were
collected. Streaming read peaked at 46.02 GB/s. During real one-thread
experts CPU0 PDH median was 134.44% of 3.701 GHz nominal, about 4.98 GHz
over 15 one-second samples. Only this diagnostic and hardware audit pinned
workers. Windows chose placement for the execution trials.

| Threads per persistent team | Warm Âµs | Flushed Âµs |
|---:|---:|---:|
| 1 | 194.3 | 231.2 |
| 2 | 145.0 | 165.2 |
| 4 | 123.6 | 121.1 |
| 5 | 113.3 | 125.2 |
| 6 | 133.7 | 123.0 |

Includes dispatch, future collection and a 2,048-value equality check.
CLFLUSH and fence are outside timing. This is a cache-cold probe on resident
pages, not a file read. At four workers the flushed rate is 14.6 GB/s logical.
The small warm/cold inversion at four and six is within observed variability.

| Four warm experts, four workers | Âµs total | Experts/s |
|---|---:|---:|
| One team of four, sequential experts | 472.6 | 8,464 |
| Two teams of two, two waves | 327.7 | 12,206 |
| Four teams of one, concurrent | 233.4 | 17,138 |

## Primary balance

63 timed samples per configuration across three runs. Split after exact
routing and input readiness. GPU window is the same resident prefix alone
through status download. Mixed completion includes CPU submission,
GPU execution and CPU future collection. The CPU tail is flushed each time.
Ready counts sample all CPU futures immediately after GPU status. Both
windows exclude activation copies, output download, final weighted join,
shared expert and residual. Thus this table measures the routed dependency
window within the layer. No unrelated layer time is credited.

| Resident GPU | GPU window Âµs | CPU experts | CPU threads | Ready / 63 | Mixed branch completion Âµs |
|---:|---:|---:|---:|---:|---:|
| 7 | 1289.6 | 1 | 4 | 63 | 1352.1 |
| 6 | 1115.7 | 2 | 4 | 63 | 1178.2 |
| 5 | 963.5 | 3 | 3 | 63 | 982.6 |
| 4 | 833.5 | 4 | 4 | 63 | 830.7 |
| 3 | 675.5 | 5 | 5 | 56 | 705.8 |
| 2 | 466.0 | 6 | 6 | 23 | 553.9 |
| 1 | 312.7 | 7 | 7 | 2 | 463.2 |

Six and seven workers are saturation diagnostics. Four plus four is the
largest split with full readiness and no observed pooled median increase.
Its three separate control/mixed medians were 1152/860, 795/839 and
822/814 Âµs. The controls precede the mixes. Timing variation and the
serialized GPU status path preclude a universal no-cost capacity claim.
Repeat after GPU synchronization changes. Independent 8 KiB pinned
activation transfers took 27.2 Âµs D2H and 27.1 Âµs H2D per row. These values
are excluded from the balancing objective.

## Secondary balance

Eight resident GPU experts took 1,476.0 Âµs versus 5,045.5 Âµs with eight
forced swaps in one occupied slot, median of 21 samples each. The observed
average swap premium was 446.2 Âµs and the gross cold GPU cost was 630.7 Âµs
per expert. A flushed four-worker CPU job took 121.1 Âµs. The proxy below
uses the measured cold average including host staging and GPU execution
and a conservative one-team serial CPU estimate. For c CPU and m migrated
jobs, use max(121.1c, 630.6875m). DMA is already included in the GPU term.
At measured loaded rates a writeback plus upload of 1,769,504 bytes each
costs about 127 Âµs. Do not add synchronization again.

| Cold | CPU | Migrated | DMA only Âµs | Predicted critical path Âµs |
|---:|---:|---:|---:|---:|
| 8 | 0 | 8 | 1016 | 5046 |
| 8 | 2 | 6 | 762 | 3784 |
| 8 | 4 | 4 | 508 | 2523 |
| 8 | 6 | 2 | 254 | 1261 |
| 8 | 7 | 1 | 127 | 848 |
| 8 | 8 | 0 | 0 | 969 |

Only the all-migrated endpoint was directly timed in this table. Prefix
costs are nonlinear. Free slots, asynchronous migrations and reuse change
the comparison. CPU execution avoids the eviction. Prefetch only when
predicted benefit covers displaced reuse, staging and bandwidth opportunity
cost as defined in the Max-Plus model. No empirical reuse model was fit.

CUDA events over 32 pinned transfers per burst gave median H2D 27.94 to
27.84 GB/s and D2H 28.01 to 27.90 GB/s idle versus four background CPU
workers rotating through 64 experts. Each cell has 30 observations. The
roughly 0.4% decline is small, with no causal significance established.
Repeated transfers of one pinned buffer omit pageable staging and victim
copy-back, which still compete for memory bandwidth.

## Verification and release gates

CrossShard sampled (0,253), (1,0), (3,7), (20,127), (33,48) across two
shards, and (39,255). Uniform, zero, signed sparse and normal inputs
exercised scalar, AVX2 and AVX-512. Golden checked exact gate activation
bytes and restored values, then independent FP64-dot gate, up, product
and down rows. Worst reported relative L2 1.355e-6 and absolute error
4.292e-6 across the nonzero comparisons including existing CUDA checks.
Zero rows passed exactly. Layer0 verified all seven mixed assignments,
original scores, reverse-order collection and the joined result. Worst
reported relative L2 2.16e-7. The frozen per-row criteria passed unchanged.
The comparisons cover the sampled final outputs, not every possible
down-quantization boundary.

| Decision | Status | Scope |
|---|---|---|
| NVFP4 correctness | GO | Sampled real and synthetic operators |
| Complete expert parity | GO | All selected independent rows and mixed joins |
| ISA dispatch | GO | Native Zen 4 and simulated capability masks |
| Threading and lifecycle | GO | Tested owner contract, ASan and failure paths |
| SIMD speed | GO | Single-host decode only |
| Primary overlap | GO | Feasible through four in this replay, no guaranteed latency bound |
| Secondary balance | GO | Direct RAM execution merits trials against forced eviction |
| Exclusive storage | GO | Per-key leases, cancellation, retry and counters |
| Maintainability | GO | Independent architect and suite-owner review |
| Future scheduler integration | GO for experiments | Production enablement NO-GO pending generational integration and representative traces |

Draft Release selected CPU 46/46, CUDA 31/31. Default Release CPU 29/29,
CUDA 14/14. Serial integration passed 13/13 in both configurations.
No selected tests skipped. MSVC AddressSanitizer instrumented both changed validation
hosts, moe_storage, GEMV, CPU and Team with /O1 /Zi /MT /fsanitize=address.
Ten focused checks passed five repetitions without a reported fault.
Local runner and log are under out/cpu-asan. MSVC ignored /fsanitize=thread
with D9002, so TSan remains unavailable. No claim of race-detector coverage.
