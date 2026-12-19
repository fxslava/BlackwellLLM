---
name: q4-test-maintenance
description: Maintain private Qwen4 synthetic MoE validation cases and audit orchestration evidence in BlackwellLLM-MoE. Use for Q4 operator or safety changes and draft handoffs.
---

# Q4 synthetic checks

Baseline pair `(a8be937, q4-synthetic-v1)`. See [the launch and review record](../../../docs/handoffs/qwen4-drafts.md). Record the actual `(engine_ref, golden_ref_or_suite)` for every run, including local changes. Keep public creation, public templates, COM, bridge and UI guarded. The develop-only local chat exception is described below. Abstain from network access, model reads, dump generation, benchmarks, tuning loops and hand PTX.

## Extend first

Extend these existing `tests/validation/test_*.cpp` files. Vary inputs within the harness, keep generated temporary data under 1 MiB per case and clean up on failure. No new integration tests by default. Only introduce a unit file for a MoE component when no host fits and guard it behind the draft flag. Keep regression tests for shared safety fixes runnable with drafts off.

| Files | Required invariants |
|---|---|
| moe_config, offload_pool | Reject Q4 and public MoE, joint shard intervals including adjacent, truncated and overlapping tensors, rollback after every pool allocation/clear, page exhaustion, CoW and retry, planner overflow and cancel |
| moe_ffn, moe_router, moe_storage | Exact extents, valid scales, FP32 accumulation, stable ties, invalid rows, exclusive records, consumer drain, one-slot cancellation/retry and idle LRU |
| embedding, rmsnorm, rope | Unaligned range reads and EOF, split/reset/rewind, exact in-place vs disjoint norm, partial alias rejection, rotary tail and separate four-stream input/output |

Send new independent references, dump consumers and real checkpoint cases to [golden-dumps](../golden-dumps/SKILL.md). Stop on missing prerequisites. Never treat a skipped or empty filter as a pass.

## Offline Release

Use PowerShell in the MoE tree with the existing fully disconnected cache and populated local dependency overrides. Build once. Run CUDA checks serially with at least 1,536 MiB remaining free. Retain text logs under `out/q4-*.log`, at most 1 MiB per log. Record discovery, counts, skips and the first failure. The following selection at baseline includes 9 Q4 CPU and 8 Q4 GPU checks plus regressions. Confirm every expected suite ran when changing filters.

```powershell
$env:VCToolsVersion = '14.43.34808'
$b = 'out/build/core-Release'
$v = "$b/tests/Release/validation_tests.exe"
$pair = "($(git rev-parse --short HEAD), q4-synthetic-v1)"
if (!(Test-Path "$b/CMakeCache.txt")) { throw 'Missing local dependency cache' }
try {
    cmake --preset core-release -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_UPDATES_DISCONNECTED=ON -DBLACKWELL_Q4_DRAFTS=ON
    if ($LASTEXITCODE) { throw 'Configure failed' }
    cmake --build $b --config Release --target validation_tests integration_tests --parallel 4
    if ($LASTEXITCODE) { throw 'Build failed' }
    & $v --gtest_list_tests '--gtest_filter=Q4*.*'
    $pair > out/q4-final-cpu.log
    & $v '--gtest_filter=Q4Cpu*.*:Moe*Cpu.*:MoEConfig.*:Base64Decode.*:TiktokenRankFile.*:TiktokenBpe.*' >> out/q4-final-cpu.log
    if ($LASTEXITCODE) { throw 'CPU validation failed' }
    $pair > out/q4-final-gpu.log
    & $v '--gtest_filter=Q4Cuda*.*:MoeStorage.*:MoeRouter.*:MoeFfn.*:RmsnormValidation.*:RopeValidation.*' >> out/q4-final-gpu.log
    if ($LASTEXITCODE) { throw 'CUDA validation failed' }
    $pair > out/q4-integration.log
    ctest --test-dir $b -C Release -L '^integration$' -j 1 --no-tests=error --output-on-failure >> out/q4-integration.log
    if ($LASTEXITCODE) { throw 'Synthetic integration failed' }
    Get-Content out/q4-final-*.log,out/q4-integration.log | Select-String 'RUN .*Q4|PASSED|SKIPPED|tests passed'
} finally {
    cmake --preset core-release -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_UPDATES_DISCONNECTED=ON -DBLACKWELL_Q4_DRAFTS=OFF
    if ($LASTEXITCODE) { throw 'Restore failed' }
    cmake --build $b --config Release --target validation_tests integration_tests --parallel 4
    if ($LASTEXITCODE) { throw 'Default build failed' }
}
```

## Reviewed Q4 operator checks

Use the [test matrix](../../../docs/testing/qwen4-test-matrix.md) and
[decoder contract](../../../docs/testing/qwen4-fusion.md). Keep core-Release
disconnected and off. Use the existing isolated q4-verify tree for draft
selection when provisioned. Include test_full_attention_chunk via the Q4
wildcards. The verified 224715d selection includes 39 CPU and 27 GPU cases
with drafts, 29 CPU and 14 GPU without. In the draft tree run
`compute-sanitizer --tool memcheck --error-exitcode 91 $v '--gtest_filter=Q4Cuda*.*:MoeStorage.*'`
and synccheck on `Q4Cuda*.*`. Expect 17 and 14 passes respectively with zero errors.

For HC, PLE and indexer use exact MixView element counts, for NVFP4 use
GemmView byte sizes. Enqueue on an explicit caller stream. Test nonblocking
ordering and disjointness. Check device status before consuming dependent
values. Indexer capacities 4..4096 require completed keys and distinct raw tail.
Retain 2051/2052 token boundary checks and long-prefix rotary precision.
This does not extend the shared cache's legacy consumer stream contract.

## Q4 residency and decoder replay

See the [session matrix](../../../docs/testing/qwen4-test-matrix.md).
Keep the isolated draft and default builds separate. The 9d975fa draft
selection is 40 CPU and 28 GPU, memcheck 18, synccheck 15. Retain the
NgramReader cancellation, concurrency and budget case in test_embedding
and the odd/even multi-token decoder transaction case in test_offload_pool.
Keep synthetic inputs weight-free. State is single-owner, non-reentrant,
and requires explicit transfer completion before layer 1. Never publish
an aborted chunk by changing the position alone. Use Golden for all
real decoder captures, replay, independent arithmetic and Nsight timings.

For b3c2ed8 add Q4CudaGemm.PortablePanelAndWideAccumulatorRounding
through the existing wildcard. Expect 40 CPU, 29 CUDA, memcheck 19 and
synccheck 16. The opt-in portable mode has a four-position bound. Keep
the default hardware-order trace and independent NumPy replay distinct.

## Expert migration

Keep policy, queue and rollback probes in test_moe_storage.cpp and
admission budgets in test_moe_config.cpp. Exercise Q4CpuOffload,
Q4CudaMigration and Q4CpuDecoder plus the existing DSV2 storage tests.
Preserve the two-argument synchronous control and shared ExpertCache.
Require one generation per row, layer-qualified identities, event-fenced
leases, one-slot repeated moves, exact victim order, payload bytes,
allocation and injected failure retry. A soft generation never overrides
a hard lease. No real weights or reference inputs in this suite.

## Private hybrid execution

Use [hybrid verification](../../../docs/hybrid_verification.md) with the
existing filters. Keep Q4CpuGemm.Ordered*, Q4CpuOffload, Q4CudaOffload and
Q4CudaMigration in the draft selection. Run the latter three ten times
with --gtest_repeat=10. A full ordered run requires AVX-512F/DQ and OS state.
Keep activation, lease, job failure and one-slot tests synthetic.
Check draft-OFF DSV2 storage separately. Keep CPU completions distinct
from migration hits and exclude failed batches from result publication.

## Short-context candidate

Use the [generation freeze](../../../docs/testing/qwen4-test-matrix.md).
The GDN output gate is sigmoid for this export. The convolution still
uses SiLU. Include Q4CudaHc.PerHeadSigmoidAndLegacySiluGateAfterNormalization
and the added Q4CpuDecoder and Q4CpuChat cases via existing filters.
Check defaults separately with no Golden path. Any old capture made before
the sigmoid correction is historical only. An arithmetic mismatch must
remain visible even when the generation tasks succeed.

For the precision rerun include the widened GEMV check and
Q4CudaActivation.RoutedProductAndDownQuantizerAgreeOnNonblockingStream.
The Release selections now contain 54 CPU and 40 CUDA cases with drafts,
29 and 14 without, plus 13 serial integration cases per build. Expect
30 memcheck and 27 synccheck cases. Use current captures for validation.
The Golden mean NLL and top-eight comparison must retain independent
NumPy, cached BF16 and cross-policy results separately.

For the BF16 session use the same filters. Expect 54 CPU, 41 CUDA,
13 integrations and 31/28 sanitizer cases in q4-verify. The draft-off
counts are unchanged. Keep native GDN epsilon at 1e-6 in the synthetic
reference. Preserve ordered profiler timing and separate the BF16
connected, generation and native reports. See Golden BF16_RESULTS.md.

## Isolated QSA work

For codex/q4-qsa-kv use the isolated BlackwellLLM-QSA checkout.
Read docs/QSA_CONTRACT.md before modifying owners or page representations.
Use tests/validation/test_q4_pages.cpp for lifecycle, codec and private cache
rollback. Preserve the existing indexer, full attention and recurrence controls.
Run the Q4CpuPages.* and Q4CudaPages.* suites plus the filter in the handoff.
Keep all Engine fixtures weight-free. Separate explicit decode from a one-row
prompt and retain original BF16 K/V for every subsequent prefill.

## Development consolidation

For develop, use docs/handoffs/develop-verification.md for the two clean
core-release configurations and host and device memory checks. Keep
BLACKWELL_Q4_DRAFTS off and the Golden directory empty in the default
tree. Two historical Q4-named shared safety tests run with drafts off.
Check public refusal before shards, not just test name counts. The draft
build adds CPU expert, migration, page publication and recurrent controls.
Keep single-owner telemetry explicit and preserve all numeric gates.

## Interactive chat on develop

Follow [the chat contract](../../../docs/CHAT.md). Test metadata, default
resolution, precedence, invalid combinations, memory bounds and CLI argument
handling with synthetic fixtures. Cover both draft configurations. Keep
the default build weight-free and verify that Q4 refuses session creation
when disabled. In both builds check dense MoE rejection and the `--serve`
guard. Exercise Q4 team and slot sizing with explicit limits and unpinned
defaults. Auto sizing may reduce only unpinned values. Verify that manual
requests fail when infeasible and that changing a preference cannot relax
precision or context constraints.

Extend `tests/validation/test_inference_session.cpp` for interface checks.
Select `InferenceChat.*` in both builds and add
`Q4CpuDecoder.AutomaticResourceTuningPreservesExplicitLimits` with drafts on.
Check the CLI, headers and guide together when changing a flag or default.
Route real model, cancellation, continuation, reset and streaming replay to
the paired Golden worktree. Record pre-turn and committed positions, token
IDs, context errors and follow-up results. Keep performance measurements
and quality scores separate from lifecycle verification.

## Grouped prompt execution on develop

Follow the [development matrix](../../../docs/testing/develop-acceptance.md).
A tiled PLE read alone cannot establish multirow execution. Check layer output
extents, exact per-row logits, demand counts including grouped users, page
crossing, decode, cancellation and continued prefill in Golden. In Engine,
exercise mask bounds before migration, generation age and demand frequency,
status reuse and typed cancellation with the original synthetic suites.
Account for a fixed pool separately from its live slots. Verify one-byte
deficits on every budget before attempting a real allocation. Keep planning
allowances separate from measured payload and peak memory.
