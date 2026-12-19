---
name: q4-test-maintenance
description: Maintain private Qwen4 synthetic MoE validation cases and audit orchestration evidence in BlackwellLLM-MoE. Use for Q4 operator or safety changes and draft handoffs.
---

# Q4 synthetic checks

Baseline pair `(a8be937, q4-synthetic-v1)`. See [the launch and review record](../../../docs/handoffs/qwen4-drafts.md). Record the actual `(engine_ref, golden_ref_or_suite)` for every run, including local changes. Keep public creation, templates, CLI, COM, bridge and UI untouched. Abstain from network access, model reads, dump generation, benchmarks, tuning loops and hand PTX.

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

## Private CPU expert experiments

Use [the CPU contract](../../../docs/cpu_expert_contract.md) and
[verification matrix](../../../docs/cpu_expert_verification.md). Reuse
Q4CpuGemm and Q4CudaOffload, including shared synthetic records in
tests/common/moe_fixture.h. Build the isolated draft and default trees
separately. Verify the Release objects postdate the changed sources.
Require correct dispatch for simulated missing features as well as native
execution. Keep CPUID, XCR0, fallback and scalar code at baseline ISA.
Use source-local precise FP32 and noinline SIMD entry points. Never enable
AVX-512 for the whole application to make one helper compile.

Exercise invalid or overlapping planes, signed-zero ties, unequal input
scales, failed jobs, drain, concurrent readers, conflicting swaps and
per-key completion counts after migration. Run host AddressSanitizer on
the actual test hosts and changed objects. An ignored sanitizer flag is
an unsupported check. Retain the pass count and diagnostic runtime proof.

Only when explicitly authorized, use Golden for real weights. Follow
[the CPU handoff](../../../docs/cpu_expert_results.md). Verify the CPU XML
marker, independent product and down checks and original-score joins.
Measure a matched GPU prefix for every split. Count jobs ready at the join
and compare total branch time to the control. Keep activation copies,
synthetic peak arithmetic and decode probes separate from the timed path.
