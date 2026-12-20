# Tensor Core QSA prefill results

> Historical Wave 5 snapshot. Original paths and commands describe that run. Use the [canonical workflow](../workspace/DEVELOPMENT_WORKFLOW.md) and [archive map](../workspace/EXPERIMENT_ARCHIVE.md) for current builds and archived inputs.

**Keep the ordered reference as default.** SM120 MMA accelerated isolated attention in all 24 median comparisons, but changed 42,173 of 34,603,008 gated BF16-grid values on captured inputs. The historical zero-difference gate fails. No cosine threshold has been substituted. Native BF16 upstream parity and the inherited answer failures remain separate open issues.

Engine e2b9f6536ab89ccffe0a72cbcb1c56a75ffdb71a supplied the measured CUDA code. The Wave 5 integration picked it up as b9eead95c7ae5de8124e23b456060a29f0f0bcd3. Golden 8f866a97ecd45baaf3e91b4e67543d1bf50b4f31 contains the standalone replay, frozen inputs manifest, per-head measurements, timing trials and report. This comparison precedes the integration of sparse RAM descriptors. It isolates the original GPU BF16 table and excludes the indexer, model loading, other layers, PCIe traffic, sampling and output projection. Use the integration acceptance record for full-model tests.

## Dispatch and arithmetic

[The backend](../../src/kernels/q4_tensor.cuh) uses a warp per 16 selected keys and eight adjacent query heads for transposed BF16 MMA with FP32 accumulators. The second product transposes V in registers. Two warp-local staging tiles use asynchronous 16-byte copies for aligned sources, scalar loads otherwise and zero padding for tails. Resolving four addresses per lane avoids the earlier global pointer workspace and its address kernel. Launch grids shrink with causal support. Eight heads reuse payloads for each of the two KV groups. No indexer approximation, altered RoPE or extra quantization is involved.

The production compact selector removes duplicates and masks future and negative IDs. The dot rounds to BF16 before division by 16. One FP32 denominator covers all selected positions. Preserve physical residues, CUB reductions and BF16 probability rounding before V. A one-pass online numerator would skip that probability boundary. Instead, at most 32 queries share reusable scratch with 2,064 BF16 entries per head, including padding. Compact metadata costs 8,720 bytes per query. Maximum scratch for 64 queries is 2,671,616 bytes inside existing session storage. No dense context-length matrix or additional GPU allocation.

Only explicit tensor wide prefill uses MMA. Decode uses reference arithmetic. Native small transactions retain their existing bypass. With RAM backing, the integrated overflow path computes one query at a time using ordered reference arithmetic and counts tiled queries. Such mixed paths may change numerical outputs as physical budgets change. Never infer lossless cache corruption from a comparison between different reduction orders. Require reference versus reference for that test.

The Wave 3 report in Golden WAVE3_OPERATORS.md rejected all 88 ordinary MMA attention cells by bitwise comparison. The former combined MMA changed 114,719 connected elements across overlapping windows. Different coverage prevents comparing that count directly to the new disjoint sweep. The current cause remains reassociation of FP32 reductions in QK and PV. The ordered and tensor paths both receive the same captured IDs.

## Output diagnostics

Real inputs are frozen Wave 3 decoder captures at layers 3 and 11. The harness reprojects the original activations with BF16 weights, normalizes and rotates each absolute position and reuses the recorded indexer IDs. It covers every position once per layer. Code and seeded random inputs characterize the error distribution. A separate 128-token prose prompt tests transfer to a held-out family. The adversarial set exercises unaligned pages, duplicate, future and negative IDs, empty support and partial tiles. One-hot V with an open gate exposes post-rounding probabilities on this set. Maximum total variation after renormalization is 0.000589301. Probability divergence was not recorded on real activations.

Per-head results use 256 channels after gating. P0.1 is the 0.1st percentile. Relative L2 uses the reference norm. The analyzer omits cosine if either norm is at most 1e-12 and relative L2 when the reference norm is at most 1e-12. The two synthetic sets include 128 exact-zero heads, all reproduced, and the random set includes 64 additional near-zero heads. No NaN or infinity occurred. Every set has median cosine 1.

| Input | Changed heads / total | Min cosine | P0.1 cosine | Max relative L2 | Max absolute | Max absolute norm drift |
|---|---:|---:|---:|---:|---:|---:|
| Code L3 | 9,175 / 65,536 | .999974690 | .999997867 | .008012 | .0078125 | .007698 |
| Code L11 | 9,109 / 65,536 | .999913393 | .999998507 | .015159 | .01953125 | .024697 |
| Prose L3 | 29 / 2,048 | .999991753 | .999999076 | .004226 | .001953125 | .001637 |
| Prose L11 | 24 / 2,048 | .999995169 | .999999267 | .003531 | .0078125 | .004330 |
| Random | 52 / 3,632 | .999975213 | .999999334 | .007809 | .00390625 | .008121 |
| Adversarial | 6 / 3,632 | .999992081 | .999999970 | .004049 | .00048828125 | .000098 |

Query-level metrics concatenate all 16 heads. The minimum cosine at code L11 position 1298 masks a larger individual error at head 13 of that query. Layer averages cannot stand in for low-tail checks.

| Input | Changed queries / total | Min cosine | P0.1 cosine | Max relative L2 | Max absolute norm drift |
|---|---:|---:|---:|---:|---:|
| Code L3 | 3,468 / 4,096 | .999998284 | .999998924 | .001865 | .002385 |
| Code L11 | 3,363 / 4,096 | .999991527 | .999999360 | .004155 | .006745 |
| Prose L3 | 21 / 128 | .999999452 | .999999501 | .001049 | .000411 |
| Prose L11 | 21 / 128 | .999999535 | .999999581 | .000972 | .001193 |
| Random | 44 / 227 | .999998404 | .999998697 | .001796 | .001864 |
| Adversarial | 6 / 227 | .999999526 | .999999628 | .000975 | .000024 |

Coverage is insufficient to set a new acceptance criterion. Only two layers, one long code input and one short prose input are represented. Promotion requires a predeclared error budget informed by quality, independent multi-layer validation on unseen long prompts, ordered routing, logits and generation comparisons. This harness cannot establish those properties.

## Performance

RTX 5070 SM120, CUDA 13.2, two warmup rounds and six alternating-order paired rounds per cell. Each CUDA event interval includes compaction and all attention dispatches, split into 64-query slices. The reference is intra-head SIMT for full slices. Existing context equals end minus width. The median of cell median paired speedups was 1.435×, ranging from 1.182× to 1.475×. Individual rounds include losses. No TTFT conclusion follows. Table entries give reference / candidate median milliseconds for layer 3. Golden evidence/wave5/tensor/report.json also gives layer 11 and paired ratios. Raw trials are in times.csv.

| Prefix end | 128 | 256 | 512 | 1024 |
|---:|---:|---:|---:|---:|
| 1024 | .604 / .458 | 1.101 / .823 | 1.891 / 1.451 | 2.987 / 2.347 |
| 2055 | 1.156 / .801 | 2.203 / 1.523 | 4.115 / 2.846 | 7.153 / 5.161 |
| 4096 | 1.183 / .812 | 2.326 / 1.596 | 4.668 / 3.170 | 9.778 / 6.766 |

PTXAS reported zero spills. QK, normalization and PV used 48 / 40 / 48 registers per thread and 18,432 / 12,360 / 9,216 shared bytes per block respectively. Achieved Tensor Core utilization, bandwidth and occupancy were not profiled in this run.

## Integrated TTFT and generation

The [full-model sweep](../../../Golden/evidence/wave5/runs/widths.json) used synchronous dynamic BF16 RAM backing, 256 initial clean slots, 768 replicated expert slots, capacity 4,096 and a tile ceiling of 1,024. The four successive digit prompts included formatting and used exactly one physical tile each. The model generated one token after each prompt. Each backend completed one warmup sequence and two timed repetitions with reset. Both used the same executable and no overflow query. Median TTFT excludes loading.

| Physical width | Prior positions | Reference ms | Tensor ms | Reference / tensor output ID |
|---:|---:|---:|---:|---|
| 128 | 0 | 1,041.80 | 1,041.85 | 4639 / 4639 |
| 256 | 129 | 1,461.36 | 1,439.53 | 2064 / 4639 |
| 512 | 386 | 2,215.41 | 2,190.79 | 2064 / 4639 |
| 1,024 | 899 | 3,673.34 | 3,618.26 | 760 / 2064 |

Visible IDs were stable across all three repetitions of each backend. They diverged on the second turn. The two later comparisons have the same lengths but different generated histories, so the timings include possible routing and expert-traffic differences. The observed 0–1.5% differences in TTFT provide insufficient evidence of an end-to-end benefit.

The separate [short matrix](EXPERT_KV_BUDGET_TRADEOFF.md) used identical prompts after each reset. All three 12-token greedy trials agreed for the first five tokens, then diverged at token six. The reference chose 2468 and both tensor profiles chose 635. Prefill expert misses changed from 3,868 to 3,864. This indicates changed expert demand. No complete ordered router trace or independent quality score was obtained. Both the strict numerical and generation gates remain closed.

## Reproduction

In the paired Golden checkout, the offline command verifies all 142,432 per-head rows and 288 timing intervals and reconstructs per-query metrics. Use Python with NumPy. The archived replay directory is read-only. Compare its file hashes with evidence/wave5/tensor/inputs.json before a fresh GPU replay. Use a fresh output directory or preserve existing results. The harness writes heads.csv and times.csv into the working directory. Coordinate the GPU with the integration owner and wait until interactive traffic is idle.

~~~powershell
Set-Location D:/Projects/w5/tensor/G
$evidence='evidence/wave5/tensor'
New-Item -ItemType Directory -Force out/check | Out-Null
python -B scripts/q4_wave5_tensor.py $evidence --check "$evidence/report.json" --queries out/check/queries.csv
$env:Q4_ENGINE_ROOT='D:\Projects\w5\tensor\E'
$archive='D:\Projects\BW-Golden-QSA-Prefill\out'
$inputs=Get-Content "$evidence/inputs.json" -Raw | ConvertFrom-Json -AsHashtable
foreach ($file in $inputs.Keys) {
    if ((Get-FileHash (Join-Path $archive $file)).Hash -ne $inputs[$file]) { throw $file }
}
./scripts/build_q4_wave5_tensor.cmd
if ($LASTEXITCODE) { throw 'Build failed' }
Copy-Item out/wave5/tensor.exe out/check
$mutex=[Threading.Mutex]::new($false,'Local\BWQ4PrecisionGPU')
$held=$false
Push-Location out/check
try {
    try { $held=$mutex.WaitOne() } catch [Threading.AbandonedMutexException] { $held=$true }
    ./tensor.exe $archive
    if ($LASTEXITCODE) { throw 'Replay failed' }
} finally {
    if ($held) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
    Pop-Location
}
python -B scripts/q4_wave5_tensor.py out/check --queries out/check/new-queries.csv --check "$evidence/report.json"
~~~

The offline replay matched the raw result digest and generated an identical query CSV. The frozen-output check detects changes against this experimental backend. The historical acceptance gate still compares every output bit to ordered SIMT.
