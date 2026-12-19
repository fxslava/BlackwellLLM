---
name: golden-dumps
description: Maintain external PyTorch references and real-checkpoint parity while keeping core tests model-free.
---

# Golden verification

Read [the migration inventory](../../../docs/testing/golden-migration-plan.md) before changing any fixture. The external source root is `D:\Projects\BlackwellLLM-Golden` (G). Keep new reference Python, expensive tensors and checkpoint cases there. Ignore dumps and shards. Core owns the reusable C++ harness, synthetic CPU/CUDA checks and product code. No new integration tests by default in core. New unit tests here are restricted to MoE components. Preserve remaining Wave B/C consumers and LFS data until migrated and verified one family at a time.

## Run one selected prefix

Use G's `README.md`. Configure the engine with `-DBLACKWELL_GOLDEN_DIR=<G>`, build `golden_tests` and run from G. Supply explicit local `$model` and `$exe` paths. Use `--layers 8` for Stage E.

```powershell
$env:HF_HUB_OFFLINE = '1'
python scripts/check_prefix.py --layers 4
python scripts/check_prefix.py --layers 4 --model-dir "$model" --exe "$exe"
```

The first command inspects local dumps only. Require `RealGateAndTopK` and `OffloadedDecoder` to run at each requested depth. Missing inputs, provenance mismatches and skips fail acceptance. Plain `ctest -L integration` is synthetic by default. Never trigger the GLM-4 four-prompt baseline in routine verification.

## Generate and compare

- Use G's `scripts/generate_qwen36_moe.py --model-dir <local> --moe-layers 4 --moe-tokens 9707 11 1879 0` only when regeneration is requested. Parameterize checkpoint, layer selection, tokens and output directory. Register additional depths once across generator, wrapper and parameterized reader. Avoid copied per-depth cases. Write only under G's ignored `dumps/`. Keep separate folders per token run.
- Derive required keys from validated geometry and the local index. Check shard identity, bounds, shape, dtype, overlapping ranges and membership. Exclude partial shards. Never fetch, modify a checkpoint or weaken full-model loading. Slice expert banks on demand. Stage D uses layers 0–3 and E uses 0–7. The result is a hidden state.
- Record revision, config/index hashes, precision, versions, tokens and ordered layer types. Publish `meta.json` last. Match engine recurrent `[H,Dk,Dv]` and convolution `[channels,K-1]` history, removing the oldest HF window column. Recheck layouts after library upgrades. FP8 scaled-MM hooks also require byte-count validation.
- Keep BF16 weights and CPU FP32 activations, routing and accumulation. Compare exact expert IDs away from ties, scores, routed/shared contributions, hidden rows, recurrent state, convolution and KV. Test sequential, reset, chunked prefill and forced decode with 16 and one effective slot. Compare against G's recorded thresholds. Trace the first mismatch before altering any tolerance.
- For geometry changes update the generator, manifest contract, docs and reader together. Regenerate in G, compare both versions and record pass/skip counts. Never commit new binaries to the engine. A new family requires verified metadata, tensor layouts and independent reference semantics.

## Q4 orchestration only

Baseline pair `(a8be937, 658b5e5)`. The external `tests/integration/test_qwen36_moe.cpp` also hosts the gated `Synthetic/Q4Projection` cases. Extend the layer, first expert, count and M/N/K parameter table. Keep the arithmetic CPU decoder independent of the CUDA lookup table. Check the completion flag before each comparison. These bounded inputs allow exact equality. Do not extrapolate to ModelOpt or set tolerances for real weights from this suite.

Use PowerShell from the MoE tree with the populated offline cache. Serialize GPU runs. Preserve 1,536 MiB free. No network, downloads, benchmark or autotune loops, PTX tuning, real models or fixture generation during this orchestration pass. Never stage unrelated scripts. Record actual pairs, pass counts, and any local changes. Keep each text log below 1 MiB.

```powershell
$env:VCToolsVersion = '14.43.34808'
$env:HF_HUB_OFFLINE = '1'
$g = 'D:/Projects/BlackwellLLM-Golden'
$b = 'out/build/core-Release'
if (!(Test-Path "$b/CMakeCache.txt")) { throw 'Missing local dependency cache' }
try {
    cmake --preset core-release -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_UPDATES_DISCONNECTED=ON -DBLACKWELL_Q4_DRAFTS=ON "-DBLACKWELL_GOLDEN_DIR:PATH=$g"
    if ($LASTEXITCODE) { throw 'Configure failed' }
    cmake --build $b --config Release --target golden_tests --parallel 4
    if ($LASTEXITCODE) { throw 'Build failed' }
    "($(git rev-parse --short HEAD), $(git -C $g rev-parse --short HEAD))" > out/q4-golden.log
    & "$b/tests/Release/golden_tests.exe" '--gtest_filter=Synthetic/Q4Projection.*' >> out/q4-golden.log
    if ($LASTEXITCODE) { throw 'Projection failed' }
    Get-Content out/q4-golden.log
} finally {
    cmake --preset core-release -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_UPDATES_DISCONNECTED=ON -DBLACKWELL_Q4_DRAFTS=OFF
    if ($LASTEXITCODE) { throw 'Restore failed' }
    cmake --build $b --config Release --target validation_tests integration_tests --parallel 4
    if ($LASTEXITCODE) { throw 'Default build failed' }
}
```

Require every parameter to pass (three at baseline), no skips. Verify Golden path empty and drafts off after restoration. Keep future approved draft fixture sets under G's ignored `dumps/qwen4/<slice>/`, at most 64 MiB total per slice including manifest. Reduce rows or expert count before generation if necessary. Require revision, metadata hashes, tensor byte ranges and scale axes, independent PLE/indexer and history evidence, Unicode and stop-token vectors before advancing real support.

## Q4 Stage 3 offline verification

For authorized parity use the isolated draft-enabled build in Golden's
README. Leave the finalized model read-only. Never invoke acquisition from
a test. Use `scripts/check_q4_stage.py --stage Integrity` or CrossShard with
`--exe` for full rehash plus split-expert numerical checks. Keep Layer0,
Ple and Both. Run `scripts/q4_semantics.py --mode <mode> --exe <golden_tests>`
for Activation, Hyper, Ngram and Indexer. With no executable only the Python
oracle runs. Require completed XML cases, no skips. Use pinned geometry,
FP32 reference mode, explicit seeds and unchanged independent thresholds.

Set BLACKWELL_Q4_CHAIN=1 only for Layer0 connected expert branches,
separately from BLACKWELL_Q4_TRACE=1 for isolated projections. Compare
both variants in each residency mode, preserve raw times and trace again
with Nsight Systems. Use q4_cpm.py --chain for connected traces only.
These fixed-route checks stop before router-weighted accumulation.
Keep real logs, trace pairs and temporary references in Golden.

## Q4 full decoder

Follow the external README section Session Q4 full decoder verification
for explicit, authorized offline runs. Use Q4Stage.Decoder only from Golden
with the draft build. Run Integrity first. Require fresh captures before
comparing, switching modes for replay or timing. Preserve the portable and
ordered results separately. Use BLACKWELL_Q4_NUMPY=1
to produce out/q4-portable for the unchanged NumPy oracle. Leave it unset
for out/q4-decoder and --ordered. The cross-policy mismatch beginning at
layer 7 is retained. Neither mode certifies other numerical schedules.
Never replace a reference with captured layer inputs for acceptance.
The decoder CPM switch expects eight ranges (first and three repeats for
both prefill and forced decode). Preserve independent cold-cache labels,
peak working set, pinned payload, physical read observations and GPU reserve.

## Expert residency

Use the external README's Session Q4 expert residency replay in Golden.
Only synchronous ordered execution may write the control. Preserve the
paired route CSV and binary. Use ASYNC only with REPLAY_ONLY, matching
SLOTS and PROTECTION, and require q4_routes.py --verify on the replay.
Check every victim and hit as well as payloads, complete logits, hidden
states and routing. Disable ROUTES for timing. Compare equal capacities
first. Keep queue traffic separate from clear, scratch and PLE transfers.
Verify four samples per mode and event edges in q4_cpm.py --decoder.

## Hybrid decoder

Follow HYBRID.md in Golden. Generate the synchronous control before setting
ASYNC and REPLAY_ONLY. Hybrid modes use the Q4Stage.Decoder fixture only.
Keep CONNECTED separate from ROUTES, BASELINE and transfer probes.
The held-out comparison uses a distinct connected-reference.bin written
by the async GPU baseline. Compare each mode on the same tokens, slots
and protection. Preserve failed comparisons. Profile separately with
q4_cpm.py --decoder --samples 4 --hybrid and retain CPU count markers.
Worker wall occupancy and pre-return stalls do not measure hardware
utilization or exact completion timestamps.

## Q4 short-context follow-up

Use Golden GENERATION.md with Q4Stage.Decoder only. Rehash and regenerate
both policy fixtures after changing a model equation. Preserve exact IDs,
raw token bytes, first divergent layer, original row bounds, and failed
acceptance decisions. Verify the input and result manifests belong to the
same run. Do not mix the former SiLU gate captures with sigmoid outputs.
No model Python imports, no fallback to the compatibility chat template,
and no measured-quality claims from teacher-forced replay alone.

## Isolated QSA work

For codex/q4-qsa-kv use the isolated BlackwellLLM-Golden-QSA and
BlackwellLLM-QSA pair. Follow Golden QSA_TESTS.md and QSA_RESULTS.md.
Use q4_semantics.py --mode Indexer for parity, IndexerPerf only for timing.
QSA_KV distinguishes legacy, gpu, ram, gpu_int8 and ram_int8 storage from
the independently selected expert policy. Never reuse a stale reference.
Do not infer model quality from an operator result or accept an empty filter.

## Development consolidation

On develop, use the paired Golden DEVELOP.md procedure. Set Q4_ENGINE_ROOT
to the checkout that supplied Q4_EXE. Require matching revision output.
BLACKWELL_Q4_CPU=1 is a CrossShard verification selector. Check the
cpu_probe XML property and never infer ISA coverage from a skipped or
GPU-only fixture. Keep timing selectors separate. Use fresh independent
and native references. Compare same-mode captures against their own prior
files before labeling a known failure. No performance or public approval
follows from development admission.

## Local chat evidence on develop

Use the paired Golden checkout for [interactive chat](../../../docs/CHAT.md)
verification. Keep its `CLI_RESULTS.md` synchronized with the run. Record
the Engine and Golden revisions, build flags, model
identity, CLI arguments and complete effective configuration. Check Q4
without a model override and Qwen3.5 with an explicit directory. Capture a
completed reply, continuation, mid-stream cancellation, retry, reset and
context overflow. Compare token IDs and committed positions under the same
template and sampling settings. Treat streamed bytes from a cancelled turn
as provisional. Require a completed turn for runtime acceptance.

Preserve three separate records. Verification covers deterministic behavior
and rollback. Performance covers timings with the same warmup, prompt,
output length and placement. Quality uses the existing Golden evaluators,
including failures. Do not treat successful interaction as native parity or
a quality pass. Keep large logs and all checkpoint artifacts out of Engine.
