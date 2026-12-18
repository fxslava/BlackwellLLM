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
