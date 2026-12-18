# BlackwellLLM Golden verification

Wave A extracts the existing `Hybrid/QwenMoePrefix` tests and their CPU oracle from BlackwellLLM-MoE at `88f1291`. The C++ consumer uses the engine checkout with the Wave A CMake changes. Keep this directory separate. Only source and instructions belong in Git. Dumps are local and regenerable. Never store model shards here.

## Inspect without a checkpoint

Run in this directory with Python 3.10+. This checks the completion marker, tokens, branch sizes, expert range, finite row values and presence of state files. It does not run CUDA or establish parity.

```powershell
4,8 | ForEach-Object { python scripts/check_prefix.py --layers $_ }
```

## Build and run on demand

In PowerShell, start with a configured Release engine tree (see the engine's `docs/testing/golden-migration-plan.md`). Set `$model` to an explicitly selected local Qwen3.6 BF16 directory. Do not fetch missing shards. Serialize GPU runs and keep 1,536 MiB free. The compiler and architecture must match the engine.

```powershell
$golden = (Get-Location).Path
$core = 'D:/Projects/BlackwellLLM-MoE'
$b = "$core/out/build/x64-Release"
$env:HF_HUB_OFFLINE = '1'
$env:VCToolsVersion = '14.43.34808'
cmake -S $core -B $b "-DBLACKWELL_GOLDEN_DIR=$golden" -DBLACKWELL_LEGACY_PARITY=OFF
if ($LASTEXITCODE) { throw 'configure failed' }
cmake --build $b --config Release --target golden_tests --parallel 4
if ($LASTEXITCODE) { throw 'build failed' }
$exe = "$b/tests/Release/golden_tests.exe"
foreach ($d in 4,8) {
    python scripts/check_prefix.py --layers $d --model-dir "$model" --exe $exe
    if ($LASTEXITCODE) { throw "Parity failed at $d layers" }
}
```

The wrapper checks the config and index SHA-256 values before running both cases and rejects skipped or absent cases. The raw GTest uses `BLACKWELL_MOE_MODEL` and `BLACKWELL_MOE_DUMPS_4` or `BLACKWELL_MOE_DUMPS_8`. Without selection it skips. Reset the engine cache with `cmake -S $core -B $b -DBLACKWELL_GOLDEN_DIR:PATH=` when finished.

## Regenerate only when required

The original reference used Python with NumPy, safetensors, Transformers 5.8.1 and PyTorch 2.13.0.dev20260516+cu130 on CPU. Use an existing local environment. Stage D needs embeddings and layers 0–3, E needs 0–7. The local index maps these to complete shards 1–3 and 1–5 respectively at revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`. Never treat a partial file as a shard. Keep different token runs in distinct directories.

```powershell
$env:OMP_NUM_THREADS = '4'
$d = 4
python scripts/generate_qwen36_moe.py --model-dir "$model" --moe-layers $d --moe-tokens 9707 11 1879 0 --out-dir "dumps/recheck_$d"
if ($LASTEXITCODE) { throw 'incomplete fixture' }
python scripts/check_prefix.py --layers $d --dumps "dumps/recheck_$d" --model-dir "$model" --exe $exe
```

Default output is `dumps/qwen36_moe_<depth>`. The generator writes `meta.json` last. Use 2–128 token IDs including the forced final input. A 66-token run crosses the 64-row prefill tile. The registered depths are 4 and 8. Extend the depth list in the generator, checker and GTest instantiation together only after checking the new layer schedule and available keys.

Weights are BF16. Compute and sums stay FP32. Require exact expert IDs, isolated logit and score max errors below `2e-5` and `2e-6`, relative L2 below `1e-3` and max error below `2e-3 * reference_peak + 1e-6`. Wave A checks rows separately, so earlier chunk-wide numbers may differ. Verify state, reset, forced decode, 16 and one effective slot, read accounting and headroom. The prefix produces hidden states only.
