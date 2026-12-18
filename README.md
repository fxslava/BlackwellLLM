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
## Q4 NVFP4 range gate

Verified pair `(132c249, c03c154)`, suite `q4-nvfp4-ranges-v1`. Pinned [NVIDIA export](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22). This gate reads verified fragments in Golden. Public loading and generation remain disabled. No remote model code runs.

The standalone acquisition command is **only** for explicitly authorized range access outside build/test orchestration. The populated cache needs no network. Run from Golden with Python 3.11 and requests 2.34.2.

```powershell
python scripts/fetch_q4_ranges.py --fetch
```

The pinned table in `scripts/q4_ranges.json` contains revision, file sizes, source ETags, header and payload range hashes and independent oracle hashes. The fetcher requires exact HTTP 206 ranges, identity encoding and stable file identity. It caps requests at 16 MiB, total requested bytes at 60 MiB, connect/read waits at 4/10 seconds and checks a 180-second deadline between chunks. No whole shards or automatic retries. An existing corrupt file fails verification. All fixtures stay under ignored `dumps/qwen4/<revision>/`. The unique source bytes total 35,798,271 including config, index, four headers and nine sample ranges. Each temporary CPU oracle adds 12 MiB, one at a time. Keep this gate below 64 MiB on disk.

### Offline verification

Use NumPy 2.4.4 and ml_dtypes 0.5.4. `python scripts/check_q4.py` audits metadata and computes CPU hashes only. Select an individual pinned pair with `--slice 20 127`. To compare with the GPU, start from Golden with the populated offline engine cache and run serially.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:VCToolsVersion = '14.43.34808'
$core = 'D:/Projects/BlackwellLLM-MoE'
$b = "$core/out/build/core-Release"
$g = (Get-Location).Path
if (!(Test-Path "$b/CMakeCache.txt")) { throw 'Missing local dependency cache' }
try {
    cmake -S $core --preset core-release -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_UPDATES_DISCONNECTED=ON -DBLACKWELL_Q4_DRAFTS=ON "-DBLACKWELL_GOLDEN_DIR:PATH=$g"
    if ($LASTEXITCODE) { throw 'Configure failed' }
    cmake --build $b --config Release --target golden_tests --parallel 4
    if ($LASTEXITCODE) { throw 'Build failed' }
    python scripts/check_q4.py --negative-controls --exe "$b/tests/Release/golden_tests.exe"
    if ($LASTEXITCODE) { throw 'Q4 verification failed' }
} finally {
    cmake -S $core --preset core-release -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_UPDATES_DISCONNECTED=ON -DBLACKWELL_Q4_DRAFTS=OFF
    if ($LASTEXITCODE) { throw 'Restore failed' }
    cmake --build $b --config Release --target validation_tests integration_tests --parallel 4
    if ($LASTEXITCODE) { throw 'Default build failed' }
}
```

Record actual engine and Golden refs with results in `out/q4-dequant.log` (1 MiB cap). Require three completed XML cases per selected expert. At baseline the full selection is (layer, expert) = (0,0), (20,127), (39,255). Add samples by pinning the new three exact range hashes, CPU oracle hash and `SAMPLES` entry together. Each range must be gap-free within one physical shard. The projection parameters are down [2048,512], gate and up [512,2048]. Check shape changes in the header validator and both readers together.

[ModelOpt NVFP4](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/quantization/qtensor/nvfp4_tensor.py) defines even K in the low nibble, odd K in the high nibble and consecutive groups of 16 on the last axis. The [exporter](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/export/unified_export_hf.py) separates activation and weight scales. The independent CPU decoder uses ml_dtypes for both E2M1 and E4M3FN. It multiplies each E2M1 value by the FP32 product of its block scale and weight_scale_2. The CUDA test converts raw E4M3 through the CUDA SDK and sends identity tiles through the private GEMM. Exact numeric equality is required for every entry, including columns crossing block boundaries. A separate activation multiplier probe does not test activation quantization. Negative controls mutate only temporary output and must fail at a weight comparison.

Recorded results in Golden are `out/q4-dequant.log` (9/9, 9,437,184 weights), `out/q4-regression.log` (3/3 synthetic) and `out/q4-negative.log` (range, digest and numerical rejection probes). No BF16 source checkpoint, original calibration data, or end-to-end logits were used.
