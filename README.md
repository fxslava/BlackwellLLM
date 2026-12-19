# BlackwellLLM Golden verification

The [BF16 session](BF16_RESULTS.md) pairs Engine 43ccf9b and Golden
588c908. BF16 is opt-in. The original ordered and NumPy paths remain
available. Public generation is NO-GO. Earlier results follow.

The latest [Q4 precision rerun](PRECISION_RESULTS.md) pairs Engine
c95685e with Golden bbba50d. Use [the current reproduction procedure](GENERATION.md).
Private scheduling parity passed. Generation quality and native parity
failed. Earlier checkpoints below are historical.

## Qwen4 generation · private only

[Reproduction](GENERATION.md) and [measured acceptance results](GENERATION_RESULTS.md)
cover Engine fb8c54c and Golden 2b09e53, with diagnostics 13c793d.
Older results in this README and HYBRID.md predate the linear sigmoid
gate correction. Do not mix captures. Public generation remains NO-GO.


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
## Staged Q4 checkpoint gate (historical stages 1-2)

Requested baseline `(132c249, 658b5e5, 00b1f612ea8c24739c2fc38d010d92ce54349e22)`. Acquisition started at `(ff82405, f73397d)`. Verification code pair `(23491a2, 71c4d25)` at the same revision. The earlier baseline predates the real-data harness. Keep the read-only model directory separate from the ignored transient Golden probes.

### Acquisition outside orchestration

Only the dedicated fetcher writes to `F:/AI/models/Qwen4-35B-A3B-NVFP4`. When explicitly authorized to acquire or resume Stage 1, run `python scripts/fetch_q4_staged.py --fetch` from Golden. Add `--metadata-only` for preflight only. Never invoke this from tests. The pinned allowlist is layer 0 (shard 2) followed by the PLE table (shard 1). The manifest at `artifacts/qwen4-nvfp4-manifest.json` records digest-verified files, the inventory and missing shards. Partial downloads and journals are private to the fetcher. A verified shard gets its final name only after the entire SHA-256 matches. Never execute downloaded tokenizer Python. No Stage 3 command is part of this gate.

### Offline verification ladder

PowerShell from Golden, with the populated offline engine cache. The normal engine build stays weight-free and drafts off. An isolated verification build opts into private operators. No application or model initialization. Serialize GPU runs and keep at least 1,536 MiB free. Use the same Python environment as the NVFP4 range gate.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:VCToolsVersion = '14.43.34808'
$core = 'D:/Projects/BlackwellLLM-MoE'
$g = (Get-Location).Path
$b = "$core/out/build/q4-verify"
$deps = Get-Content "$core/out/build/core-Release/CMakeCache.txt" | ForEach-Object {
    if ($_ -match '^(FETCHCONTENT_SOURCE_DIR_[^:]+):[^=]+=(.+)$') { "-D$($Matches[1])=$($Matches[2])" }
}
if (!$deps) { throw 'Offline cache missing' }
cmake -S $core --preset core-release -B $b -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_UPDATES_DISCONNECTED=ON -DBLACKWELL_Q4_DRAFTS=ON "-DBLACKWELL_GOLDEN_DIR:PATH=$g" @deps
if ($LASTEXITCODE) { throw 'Configure failed' }
cmake --build $b --config Release --target validation_tests golden_tests --parallel 4
if ($LASTEXITCODE) { throw 'Build failed' }
$v = "$b/tests/Release/validation_tests.exe"
$exe = "$b/tests/Release/golden_tests.exe"
& $v '--gtest_filter=Q4Cpu*.*:Q4Cuda*.*:MoEConfig.*:MoeStorage.*:MoeRouter.*'
if ($LASTEXITCODE) { throw 'Contract failure' }
python scripts/check_q4_stage.py --stage Layer0 --exe $exe
if ($LASTEXITCODE) { throw 'Layer 0 failure' }
python scripts/check_q4_stage.py --stage Ple --exe $exe
if ($LASTEXITCODE) { throw 'PLE failure' }
```

Layer0 runs immediately after shard 2 finalizes. Ple needs only shard 1 plus metadata. Both require the correct manifest, pinned header bytes, exact file lengths and complete coverage of that shard's indexed keys. Use `--stage Both` once both finalize. Add `--rehash` for an independent streaming SHA-256 pass over the selected files. No range-cache payloads, unselected shards or network are needed. Temporary probes stay under `dumps/qwen4/stage/`, capped at 2 MiB per plan, removed on exit. Record actual pairs and results in `out/q4-stage-*.log`, at most 1 MiB per log.

1. Check Layer 0 BF16 attention, shared expert, router and hyper-connection values and shapes, the layer 3 indexer and all 256 sets of 12 routed fields. Compare a deterministic FP32 input through BF16 GEMV and top-8 against independent CPU math. Require exact IDs, logit errors ≤2e-5 and score errors ≤2e-6. Check in-place HC RMSNorm with explicit zero offset, as an operator smoke only.
2. Preload each expert once, close the shard and run the actual top-8 through a single slot. Check 255 host owners plus one GPU owner, cancellation restoring 256 host owners, retry, and no new reads. Check a simulated split using the selected gate in an independent stream. Compare all three projections of the top expert on three dense FP32 rows to independently dequantized FP64 dot products. Require row relative L2 below 1e-5 and max absolute error below 2e-5 times row peak plus 1e-6.
3. Validate 128 PLE part extents and the separate FP32 scalar. Compare Windows allocation-granularity-aligned read-only mappings against C++ range reads at first, middle and last rows of parts 0, 1, 63 and 127. Require exact bytes and scaled E4M3FN values. Check part and row overflow. This verifies addressing and decoding under the explicit multiplier convention. Hashing, trained scale direction and embedding semantics need a trusted model reference.
At pair `(23491a2, 71c4d25, 00b1f612ea8c24739c2fc38d010d92ce54349e22)`, Layer0 passed before the PLE file was available. Both passed together after checksum verification. The one-slot run consumed 256 records without rereads and left 255 host owners plus one GPU owner. Worst row relative L2 was 8.49094e-7. The 12 mapped rows matched exactly at multiplier 0.005126953125. See `out/q4-stage-Both.log`. Hold Stage 3 while activation quantization, hyper-connection semantics, PLE hashing and indexer selection remain open.

### Hot and cold projection replay

Use the isolated Release executable above. The existing staged check accepts an opt-in trace of all eight routed layer-0 experts. It compares each final three-row down, gate and up result to a separate NumPy FP64 dot on independently decoded weights in both residency modes. The compact temporary plan remains below 2 MiB. No new checkpoint inputs are needed.

```powershell
$env:BLACKWELL_Q4_TRACE = '1'
try {
    python scripts/check_q4_stage.py --stage Both --exe $exe
    if ($LASTEXITCODE) { throw 'Staged replay failed' }
    $ns = (Get-Item 'C:/Program Files/NVIDIA Corporation/Nsight Systems*/target*/nsys.exe').FullName
    & $ns profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o out/q4-route (Get-Command python).Source scripts/check_q4_stage.py --stage Layer0 --exe $exe
    if ($LASTEXITCODE) { throw 'Trace failed' }
    python scripts/q4_cpm.py out/q4-route.sqlite
    if ($LASTEXITCODE) { throw 'Replay analysis failed' }
} finally {
    Remove-Item Env:BLACKWELL_Q4_TRACE
}
```

Record the engine and Golden HEADs and manifest revision with each result. Use a fresh output stem for every capture. The unprofiled route clock covers validated dispatch through one 96-byte status download, with a warmup and seven measured repetitions. It excludes router selection, preload, conversion of the fixed route's FP8 scales, reference work and output download. PLE row timings include the first file open. The Python mmap reference runs separately.

The replay uses the single host thread and the observed serialized GPU order. Each GPU start takes the later of host API entry and previous GPU completion plus the measured residual gap. Blocking calls resume after the later of entry and device completion plus their observed return delay. The one-slot transfer stream waits on the default stream before victim download, then drains both DMA directions before reuse. These dependencies permit a single GPU clock only for this probe.

Mask one cost at a time while retaining other measured delays. The swap mask drops the wait-event through upload drain and adjacent host staging gaps. It retains compute submission delays, including cold scheduling effects. Use actual warm replay for residency comparisons. The issue mask removes host launch, reset and event-record API durations. The gap mask removes residual device gaps, including driver scheduling. The scale and dot masks remove only their corresponding device work. The dot includes the reduction and output store. Wait times overlap GPU work. Medians and masks are nonadditive. No full FFN, decoder or throughput inference follows.


## Stage 3 complete and private Q4 operators

Verified source pair engine 224715d and Golden 4d18574, model
00b1f612ea8c24739c2fc38d010d92ce54349e22. This supersedes the acquisition
hold above. Only the dedicated fetcher used
`python scripts/fetch_q4_staged.py --fetch --stage3` after explicit
authorization. It rechecked previous files, pinned new chunk identities and
published each complete shard after SHA-256 verification. All files are now
read-only inputs. No network or downloaded Python is needed for verification.

Use the isolated Release q4-verify build and PowerShell variables above.
Run from Golden. Keep 1536 MiB free, serialize GPU work and keep outputs in
ignored out/. Record both Git HEADs and model revision with each result.
Use NumPy, ml_dtypes and tokenizers with the verified compatibility tokenizer.

```powershell
$env:OPENBLAS_NUM_THREADS = '4'
$env:HF_HUB_OFFLINE = '1'
foreach ($stage in 'Layer0','Ple','Both','CrossShard') {
    python scripts/check_q4_stage.py --stage $stage --exe $exe
    if ($LASTEXITCODE) { throw "Stage $stage failed" }
}
foreach ($mode in 'Activation','Hyper','Ngram','Indexer') {
    python scripts/q4_semantics.py --mode $mode --exe $exe
    if ($LASTEXITCODE) { throw "Operator $mode failed" }
}
$env:BLACKWELL_Q4_CHAIN = '1'
try {
    python scripts/check_q4_stage.py --stage Layer0 --exe $exe
    if ($LASTEXITCODE) { throw 'Expert branch failed' }
    $ns = (Get-Item 'C:/Program Files/NVIDIA Corporation/Nsight Systems*/target*/nsys.exe').FullName
    & $ns profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o out/q4-connected (Get-Command python).Source scripts/check_q4_stage.py --stage Layer0 --exe $exe
    if ($LASTEXITCODE) { throw 'Trace failed' }
    python scripts/q4_cpm.py --chain out/q4-connected.sqlite
    if ($LASTEXITCODE) { throw 'Critical path replay failed' }
} finally {
    Remove-Item Env:BLACKWELL_Q4_CHAIN
}
```

Integrity alone needs no executable. CrossShard includes Integrity and
uses six (layer, expert) pairs, including (33,48). Override with repeated
`--expert L E` up to six, with at least one actual split. Check all down,
gate and up rows as in Layer0. Independent operator checks use seed 417,
BF16 parameters promoted to FP32, exact codes, hash rows, decoded values
and causal sets. For continuous intermediates require relative L2 <1e-5
and max error <2e-5 times reference peak + 1e-6. Bound rank inversions by
overlapping score error intervals. No assertion of upstream tie stability.
Temporary arrays stay under 64 MiB per probe. JSON plans stay below 2 MiB.
Use the [Transformers reference](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
and [ModelOpt quantizer](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/quantization/qtensor/nvfp4_tensor.py).
The script records inspected source hashes. The FP8 embedding convention
follows the [ModelOpt import multiplier](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/export/quant_utils.py).
No original calibration run or native BF16 serving parity is asserted.

- Activation covers actual down, gate and up input scales of layer 0 expert 253.
  Hyper compares both layer-0 HC branches, residual joins and the final mixer.
- Ngram checks 11 real token IDs including EOS, 176 hash addresses, 22,528
  FP8 values, key/value projections, gating, convolution, residual, and split history.
- Indexer compares 12 ragged updates through 2055 tokens to fresh prefixes.
  The CPU supplies real projected QK and prepared attention Q/K/V. The GPU
  updates pooled keys, tail, scores and selected IDs and computes attention
  before the sigmoid output gate. No production KV append or rollback claim.
- Connected Layer0 uses seed 411, M=1 on the first input row and the
  fixed top eight, through input conversion, gate/up, FP32 expert SwiGLU,
  down conversion and down output. FP64 dot references round to FP32 at
  each projection. Keep BLACKWELL_Q4_TRACE unset. Both paths compare all
  projections to Golden and final buffers to each other byte for byte.
  Reuse requires identical gate/up scales and a common input row.
  Status reads fall from 41 to 18, including the final status vector.
  CPM status_wait includes all these joins. no_scale removes all resets
  and weight checks. Use a fresh trace stem. No weighted accumulation,
  shared expert, full layer, graph capture or generation is measured.

## Session Q4 full decoder verification

Private, single text sequence only. Engine b3c2ed8 and Golden 620b63a.
Use separate captures for the two arithmetic policies. The portable check
requires no CUDA arithmetic DLL in the Python process. The tested host
uses NumPy 2.4.4, OpenBLAS 0.3.31.188.0 SkylakeX, four BLAS threads,
Python 3.11.9 on Windows x64. Keep the hardware check separate.
Previous captures used Engine 9d975fa and Golden d3fa076, 9bcbaee and 495890b.
Same model revision 00b1f612ea8c24739c2fc38d010d92ce54349e22.
Build golden_tests in the isolated Release q4-verify tree. Run from
Golden only, with the read-only export in the acquisition manifest.
All paths below are local. Serialize GPU work. Use fresh captures and
record both HEADs with each run. Refuse stale output after a failed test.

~~~powershell
$ErrorActionPreference = 'Stop'
$core = 'D:/Projects/BlackwellLLM-MoE'
$exe = "$core/out/build/q4-verify/tests/Release/golden_tests.exe"
$env:OPENBLAS_NUM_THREADS = '4'
$env:HF_HUB_OFFLINE = '1'
$env:BLACKWELL_Q4_MODEL = 'F:/AI/models/Qwen4-35B-A3B-NVFP4'
python scripts/check_q4_stage.py --stage Integrity
if ($LASTEXITCODE) { throw 'Integrity' }
$env:BLACKWELL_Q4_RESIDENCY = '1'
python scripts/q4_semantics.py --mode Ngram --exe $exe
if ($LASTEXITCODE) { throw 'Residency' }
$env:BLACKWELL_Q4_REPLAY_ONLY = '0'
$env:BLACKWELL_Q4_BASELINE = '0'
$env:BLACKWELL_Q4_NUMPY = '1'
try {
    & $exe '--gtest_filter=Q4Stage.Decoder'
    if ($LASTEXITCODE) { throw 'Portable decoder' }
    python -u scripts/q4_decoder.py --compare out/q4-portable > out/portable.log
    $portable = $LASTEXITCODE
} finally {
    Remove-Item Env:BLACKWELL_Q4_NUMPY
}
& $exe '--gtest_filter=Q4Stage.Decoder'
if ($LASTEXITCODE) { throw 'Hardware-order decoder' }
# Build the independent numeric primitives in out using the nvcc command
# in scripts/q4_rounding.py before running the ordered comparison.
python -u scripts/q4_decoder.py --compare out/q4-decoder --ordered > out/ordered.log
$ordered = $LASTEXITCODE
Write-Output "portable=$portable ordered=$ordered"
if ($portable -or $ordered) { throw 'Report both comparisons separately' }
~~~

The default reference streams four rows [9707,11,1879,0] from scratch,
uses NumPy FP32 and FP64 expert dots rounded to FP32, and compares 1812
captured tensors, all routes, index selections and logits. Localization
restarts failed layers using captured inputs, separately from uninterrupted
results. Add --localize only for diagnosis. The original hardware-order
capture compared directly to NumPy still fails at L7/t1 shared and L12/t0
routed. That cross-policy comparison is reproducible with
python scripts/q4_decoder.py --compare out/q4-decoder --localize.
Its failure is retained. The draft NumPy policy instead changes the engine
arithmetic before quantization, preserving the original CPU reference,
routes, full logits and per-row tolerances. The opt-in mode accepts up to
four positions, matching the verification tile. Revalidate on other BLAS
and SIMD targets. Never use portable captures for the hardware baseline.

Ordered mode keeps the independent checkpoint decoder, ml_dtypes quantizer,
routing, causal history and Python model equations. It supplies FP32
arithmetic via a separate nvcc DLL with no engine links. A serial evaluator
assigns columns to 32 accumulators, paired for FP4, then sums halves.
Match fast exponentials, contraction points, reciprocal and sqrt rounding,
including separate score multiplication and accumulation and the contracted
PLE skip. This isolates hardware arithmetic agreement. It cannot certify
other platforms, portable numerics or upstream serving. On CUDA 13.2.51
SM120, all 1812 rows matched with zero error. DLL SHA-256 on this run
18cad83484a0e9fb669a588dc0a44d3a05085fe8e9f55bd49cba7291169e4b8b.

For the verified hardware path only, repeat Q4Stage.Decoder with
BLACKWELL_Q4_REPLAY_ONLY=1 to compare every capture against existing
files. BLACKWELL_Q4_PLE accepts ssd, hybrid (default) or ram.
BLACKWELL_Q4_ONE_SLOT=1 exercises the shared exclusive cache at one slot.
Unset these overrides before the baseline. Use BLACKWELL_Q4_BASELINE=1
with Q4Stage.Decoder for four repeats, fresh session state each time.
Every timed token checks its logits against the prior capture after timing.
For profiling use the same test under Nsight Systems with
--trace=cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite and a fresh
output stem. Run python scripts/q4_cpm.py --decoder <trace.sqlite>.
Verify four samples per mode. Correlate nested ranges by API submission,
keep overlap separate from the additive observed critical path, and retain
the original unprofiled measurements.

## Session Q4 expert residency replay

Use the existing draft Release Q4Stage.Decoder executable from this
directory. Start with a clean set of BLACKWELL_Q4_* overrides and
the model path and executable from the full decoder instructions above.
Keep NumPy and timing off during routing collection. Run Integrity and
the independent ordered four-row comparison first. The route capture
below replaces local out/q4-routes.csv and out/q4-routes.bin. Retain the
control pair together. The binary contains the three sequences in fixture
order, per layer optional index IDs, ranked IDs, scores, stream output,
then per step hidden and logits. Every comparison uses the full extent.

```powershell
$env:BLACKWELL_Q4_ROUTES = '1'
& $exe '--gtest_filter=Q4Stage.Decoder'
if ($LASTEXITCODE) { throw 'synchronous capture' }
python scripts/q4_routes.py out/q4-routes.csv
if ($LASTEXITCODE) { throw 'trace replay' }
$env:BLACKWELL_Q4_ASYNC = '1'
$env:BLACKWELL_Q4_REPLAY_ONLY = '1'
$env:BLACKWELL_Q4_SLOTS = '1024'
$env:BLACKWELL_Q4_PROTECTION = '1'
& $exe '--gtest_filter=Q4Stage.Decoder'
if ($LASTEXITCODE) { throw 'migrating replay' }
python scripts/q4_routes.py out/q4-routes.csv --verify out/q4-routes-replay.csv --policy g1_frequency --slots 1024
if ($LASTEXITCODE) { throw 'residency mismatch' }
Remove-Item Env:BLACKWELL_Q4_ROUTES
& $exe '--gtest_filter=Q4Stage.Decoder'
if ($LASTEXITCODE) { throw 'four-row split and retry' }
```

A replay CSV adds victim_plus_one, zero for no eviction, otherwise
1 + 256*layer + id of the displaced expert. The simulator checks every
route, score, hit and victim. Keep each replay CSV before the next trial.
Summary and per-access files are written alongside the captures. CSV
generation is the sequence-local zero-based row. The cache's monotonic
generation also spans earlier sequences, cancelled attempts and payload
probes. Traffic deltas exclude probes and drain. Use depth 0 with
persistent, 1 with g1_frequency, 2 with g2_frequency. The two
generation-only LRU controls and future-aware optimum are simulated.
1, 16, 320, 640 and 1024 are supported analysis capacities. Smaller
hardware budgets must select a fitting capacity explicitly.

With ROUTES unset, time the same verified four-row fixture using BASELINE
as above. For the exported trace use
`python scripts/q4_cpm.py --decoder --samples 4 out/q4-gen-profile.sqlite`.
Correlate CUPTI event sync IDs and keep transfer overlap separate from
the additive path. Unset the new env overrides before synchronous,
portable or capture use. All dumps, traces and diagnostics stay in out.

Verified migration implementation 5d51a3a / 544c0b0 on the same pinned
export. Depth-one frequency, depth-two frequency and persistent LRU
at 1024 slots matched all 21440 hit and victim decisions, with 7991,
7927 and 7094 hits respectively. One-slot depth-one stress matched too.
The full 67-step capture compares to synchronous ordered execution.
The independently verified arithmetic gate covers four rows. Compare
only within a policy. Never use future-aware eviction for live inference.

## Session Hybrid-MoE

See [held-out decoder verification and results](HYBRID.md), the
[GPU-only control](HYBRID_BASELINE.md) and [independent component replay](HYBRID_REFERENCE.md).
The hybrid modes exist only in the private draft build. Keep the synchronous
control capture separate from connected trial files.

## Paired development checkpoint

Use [DEVELOP.md](DEVELOP.md) for candidate revisions, source provenance,
explicit CPU ISA selection and independent replay against each source
baseline. Keep private development admission distinct from public release.
