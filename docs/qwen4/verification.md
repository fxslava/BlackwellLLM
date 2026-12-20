# Build, reproduce and verify Qwen4

[Execution](README.md) · [Scaling](scaling.md) · [Critical path](wave8.md#primary-nsight-profile-and-max-plus-reconstruction)

The current develop runtime and paired fixtures were built at Engine b76183c821f3ee8ee25a3398b3fb70a0832ba003 and Golden c847678e7e1b765025e29a0448d2ccc0af91a022. The integration record adds documentation and evidence only. See [ordered kernel changes](wave7.md), [streaming and workspace changes](wave8.md) and the [benchmark history](scaling.md#optimization-history-at-12288-positions).

The Wave 6.1 runtime build used Engine `f082cd0ce7d651dbefb2c3d01b57c958d1581f53` with Golden `d54dbaa5d98c30cc6c30a22f9e3eb07592e06566`. Through bffeff7 the remaining changes cover offline tools, evidence and documentation. The accepted implementation includes exact selection, slab-coalesced transfers, event waits, shared ordered overflow and lazy backing. NVTX additions compile out of ordinary builds. The experimental score and refinement headers and private activation hooks are available separately at Engine `1af25fa4fbbb548a9f9374230c27bd5a4a608110` on `experiment/wave6-operators`. Use that checkout to build the archived operator fixtures. They are outside develop dispatch.

## Reproduction

Use PowerShell 7, VS 14.43, CUDA 13.2, SM120, Release, an idle board and a read-only Qwen4-35B-A3B-NVFP4 checkpoint. Follow the [workspace workflow](../workspace/DEVELOPMENT_WORKFLOW.md) to reserve a fresh pair. Set `$src`, `$out`, `$model` and `$logs` to absolute source, fresh build root, checkpoint and private evidence paths. The CLI and replay work without Golden. For checkpoint validation add the paired source path via `-DBLACKWELL_GOLDEN_DIR=...`. For disconnected builds supply the [offline cache](../workspace/WORKSPACE_LAYOUT.md).

~~~powershell
$env:VCToolsVersion='14.43.34808'
Push-Location $src
try {
    foreach ($mode in 'Default','Draft','Research') {
        $draft = if ($mode -eq 'Default') {'OFF'} else {'ON'}
        $trace = if ($mode -eq 'Research') {'ON'} else {'OFF'}
        cmake --preset core-release -B "$out/$mode" -DCMAKE_CUDA_ARCHITECTURES=120-real `
          "-DBLACKWELL_Q4_DRAFTS=$draft" "-DBLACKWELL_QSA_RESEARCH=$trace" -DUSE_SILERO_VAD=OFF
        if ($LASTEXITCODE) {throw 'configure'}
        cmake --build "$out/$mode" --config Release --target blackwell_llm --parallel 5
        if ($LASTEXITCODE) {throw 'CLI build'}
        if ($mode -ne 'Research') {
            cmake --build "$out/$mode" --config Release --target validation_tests integration_tests --parallel 5
            if ($LASTEXITCODE) {throw 'test build'}
        }
    }
} finally {Pop-Location}
~~~

For direct GPU commands use the [GPU lease](../workspace/GPU_LEASE_PROTOCOL.md) through process exit. Supply a single-line code prompt in a private UTF-8 input followed by a line containing `exit`. These are CLI arguments for the 16K pressure control. For the primary 12,288-token trace set context to 12,320. Check the actual formatted token count. Omit the three RAM flags for resident KV, keeping late expert streaming. Use context 4,128 for the 4,096 control and 16,416 for the 16,384 trial.

~~~text
--model MODEL --execution gpu --ctx 16416 --max-new-tokens 8
--prefill-width 1024 --prefill-mode wide --slots 768 --trace-tokens --prefill-stats
--attention-backend reference --expert-transfer late --residency fixed
--kv ram --kv-slots 2048 --kv-transfer async
~~~

For exact input reproduction use Python 3.11, psutil, tiktoken 0.14 and the paired Golden scripts. The driver serializes GPU use itself. It reads sorted .cpp, .h, .cu and .cuh files from the Git archive of Engine `592c80b20ae31ea5a17fcc52e164ef78511851de`, normalizes whitespace, aligns a decimal suffix and an OK request to the checkpoint tokenizer, and reserves 23 template tokens. Use fresh output directories. Clear optional tracing environment variables. Set `$golden` and `$nsys` to the paired checkout and Nsight Systems executable.

~~~powershell
$driver="$golden/scripts/q4_wave61.py"
$cli="$out/Draft/src/apps/Release/blackwell_llm.exe"
$research="$out/Research/src/apps/Release/blackwell_llm.exe"
python -B $driver $src $cli $model "$logs/pressure"
python -B $driver $src $cli $model "$logs/resident" --resident
python -B $driver $src $cli $model "$logs/code16" --length 16384
python -B $driver $src $cli $model "$logs/code16-gpu" --length 16384 --resident
python -B $driver $src $cli $model "$logs/small" --length 4096
python -B $driver $src $cli $model "$logs/small-gpu" --length 4096 --resident
python -B $driver $src $research $model "$logs/profile" --length 12288 --nsys $nsys
python -B "$src/scripts/q4_replay.py" "$logs/profile/turn.sqlite" --trial "$logs/profile/turn.json"
python -B "$src/scripts/test_q4_replay.py"
python -B "$golden/scripts/q4_wave55_connected.py" $cli $model "$logs/fast" --fast-only
~~~

## Integrated develop verification

Use fresh output directories for each configuration. The ordinary CLI and validation targets build with an empty BLACKWELL_GOLDEN_DIR. To add the optional Golden tests, keep the same MSVC toolset in the shell that configures and builds. Set $golden to an absolute path. From the Engine checkout run the following for each configured tree.

~~~powershell
foreach ($mode in 'Default','Draft','Research') {
    cmake -S . -B "$out/$mode" "-DBLACKWELL_GOLDEN_DIR=$golden"
    if ($LASTEXITCODE) {throw 'Golden configuration'}
    cmake --build "$out/$mode" --config Release --target golden_tests --parallel 4
    if ($LASTEXITCODE) {throw 'Golden build'}
}
~~~

Use the filters in Golden evidence/wave8/develop.json. The two research plans are described in the [Wave 8 recipe](wave8.md#verification-and-reproduction). The standalone check runs a copy of the draft executable and its two DirectStorage DLLs from an isolated directory with a Windows-only PATH, a read-only model and a fixed 4K stdin transcript. No Golden code runs in that process. The 12K benchmark driver formats input, takes the GPU lease, launches the same CLI and validates output after exit.

### Integrated Release results

Three unprofiled runs at the [Wave 8 settings](wave8.md#connected-benchmark) measured **541.56 tokens/s** at the median prefill time of 22.690 s. The individual rates were 541.56, 542.06, 539.88 tokens/s. The original Wave 8 median was 542.25. Each fresh run matched the archived input SHA-256, token sequence, EOS, position, expert bytes and KV counters. The standalone 4K run emitted ID 3793 and EOS at position 4,098. The offline replay reproduced the archived 12K profile JSON exactly.

| Release configuration | Validation | Integration | Golden |
|---|---:|---:|---|
| Drafts off | 258 | 13 | 4 Qwen3.6 prefix cases |
| Drafts on | 352 | 13 | 8 connected and 3 synthetic cases |
| Research | — | — | Two 82-row bytewise lifecycle plans |

The four prefix cases require explicit BLACKWELL_MOE_DUMPS_4 and BLACKWELL_MOE_DUMPS_8 paths plus the matching BLACKWELL_MOE_MODEL. Inspect each fixture with Golden scripts/check_prefix.py --layers N --dumps DIR --model-dir MODEL. An initial run skipped those cases before the paths were set. The table counts only completed reruns. Five replay tests and fourteen Golden offline tests passed.

The frozen fast-decode screen ran three transcripts per process. Median rates in order were 16.12 tokens/s on develop, 16.20 on the saved Wave 8 executable and 16.45 on develop again. All transcripts matched. The contemporaneous Wave 8 control fell between the two develop measurements. Its historical median was 16.65. This is a short regression check. It cannot establish sustained decode performance.

### Frozen prefill regression

Use the [versioned manifest](../../benchmarks/prefill-wave8.json) for **baseline/prefill-wave8**. Both annotated tags point at the integrated revisions in the manifest. The Engine documentation commit following the tag adds this record. The original Wave 8 result of 542.25 tokens/s remains a historical measurement. The reference for future regressions is **541.56 tokens/s**, measured on the clean develop build.

| Trial | Prefill ms | Tokens/s |
|---|---:|---:|
| p1 | 22,690.032 | 541.56 |
| p2 | 22,668.959 | 542.06 |
| p3 | 22,760.519 | 539.88 |

**Measurement.** Run each trial in a new single-session CLI process on an otherwise idle RTX 5070. Use the first turn, no profiler and no discarded trials. The separate fast-decode check between p1 and p2 contributes no samples. [InferenceSession timing](../../src/core/q4_inference.cpp) starts after formatting and admission checks. It ends when [generation](../../src/core/q4_generation.h) records readiness immediately after prompt execution, before greedy selection. Model loading, first-token selection, decode and teardown are excluded. Divide 12,288 by the median of the three unrounded durations in seconds. Use 22,690.032 ms for calculations and 22.690 s for display. A positive time delta means slower prefill. The observed spread is descriptive. No timing tolerance has been adopted.

**Input and execution.** The pinned Golden driver reads the sorted source archive at the corpus revision in the manifest, normalizes whitespace and fits a natural code prefix, decimal discriminator and fixed request to 12,265 tokens. The template adds 23. The input hash covers the UTF-8 CLI transcript, including LF, exit and the final LF. Use the specified NVFP4 checkpoint and 12,320 context positions, eight reply tokens maximum and greedy selection. Twelve 1,024-row tiles run strict BF16 model arithmetic, exact index selection and reference attention including overflow. The fixed pool holds 2,048 × 32 KiB of original BF16 KV payload with asynchronous RAM restoration. Its 64 MiB excludes descriptors and staging. The hybrid PLE cache has its own 64 MiB allowance.

**Accepted dispatch.** Keep 768 replicated expert slots with late streaming, two alternating 256-record device banks and two pinned halves of eight records. The [router wait](dma-submission.md) precedes blocking readback. [Grouped MoE](moe-tiles.md) uses ordered 8 × 2 dots, stable scatter and a sticky layer status. [GDN](gdn.md) carries FP32 state columns across ordered rows. Aligned BF16 projections use 8 × 8 panels with the original reduction order. [Causal PLE](../wave4/execution.md) advances history once per slice of up to 64 rows. [Owner workspaces](allocations.md) reuse routing, hash and lookup storage. Graph capture, extra buffering, query hints, Tensor Core MoE and reordered recurrence remain experimental.

**Reproduction.** Keep this manifest in a separate checkout if building the exact tag. Use the Release draft build above with research disabled and the model, toolchain and flags in the manifest. Resolve $manifest to the JSON file, $golden to the paired Golden checkout and $src to an Engine checkout with the corpus revision available. Use a fresh private $logs directory. Run only on a reserved, idle board. The driver takes the GPU lease. To check completed runs offline, load $baseline and skip the launch loop.

~~~powershell
$baseline = Get-Content $manifest -Raw | ConvertFrom-Json -AsHashtable
foreach ($id in 'p1','p2','p3') {
    python -B "$golden/$($baseline.driver)" $src $cli $model "$logs/$id" --length 12288
    if ($LASTEXITCODE) { throw "Trial failed at $id" }
}
~~~

The offline comparison below checks the resolved plan, exact input, output, expert and KV counters and single-binary requirement before reporting a timing delta. The archived binary hash identifies the measured build. A fresh build may have a different hash. Investigate signature differences before comparing timings. The 12K screen complements the separate bytewise lifecycle tests.

~~~powershell
$runs = @("$logs/p1","$logs/p2","$logs/p3")
$audit = python -B "$golden/$($baseline.golden_auditor)" 12288 @runs
if ($LASTEXITCODE) { throw 'Inconsistent or incomplete trials' }
$report = $audit | ConvertFrom-Json -AsHashtable
if (($report.runs.binary | Sort-Object -Unique).Count -ne 1) { throw 'Mixed executables' }
$times = foreach ($dir in $runs) {
    $run = Get-Content "$dir/turn.json" -Raw | ConvertFrom-Json -AsHashtable
    $row = $run.rows[0]
    foreach ($key in $baseline.resolved_plan.Keys) {
        if ($run.plan[$key] -cne $baseline.resolved_plan[$key]) { throw "Plan changed at $key" }
    }
    foreach ($key in $baseline.expected.Keys) {
        $actual = if ($key -eq 'input_sha256') { $report.common[$key] } else { $row[$key] }
        if (($actual -join ',') -cne ($baseline.expected[$key] -join ',')) { throw "Mismatch at $key" }
    }
    [double]$row.prefill_ms
}
$ms = ($times | Sort-Object)[1]
$rate = 1000 * $baseline.workload.prompt_tokens / $ms
[pscustomobject]@{
    MedianMs = $ms
    TokensPerSecond = [math]::Round($rate, 2)
    TimeDeltaPct = [math]::Round(100 * ($ms / $baseline.measurement.median_prefill_ms - 1), 3)
}
~~~

## Historical Wave 6.1 verification

| Build | Selected validation | Integration | Golden |
|---|---:|---:|---|
| Draft OFF | 258 passed | 13 passed | 4 hybrid Qwen3.6 prefix cases passed |
| Draft ON | 350 passed | 13 passed | 8 Q4Integrated and 3 synthetic projection cases passed across two invocations |

The selection uses the suite lists under Golden evidence/wave55/verify plus all Q4 validation suites for drafts. Integration covers LiveTrackerTruncation, AudioPingPong, WhisperEncoderBuckets and SlidingAudioWindow. Golden needs the model environment and fixtures. The initial AutomaticFrozen test failed to parse a missing relative file from the workspace root. Its isolated rerun passed unchanged in a private working directory containing copies of Golden evidence/wave4/session_checks/generation.json at out/generation.json and evidence/wave4/checks/quality.json at the same relative path. The frozen plan hash matched the archived input. The sparse cancellation test matched resident output bytes, IDs, EOS and positions through 2,775 with actual faults and uploads.

Three targeted Memcheck cases passed with zero reported errors. Use the draft validation executable with the following filter under Compute Sanitizer. This is limited coverage. Driver failure injection, full Racecheck and Synccheck and long-context quality remain open.

~~~text
--tool memcheck --error-exitcode 91 validation_tests.exe
--gtest_filter=Q4Spill.LazyBackingCrossBlockCancelAndRetry:Q4Spill.FailedSealRetryPredictionAndDestruction:Q4CudaElastic.StablePositiveCutoffAndGrowingCausalTail
~~~

Fast decode matched all three frozen Wave 5 runs on prompt length, IDs, EOS and position. Rates were 16.42, 16.54 and 15.92 visible tok/s versus 16.22, 16.25 and 15.89 historically. Median 16.42 versus 16.22 provides a regression screen only. The draft CLI SHA-256 was `244ddb589e7fda100f2d8409a1a10b44e7032b1643a30be5c488f9e6168b6309`.

## Preservation

Local paired evidence lives under Golden evidence/wave6 and evidence/wave61. The private archive key is `Wave6-bc2c4938`. It includes input hashes, command records, raw SQLite, profiler logs, test outputs and the closed history. Keep model-derived activations and prompts private. To recheck the long study offline, run Golden scripts/q4_wave6_growth_audit.py on the preserved growth directory and a fresh CSV, or scripts/q4_wave6_model.py on a fresh output directory for projections. Neither command starts the decoder.
