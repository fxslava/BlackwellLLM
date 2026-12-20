# Build, reproduce and verify Qwen4

[Execution](README.md) · [Scaling](scaling.md) · [Critical path](critical-path.md)

The Wave 6.1 runtime build used Engine `f082cd0ce7d651dbefb2c3d01b57c958d1581f53` with Golden `d54dbaa5d98c30cc6c30a22f9e3eb07592e06566`. Through bffeff7 the remaining changes cover offline tools, evidence and documentation. [Wave 7 verification](wave7.md) covers the first local draft. [Wave 8](wave8.md) adds router submission, PLE and allocation checks. The accepted implementation includes exact selection, slab-coalesced transfers, event waits, shared ordered overflow and lazy backing. NVTX additions compile out of ordinary builds. The experimental score and refinement headers and private activation hooks are available separately at Engine `1af25fa4fbbb548a9f9374230c27bd5a4a608110` on `experiment/wave6-operators`. Use that checkout to build the archived operator fixtures. They are outside develop dispatch.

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

## Verification scope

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
