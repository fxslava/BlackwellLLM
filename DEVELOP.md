# Qwen4 development checkpoint

For the subsequent local chat integration, see [CLI results and replay commands](CLI_RESULTS.md). The decoder fixture now requires the paired Engine text loader.

The measured Engine revision is 9a567a6. Golden 9ce21bb fast-forwards
through 776df6e and adds paired-checkout provenance and the missing
opt-in CPU verification. The final development commits only add records
and maintenance guidance after that pair. The baseline uses archived
outputs from the paired QSA checkouts described in [QSA_RESULTS.md](QSA_RESULTS.md).
Use [QSA_TESTS.md](QSA_TESTS.md) for frozen thresholds and classifications.

## Verification

* The new Q4_ENGINE_ROOT setting is used by q4_semantics.py, q4_decoder.py
  and q4_routes.py when reporting the source revision. Historical defaults
  are unchanged. Keep it aligned with the executable. Indexer logged the
  full candidate pair and model 00b1f612ea8c24739c2fc38d010d92ce54349e22.
* CPU verification is an extension of the existing GPU CrossShard case.
  With BLACKWELL_Q4_CPU=1 the paired harness verifies CPU scalar and supported
  vector paths, exact packed bytes, scales and restored rows, and original
  FP64 error thresholds. The run covered scalar, AVX2 and AVX-512 and
  required the cpu_probe XML property. The old CPU-only Layer0 and micro
  timing modes are outside this checkout. Use CrossShard for CPU verification.
* The trained layer-3 indexer returned exactly 4609/4609 ranks in each
  precision mode. Maximum score differences were 1.90735e-6 and 9.53674e-7.
  Thirteen lengths include 2047–2055. Native fresh and ragged execution,
  original BF16 and mixed sparse attention all passed. This is operator
  verification. The full-model workload stays within 384 positions.
* All 175 arrays of the regenerated native reference and all 173 arrays
  of the regenerated independent NumPy reference matched the archived
  arrays exactly. The prepared manifest SHA256 was
  56f2456c812f89c0e5e8eea64b58619a19a95605eb0c811638bf6bc452da61d9.
  No timestamp was adjusted and no previously produced report was accepted
  in place of a new run.

## Reproduction

The following PowerShell sequence assumes fresh ignored output directories.
Use the paired Release executable from the Engine development verification
report. The isolated dependency directory below was reused read-only. For
a fresh installation follow [GENERATION.md](GENERATION.md). Model files
remain read-only. Run one model at a time.

~~~powershell
Set-Location D:\Projects\BW-Golden-Dev
$env:BLACKWELL_Q4_MODEL='F:/AI/models/Qwen4-35B-A3B-NVFP4'
$env:Q4_ENGINE_ROOT='D:/Projects/BW-Dev'
$env:Q4_EXE="$env:Q4_ENGINE_ROOT/out/draft/tests/Release/golden_tests.exe"
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HOME="$pwd/out/hf-home"
$env:HF_HUB_OFFLINE='1'
$env:USE_TF='0'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONPATH='D:/Projects/BlackwellLLM-Golden-QSA/out/hf527'
$old='D:/Projects/BlackwellLLM-Golden-QSA/out'
New-Item -ItemType Directory -Force out | Out-Null
if (!(Test-Path out/pre-bf16)) { Copy-Item "$old/pre-bf16" out/pre-bf16 -Recurse }
Push-Location out
nvcc -ccbin 'C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.43.34808/bin/Hostx64/x64' -O2 --use_fast_math -arch=sm_120 --shared ../scripts/q4_rounding.cu -o q4_rounding.dll
Pop-Location
if ($LASTEXITCODE) { throw 'Rounding adapter' }
python scripts/q4_semantics.py --mode Indexer --exe $env:Q4_EXE
if ($LASTEXITCODE) { throw 'Indexer verification' }
$env:BLACKWELL_Q4_CPU='1'
try {
    python scripts/check_q4_stage.py --stage CrossShard --exe $env:Q4_EXE
    if ($LASTEXITCODE) { throw 'CPU verification' }
} finally { Remove-Item Env:BLACKWELL_Q4_CPU }
python scripts/q4_generation.py prepare
if ($LASTEXITCODE) { throw 'Preparation' }
python -u scripts/q4_generation.py independent
if ($LASTEXITCODE) { throw 'Independent capture' }
python -u scripts/q4_native.py run
if ($LASTEXITCODE) { throw 'Native capture' }
foreach ($mode in 'gpu','ram_int8','legacy') {
    $env:QSA_KV=$mode
    python -u scripts/q4_generation.py run --bf16
    if ($LASTEXITCODE) { throw 'Capture failed' }
    if ($mode -ne 'legacy') {
        python scripts/q4_qsa.py compare
        if ($LASTEXITCODE) { throw 'Matched comparison failed' }
    }
    python scripts/q4_generation.py evaluate --bf16
    $quality=$LASTEXITCODE
    python scripts/q4_native.py compare --bf16
    "$mode generation $quality native $LASTEXITCODE"
}
Remove-Item Env:QSA_KV
~~~

Compare current out/qsa-gpu and out/qsa-ram_int8 against the same
subdirectories of the source archive, and out/bf16 against its pre-bf16.
For each policy require identical teacher .f32 and trace bytes, exact
name, repeat, prompt, position, visible token IDs, bytes and EOS on all
12 runs, and equality of the parsed native-summary.json. Do not compare
wall times or peak allocations for equality. The INT8-to-original comparison
is diagnostic. The same-mode regression comparison remains exact.

## Purpose boundaries

Do not treat an exit of 1 as an expected result by itself. Verify the
individual reports and exact replay before classifying a known failure.
IndexerPerf, prefill and footprint are performance selectors. No new
optimization or timing experiment was performed for consolidation.
The earlier slow paged path, serialized RAM staging and additive INT8
memory remain open in [QSA_RESULTS.md](QSA_RESULTS.md). The inherited
generation harness reports fixtures, streams, policy equality, NumPy and
quality separately. Retain the independent native evaluator and retrieval
selector. Public rollout remains blocked.


## Development decision

GO for private development. All nine model fixtures passed. All nine teacher
files, nine first-chat traces, 108 free generations including EOS and the
three parsed native reports matched their pre-integration controls.
There were no newly observed generation or numerical failures.

| KV path | Matched free runs | Quality | Teacher NLL | KL from native | Native failed rows |
|---|---:|---:|---:|---:|---:|
| Legacy BF16 | 36/36 | 5/7 | 0.2323695 | 0.0850481 | 21/21 |
| Paged GPU BF16 | 36/36 | 5/7 | 0.2323695 | 0.0850481 | 21/21 |
| RAM originals and INT8 decode | 36/36 | 5/7 | 0.2321444 | 0.0851017 | 21/21 |

Generation evaluation and native comparison each exited 1 in every mode.
Fixtures, streams and policy agreement passed. The NumPy t0/L0 router
difference, native 20/21 top-1, 0/21 ordered top-eight and peak delta
8.34375 persisted. Dialogue capitalization and fenced JSON still fail.
Compared with BF16, INT8 preserved 21/21 teacher top-1, agreed on 7/21
ordered top-eight and differed on p16 in each placement. Peak logit
difference 5.3984375 and KL 0.0001083214 are the existing approximation.

| Representation | GPU teacher SHA256 | GPU trace SHA256 |
|---|---|---|
| BF16 | 77a565183cc41e0a713043b66234c1736c082ea1122a657b2d40183bc8cb36ca | 1466a3f7ae7eb942520d098d049c238ec9cffac42aa792658420a7c7a72ec965 |
| RAM INT8 | 4ea537a3a30188ba9a642a2e6c1160d5b5b7ee3839c92505cd7699f2ca4460fd | dce38d47eef81431b666b45cd1809c134f4850337cc641b01263aa113bbf7046 |

No local develop existed before this integration. The primary Golden tip
fa72da4 is retained at refs/recovery/q4/pre-develop. The source QSA
checkpoint 776df6e and older experiments remain on their original branches.
The Engine handoff records this Golden development commit. The admission
reflog records the final full pair. No remote update was requested.
