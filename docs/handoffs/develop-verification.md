# Development checkpoint verification

Measured code pair on Windows, Engine 9a567a6 and Golden 9ce21bb.
Subsequent documentation records these tests. No release criteria were
relaxed. Engine code and test files are unchanged from 9a567a6.
See the [source review and backlog](develop-audit.md), the paired
Golden DEVELOP.md, QSA_TESTS.md and QSA_RESULTS.md.

## Build and verification matrix

| Check | Result |
|---|---|
| core-release, no draft override and no Golden directory | Default OFF verified in CMake cache. Full Release build exited 0 |
| Default validation and integration | 253/253 and 13/13 |
| Private draft Release, paired Golden | 313/313 validation and 13/13 integration |
| Compute Sanitizer memcheck | 38/38, zero reported errors |
| Compute Sanitizer synccheck | 35/35, zero reported errors |
| Host MSVC AddressSanitizer | 69/69, no reported errors |
| Trained indexer and gated attention | Both modes 4609/4609 ranks, 13 lengths through 2055. Exact fresh/ragged and mixed sparse replay |
| Real cross-shard CPU | Verified scalar, AVX2 and AVX-512, matching XML proof. No microbenchmark substituted for verification |

Default has two Q4-named shared page safety checks without private decoder
admission. Draft has 62 Q4-named cases. The full validation binaries include
MoEConfig public rejection, CPU expert fixtures, Q4CudaMigration leases,
hybrid/dispatch, GQA full-attention chunks, recurrent control, Q4CudaPages
including original-only prefill, codec, mixed reader, FP64 checks, cancellation,
fault injection, retry and continuation. The 13 synthetic integration cases
are shared tracker/audio/encoder controls. They do not prove Q4 model parity.
No private Qwen3.5 weight, DSV2, WIP E8 or predictive prefetch experiment was run.

## Reproduce the build

Use CMake core-release, VS 2022 and MSVC 14.43.34808. CUDA 13.2 and
SM120 were used. This checkout already had local dependency sources. The
read-only cache lookup below passes only dependency source overrides.
Use a fresh binary directory for each configuration. No model is needed
for either Engine executable. Select the Golden path only in the draft build.

~~~powershell
Set-Location D:\Projects\BW-Dev
$env:VCToolsVersion='14.43.34808'
$deps=@(Get-Content 'D:/Projects/BlackwellLLM-QSA/out/qsa/CMakeCache.txt' |
    Where-Object {$_ -match '^FETCHCONTENT_SOURCE_DIR_.*:PATH='} |
    ForEach-Object {"-D$_"})
$opts=@('-DCMAKE_CUDA_ARCHITECTURES=120-real','-DBLACKWELL_DEPLOY_CUDA_DLLS=OFF',
    '-DUSE_DIRECT_STORAGE=ON','-DFETCHCONTENT_FULLY_DISCONNECTED=ON',
    '-DFETCHCONTENT_UPDATES_DISCONNECTED=ON')
cmake --preset core-release -B out/default @opts @deps
if ($LASTEXITCODE) { throw 'Default configuration failed' }
cmake --build out/default --config Release --parallel 4 -- /p:VCToolsVersion=14.43.34808
if ($LASTEXITCODE) { throw 'Default build failed' }
cmake --preset core-release -B out/draft @opts @deps -DBLACKWELL_Q4_DRAFTS=ON -DBLACKWELL_GOLDEN_DIR=D:/Projects/BW-Golden-Dev
if ($LASTEXITCODE) { throw 'Draft configuration failed' }
cmake --build out/draft --config Release --target validation_tests integration_tests golden_tests --parallel 5 -- /p:VCToolsVersion=14.43.34808
if ($LASTEXITCODE) { throw 'Draft build failed' }
foreach ($mode in 'default','draft') {
    foreach ($suite in 'validation_tests','integration_tests') {
        & "out/$mode/tests/Release/$suite.exe"
        if ($LASTEXITCODE) { throw "$mode $suite failed" }
    }
}
$v='out/draft/tests/Release/validation_tests.exe'
compute-sanitizer --tool memcheck --error-exitcode 91 $v '--gtest_filter=Q4Cuda*.*:MoeStorage.*'
if ($LASTEXITCODE) { throw 'memcheck failed' }
compute-sanitizer --tool synccheck --error-exitcode 91 $v '--gtest_filter=Q4Cuda*.*'
if ($LASTEXITCODE) { throw 'synccheck failed' }
~~~

## Host memory check

The first RelWithDebInfo host-only instrumentation attempt encountered
the CUDA CCCL preprocessor requirement and then inconsistent STL annotation
linkage. The following build used the conforming preprocessor and the
same AddressSanitizer instrumentation for both C++ and CUDA host code.
No Release target flags or thresholds changed.

~~~powershell
cmake --preset core-release -B out/host @opts @deps -DBLACKWELL_Q4_DRAFTS=ON `
  '-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=/O1 /Zi /DNDEBUG /Zc:preprocessor /fsanitize=address' `
  '-DCMAKE_CUDA_FLAGS_RELWITHDEBINFO=-O2 -DNDEBUG --use_fast_math -Xcompiler=/Zc:preprocessor,/fsanitize=address -DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING' `
  '-DCMAKE_EXE_LINKER_FLAGS_RELWITHDEBINFO=/debug /INCREMENTAL:NO'
if ($LASTEXITCODE) { throw 'ASan configure failed' }
cmake --build out/host --config RelWithDebInfo --target validation_tests --parallel 4 -- /p:VCToolsVersion=14.43.34808
if ($LASTEXITCODE) { throw 'ASan build failed' }
$env:PATH='C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.43.34808/bin/Hostx64/x64;'+$env:PATH
$env:ASAN_OPTIONS='halt_on_error=1'
& out/host/tests/RelWithDebInfo/validation_tests.exe '--gtest_filter=Q4Cpu*.*:Moe*Cpu.*:MoEConfig.*:Base64Decode.*:TiktokenRankFile.*:TiktokenBpe.*:Q4CudaPages.*:Q4CudaMigration.*:MoeStorage.*'
if ($LASTEXITCODE) { throw 'AddressSanitizer failed' }
~~~


## Generation regression

The candidate reproduced all three archived suites, legacy BF16, paged
GPU BF16 and RAM-backed INT8, under first, gpu and dynamic placement.
Each of the nine fixtures passed. All nine teacher captures and first-chat
traces were byte-exact and all 108 greedy runs matched including EOS.
The three parsed native reports were identical to the respective originals.
The paired Golden DEVELOP.md records the hashes, commands and full results.

NumPy failed at the original t0/L0 router. All 21 native rows still failed
in each mode, with 20 top-1 matches and no ordered top-eight matches.
Generation remained 5/7. Each strict evaluator exited 1 in every mode.
The same INT8 p16 difference relative to BF16 recurred with no change in
its own baseline. This is a private regression pass only.

The verification logs and ignored captures remain in the two candidate
worktrees. Full build and model captures were taken before the final
documentation commits. No new performance or public release claim.
