# Qwen4 private QSA handoff

The isolated branch is codex/q4-qsa-kv in BlackwellLLM-QSA and
BlackwellLLM-Golden-QSA. Start at 7af909c and fa72da4, freeze at 2918e36
and 126fc44. [Contract and decisions](../QSA_CONTRACT.md),
[GQA controls](../testing/qsa-gqa.md), Golden QSA_TESTS.md and QSA_RESULTS.md
cover independent review, execution, thresholds and the gate ledger.
Keep public creation and generation guarded. No context increase. All work
is private to the draft build. The existing model store is read-only.

## Execution

* Unchanged legacy and NumPy paths keep their original cache. Private
  DecoderSession accepts KvMode::gpu, ram, gpu_int8 or ram_int8 with
  Arithmetic::bf16. The normal default remains KvMode::legacy.
* Generation records expert placement and prompt/decode phases separately.
  run_prompt splits requests into at most 64 rows. The model still processes
  causal rows sequentially inside a tile. Chunking amortizes PLE and state
  transaction costs. A failed tile discards pending pages and recurrence.
  Recovery replays committed decode rows with their recorded phase.
* One QsaCache owns a PageStore for the ten full layers. Sealed originals
  stay accessible for resumed prefill. INT8 readers may use a separate
  representation only at explicit decode. Indexer keys, tails and recurrent
  planes stay independent. The RAM variant retains a device tail and stages
  prior original pages on the consumer stream. There is no copy/compute
  overlap on that stream. Full original retention means a smaller encoded
  row alone does not demonstrate lower total memory.
* The existing GQA layouts and callers do not accept these QSA page tables.
  Their existing kernels and native managers remain intact. The shared store
  is used for QSA. There is no general GQA conversion or universal kernel.

## Local Release checks

Use the isolated disconnected build cache with the existing read-only
dependency source overrides. A plain MSBuild invocation picked an older
MSVC library and failed to resolve __std_min_4i. Use the same toolset for
CUDA, the host compiler and linker. Do not mix builds or run a model while
relinking its test executable.

~~~powershell
Set-Location D:\Projects\BlackwellLLM-QSA
cmake --build out/qsa --config Release --target golden_tests validation_tests --parallel 5 -- /p:VCToolsVersion=14.43.34808
if ($LASTEXITCODE) { throw 'Build failed' }
& out/qsa/tests/Release/validation_tests.exe '--gtest_filter=Attention*.*:FullAttentionChunkValidation.*:GatedDeltaChunkValidation.*:KvEvictValidation.*:TurboQuantKv.*:Q4*.*'
if ($LASTEXITCODE) { throw 'Failed private regression checks' }
~~~

The CMake cache uses BLACKWELL_Q4_DRAFTS=ON and BLACKWELL_GOLDEN_DIR set
to the isolated Golden path. The default option remains OFF and no
checkpoint data is included in Engine. Keep the validation executable and
the explicitly selected Golden model suite separate.

## Remaining work

Address the native projection and routing discrepancies before asserting
native parity. Profile page-table loads, RAM restaging and transfer costs.
Keep the original masks, probability rounding and exact replay tests.
Measure achieved occupancy and overlap with a profiler. Integrate exact
aggregate host and device admission for the private session before extending
beyond the guarded experiments. Independently validate longer real-model
retrieval and generation before considering a public context change.

## Wave 3 decision

Implementation b1da99e and Golden 776df6e are the measured checkpoint pair.
The final validation filter passed 109/109. Golden passed both trained
indexer modes at 13 lengths, gated mixed sparse replay, private BF16
regression replay and matched GPU/RAM controls. Independent native and
quality failures persist. The mixed path changed the p16 greedy sequence.
Nsight measured about 16.7% achieved occupancy and no copy/compute overlap
in the rollback fixture. The performance and overall integration gates
remain NO-GO. See Golden QSA_RESULTS.md for all 15 decisions, telemetry,
exact timing scopes and reproduction additions. Stop at Wave 3.
