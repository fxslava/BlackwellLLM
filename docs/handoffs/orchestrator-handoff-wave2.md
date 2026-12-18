# Wave 2 handoff | Hybrid MoE and native chat

## Starting point

Use `D:\Projects\BlackwellLLM-MoE` on `codex/qwen-moe`. The last code commit is `93ccb65`. The handoff, ticket and skill update follow in a documentation commit. Wave 1 ended at `1dfbbe4`. The original worktree `D:\Projects\BlackwellLLM` stays on `wip/e8-uncommitted` at `2177daa`. The saved E8 changes target weight quantization. Keep that branch and its files isolated. No Wave 3 reviewers have started.

| Commit | Scope |
| --- | --- |
| `e5c97c6` | Storage, selected tensor validation, memory planning, grouped expert FFN and fixture tests |
| `c79c0d9` | Standalone Qwen template fallback, shared native text handling and existing tokenizer tests |
| `93ccb65` | Prefix prefill and decode, FP32 activation option, reset and cleanup, parameterized parity checks |

**The two acceptance results cover different checkpoints.** The complete GLM-4 model produced the chat answers. Qwen3.6 produced hidden states only. Its local directory `F:\AI\models\Qwen3.6-35B-A3B` has 97 files totaling 23,374,634,204 bytes, including 62 `.part` files totaling 7,983,837,328 bytes. Complete shards 1–5 of 26 cover embeddings and the first eight layers. No downloads, deletions or model writes. Leave all files, including partial shards, intact. No final decoder stack, final norm or LM head is available for this run.

## What passed

### Stage D and Stage E

Both selected GTests ran per depth, `RealGateAndTopK` and `OffloadedDecoder`, in the existing `tests/integration/test_qwen3_5_hybrid_integration.cpp`. Stage D used layers 0–3 and shards 1–3, **2/2 passed in 3,493 ms**. Stage E used layers 0–7 and shards 1–5, **2/2 passed in 4,607 ms**. No integration test files were added.

The local reference uses Transformers 5.8.1 and PyTorch `2.13.0.dev20260516+cu130` on CPU, BF16 checkpoint weights promoted to FP32, revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`. Each cycle has three linear-attention layers then one gated full-attention layer. Tokens were `[9707, 11, 1879, 0]`. The sequential pass used four individual inputs. The second pass reset the engine, prefilling three together and forcing the fourth. Context capacity was 128, single sequence, tile capacity 64. This is a four-token check.

All top-8 IDs out of 256 matched exactly. Isolated router maximum absolute errors for logits and scores were `4.76837e-06` and `4.02331e-07` at D, `5.24521e-06` and `4.02331e-07` at E. The decoder compared scores, routed and sigmoid-gated shared outputs, and each layer's hidden rows. Final state checks included recurrent matrices, convolution history and K/V. Both cache sizes gave the same reported errors.

| Stage and mode | Max relative L2 hidden | Max routed/shared | Max state | Misses | Evictions, 16 / 1 slot |
| --- | ---: | ---: | ---: | ---: | ---: |
| D sequential | 9.87249e-07 | 2.05283e-06 | 6.9321e-07 | 128 | 112 / 127 |
| D chunked | 9.72767e-07 | 1.98073e-06 | 6.65471e-07 | 112 | 96 / 111 |
| E sequential | 1.30751e-06 | 2.70535e-06 | 9.18811e-07 | 256 | 240 / 255 |
| E chunked | 1.33745e-06 | 2.80879e-06 | 9.0354e-07 | 220 | 204 / 219 |

The first D run passed isolated routing but failed inside the decoder. RMSNorm and attention were rounding activations to BF16, changing later top-k choices. The sparse path now keeps those activations in FP32, preserving dense defaults. Acceptance still requires relative L2 below `1e-3` and max absolute error below `2e-3 * reference_peak + 1e-6`. Router-only limits are `2e-5` for logits and `2e-6` for scores.

### Memory and lifecycle

* On the 12,227 MiB RTX 5070, the prefix planner uses the smaller of 9 GiB and free memory minus 1,536 MiB. It shrinks the cache if necessary and refuses a prefix that cannot fit one slot plus fixed allocations. Resident embeddings, attention, routers and shared experts are validated before allocation. Only selected ranges of the fused expert tensors are read on demand.
* Each expert uses 6 MiB. Default staging is two 48 MiB pinned halves plus separate 4 KiB route metadata. The GPU cache uses 16 slots totaling 96 MiB. The forced one-slot run uses 12 MiB host staging and 6 MiB GPU cache. Disk reads and route grouping use the host. CUDA events order DMA and last use before LRU reuse. This design prioritizes correctness over throughput.
* With 16 slots, planned bytes were 1,568,793,216 at D and 1,865,296,640 at E. Observed free-memory deltas for 16 / 1 slots were 1,370 / 1,280 MiB at D and 1,652 / 1,562 MiB at E. These are sample deltas, not allocator high-water marks. Every post-pass check had at least 1,536 MiB free. Bytes read matched misses times expert size.
* The internal prefix rejects logits, invalid tokens and extra sequences. A failed partial advance requires reset. Reset clears the expert cache, recurrent/conv state and dedicated K/V, and rewinds the sequence. Device buffers own both SSM allocations during error unwinding. The normal CLI and COM engine construction path still refuses MoE generation.

### Native four-prompt chat

The existing `Glm4NativeChat.FourPromptGreedyChatWithoutPython` ran **once** on `GLM-4-9B-Chat-1M-hf`. The paired `Glm4ChatRegression.TokenizerFactoryServesGlm4Checkpoint` also passed, **2/2 in 53,555 ms**. Native tokenizer size was 151,343, with stop IDs 151329, 151336 and 151338. Every answer stopped on a stop token and passed text re-encoding. Leading newlines are omitted below.

| Case | Prefill | Generated tokens | Answer |
| --- | ---: | ---: | --- |
| 17 + 25 | 30 | 2 | 42 |
| Capital of France | 17 | 2 | Paris |
| Remember the colour | 25 | 6 | Teal, noted. |
| Recall after KV append at position 31 | 9 | 7 | Your favorite color is teal. |

GLM used its existing 1,024-token continuous KV harness, greedy sampling, 12 of 40 layers resident and 28 offloaded. Its separate dense host pool reserved 10.8562 GiB. Load took 10,383.5 ms. The harness reported 17 generated tokens at 2.30 tokens/s and sampled peak **device-wide** usage of 9,816.56 MiB via `cudaMemGetInfo`. That figure includes other GPU users. The arena logged release of all static device pools. The GLM result covers full text generation with the GLM template. The standalone Qwen template has separate checks below.

### Regression checks and open scope

* Release build passed for `integration_tests`, `validation_tests` and `blackwell_llm`. The full validation executable passed 259/259 across 41 suites in 42,260 ms. The focused CPU fixture tests passed 3/3. GPU storage and FFN tests passed 4/4, also 4/4 under Compute Sanitizer memcheck with zero reported errors. Memcheck covered these four tests only.
* The combined Qwen regression run passed 11/11 in 42,682 ms. All nine Qwen3.5 hybrid tests ran, including logit parity, fork, rewind, reset and batched prefill. Five optional layer-zero diagnostics were absent (`l0_mixer_in`, `l0_qkv_proj`, `l0_beta`, `l0_core`, `l0_gated`). Layer-zero mixer output and recurrent state comparisons ran with cosine 1 and 0.99999.
* [Chat template ticket](../issues/qwen-moe-chat-template.md) is resolved for plain text. The two Qwen template cases exercised Unicode, history and both generation cues on Qwen3.5 and Qwen3.6. The ticket contains the exact COM probe for buffer sizing, UTF-8 round trips, cues and stops, which passed for both. The CLI reported `template=qwen_thinking` and exited 1 with `0x80004005` before `READY`, as expected for unsupported generation.
* No open blocker for the scoped baseline. GUI adapters received a syntax check only. Live playground/overlay, the full downstream low-memory, stub and dry-run matrix, and independent Wave 3 review remain unverified. Only the supported Qwen text template is recognized. Arbitrary Jinja, structured tools, vision and MTP are outside scope. The 1D RoPE warning concerns multimodal positions. Qwen4 compatibility remains a design goal.

## On-demand reproduction

Use PowerShell in this worktree. Run GPU checks serially. The configured Release cache uses CUDA 13.2, SM 120 and local dependency sources. Normal rebuilds need only the following commands.

```powershell
Set-Location 'D:\Projects\BlackwellLLM-MoE'
git status -sb
$env:HF_HUB_OFFLINE = '1'
$env:BLACKWELL_MODELS_DIR = 'F:/AI/models'
$env:VCToolsVersion = '14.43.34808'
cmake --build out/build/x64-Release --config Release --target integration_tests validation_tests blackwell_llm --parallel 6
if ($LASTEXITCODE) { throw 'Release build failed' }
$v = 'out/build/x64-Release/tests/Release/validation_tests.exe'
$test = 'out/build/x64-Release/tests/Release/integration_tests.exe'
```

If the build cache is missing, use the same local-only configuration before the build. The existing source cache under the original worktree is read-only input. Do not fetch missing dependencies or modify that worktree.

```powershell
$sources=@(Get-ChildItem 'D:/Projects/BlackwellLLM/out/build/x64-Release/_deps' -Directory -Filter '*-src' | ForEach-Object {"-DFETCHCONTENT_SOURCE_DIR_$($_.Name.Substring(0,$_.Name.Length-4).ToUpper())=$($_.FullName.Replace('\','/'))"})
cmake --preset x64-release -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_UPDATES_DISCONNECTED=ON -DUSE_SILERO_VAD=OFF -DUSE_WEBRTC_AEC3=OFF -DUSE_WHISPER_CPP=OFF -DBUILD_AUDIO_SANDBOX=OFF -DBUILD_CLOUD_CLIENT=OFF -DBUILD_AGENT_PLAYGROUND=OFF -DBUILD_POC_OVERLAY=OFF -DCMAKE_CUDA_ARCHITECTURES=120-real @sources
```

### Validation and memory checks

```powershell
& $v '--gtest_filter=MoeStorageCpu.*:MoeFfnCpu.*'
& $v '--gtest_filter=MoeStorage.*:MoeFfn.*'
compute-sanitizer --tool memcheck --error-exitcode 50 $v '--gtest_filter=MoeStorage.*:MoeFfn.*'
& $v
```

### Real prefix checks

Existing reference dumps are local and ignored by Git. Only if regenerating, use these commands with the offline environment above. They write to the worktree's `dumps` directory. Each depth is independent.

```powershell
$env:OMP_NUM_THREADS = '4'
python scripts/generate_qwen35_dumps.py --moe-layers 4
python scripts/generate_qwen35_dumps.py --moe-layers 8
```

```powershell
$env:BLACKWELL_MOE_DUMPS_4 = (Resolve-Path 'dumps/qwen36_moe_4' -ErrorAction Stop).Path
& $test '--gtest_filter=*QwenMoePrefix*Layers4'
$env:BLACKWELL_MOE_DUMPS_8 = (Resolve-Path 'dumps/qwen36_moe_8' -ErrorAction Stop).Path
& $test '--gtest_filter=*QwenMoePrefix*Layers8'
```

Require two passes per depth. A missing opt-in variable skips that depth. A skip does not establish parity.

### Hybrid, templates and generation guard

```powershell
$env:BLACKWELL_QWEN35_DUMPS_DIR = (Resolve-Path tests/integration/golden_dumps/qwen3.5_hybrid).Path
& $test '--gtest_filter=Qwen35Hybrid.*:*QwenHybridChat*'
'' | & out/build/x64-Release/src/apps/Release/blackwell_llm.exe --model F:/AI/models/Qwen3.6-35B-A3B --ctx 128 --serve
```

The last command is a negative test. Expect exit 1 and the explicit MoE generation refusal.

### Four-prompt native baseline, on demand only

Run once when a new full-stack baseline is needed. Avoid running it in iteration loops.

```powershell
$env:BLACKWELL_GLM4_GPU_LAYERS = '12'
$env:BLACKWELL_GLM4_INDEX = 'F:/AI/models/GLM-4-9B-Chat-1M-hf/model.safetensors.index.json'
& $test '--gtest_filter=Glm4NativeChat.FourPromptGreedyChatWithoutPython:Glm4ChatRegression.TokenizerFactoryServesGlm4Checkpoint'
```

Local logs in `out/` include `wave2-build.log`, `wave2-memcheck.log`, `wave2-validation.log`, `stage4.log`, `stage8.log`, `wave2-chat.log`, `wave2-hybrid.log` and `wave2-guard.log`.

## Next session

1. Review `1dfbbe4..93ccb65` independently. Check the BF16/FP32 boundary, selected safetensors ranges, worst-case memory accounting, LRU event ordering, cancellation, failed reads, partial state recovery and dense default behavior.
2. Have the contract guardian verify CLI/COM error signaling, low-memory and dry-run adapters and live downstream text clients. File reproducible incompatibilities under `docs/issues/` with owner, caller, expected and actual behavior, root cause, workaround and regression case.
3. Reuse the same depth and token parameters for longer local checks, including a tile boundary and reset after an injected fault. Keep CPU fixtures first. Derive future Qwen4 geometry from verified artifacts before enabling a new family. Full MoE text generation needs separate approval and a complete supported checkpoint.

### Ready-to-paste kickoff

> Work only in D:\Projects\BlackwellLLM-MoE on codex/qwen-moe. Read docs/handoffs/orchestrator-handoff-wave2.md first and verify branch state. Begin Wave 3 with independent numerical, storage/lifecycle and contract review of 1dfbbe4..93ccb65. Report findings with file and line evidence before fixes. Leave D:\Projects\BlackwellLLM on wip/e8-uncommitted and every model file untouched. No downloads. Maintain the 9 GiB engine ceiling and at least 1,536 MiB headroom. Reuse existing integration harnesses and add unit tests only for MoE components. Keep GLM-4 four-prompt generation on demand only. Qwen3.6 stages D/E produce hidden states only. Do not claim Qwen4 support without verified artifacts.
