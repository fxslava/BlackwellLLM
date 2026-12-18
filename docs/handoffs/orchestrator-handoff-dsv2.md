# Session B handoff | DeepSeek V2 Lite FP8 and exclusive experts

Two waves complete in `D:\Projects\BlackwellLLM-DSV2` on `codex/dsv2-exclusive-offload`, based on `88f1291`. See [the original Wave 2 handoff](orchestrator-handoff-wave2.md) for the Qwen reference and offline CMake preset. Use this worktree for commands. Keep Session A, the original E8 and Golden worktrees, migration plan and Wave 3 review isolated. No model writes or downloads.

| Wave | Commit | Result |
| --- | --- | --- |
| B1 | `34f2598` | Exclusive RAM cache, BF16 and split FP8 range validation, prefix opt-in and one-slot stress |
| B2 | `3b71697` | Strict DSV2 adapter, FP32 routed FFNs, native template, two-slot reset and real smoke |

**Scope.** The complete checkpoint fits this machine for short-context decoder development. Every FFN from layer 1 through 26 ran on a fixed probe. The GPU does not yet execute DSV2 MLA, YaRN, dense layer 0, the full residual chain, final logits or generation. CLI and COM generation stay guarded. Qwen3.6 parity covers the available prefixes only. No Qwen4 artifact was verified.

## Local inventory

The selected directory is `F:\AI\models\DeepSeek-V2-Lite-Chat-FP8`. Ignore the separate interrupted and BF16 siblings when constructing the engine. A read-only header walk found all 10,283 unique indexed names in their declared shards. Data ranges were contiguous through EOF. Total tensor bytes matched both index and `runtime_fp8.json`. This was a structural check without cryptographic hashes.

| Shard suffix | File bytes |
| --- | ---: |
| 00001-of-000004 | 5,016,549,276 |
| 00002-of-000004 | 4,514,585,376 |
| 00003-of-000004 | 4,545,264,740 |
| 00004-of-000004 | 2,943,138,088 |

* `DeepseekV2ForCausalLM` has 27 layers, H=2048, vocab 102400, untied embedding and LM head, plain RMSNorm epsilon 1e-6. Layer 0 uses dense SiLU FFN width 10944. The other 26 layers each have 64 routed experts of width 1408 and two shared experts concatenated into width 2816.
* 299 BF16 resident tensors use 2,623,265,792 bytes. The routed pool has 4,992 F8_E4M3 matrices and 4,992 FP32 scalars using 14,394,871,296 bytes. Total payload is 17,018,137,088 bytes. At inventory time the RTX 5070 had 9,895 of 12,227 MiB available and the host had about 44.7 GiB free of 63.6 GiB. Keep the 9 GiB device ceiling and 1,536 MiB minimum headroom. The smoke uses a one-row arena and a 64 MiB allowance above its known weights, slot and FFN scratch. It cannot certify maximum context.
* `ConfigLoader` checks the Lite architecture, schedule, routing and MLA values plus the routed-only sidecar. The BF16 sibling has similar config and is excluded. `Dsv2Checkpoint` selects resident and expert keys separately. Only the resident view enters `VRAMArena`.
* Under `model.layers.L.mlp.`, `gate.weight` is [64,2048]. Use greedy top 6 over the full FP32 softmax, no renormalization, multiplier 1. Add `shared_experts.{gate,up,down}_proj.weight` without sigmoid. Each `experts.E.{gate,up,down}_proj.weight` is row-major [1408,2048] for gate/up or [2048,1408] for down. Multiply decoded E4M3FN by that projection's `.weight_scale_inv` [1,1]. Samples of 4,096 elements each against BF16 layer 1 expert 0 gave 2.59–2.70% relative L2. The CUDA path uses a warp per output, FP32 sums, a tensor multiplier after reduction and FP32 group scatter.
* The native plain-text template uses one BOS 100000, optional system content plus two newlines, `User: ` plus content and two newlines, `Assistant: ` plus content and EOS 100001, then optional `Assistant:` without a trailing space. The smoke compares history and mixed Cyrillic/CJK/digit token IDs with the local tokenizer. Only the exact supported Jinja and Lite split sequence are intended. Arbitrary templates and tools remain outside scope.

## Residency and failure contract

`ExpertCache(cfg, loader, slots, host_budget)` uses zero for legacy disk streaming. A positive byte limit selects exclusive RAM and bounds the initial full pool. Windows also checks physical and commit availability with 2 GiB spare plus staging. Startup validation counts only routed layers. The cache keeps one pageable block per host owner. After promotion into a free slot that block is released. During eviction the incoming block becomes the old slot's backing store. Neither resident tier keeps a mirror. Two pinned scratch ranges carry transient transfers. One DSV2 slot is 8,650,764 bytes, including scales. The slot and pinned pools each have a 96 MiB cap.

Consumers use the default compute stream and release one outstanding view before acquiring again. Last-use events order eviction. Exclusive misses synchronize the transfer stream before publishing ownership. If upload fails after download, clear can recover the victim from staging after draining. A clear cancels outstanding views, returns GPU owners to RAM and keeps lifetime counters. Reconstruct the cache if CUDA cannot drain. Transfers are serialized for correctness. Do not retain pointers after release or reset. Multi-sequence concurrency, injected CUDA failures, throughput optimization and true peak memory remain unverified. OS filesystem caching is outside these pools.

## Next decoder work

1. Validate MLA against a local offline FP32 reference. Map `self_attn.q_proj.weight` [3072,2048] directly to 16 heads of 192. Split off the final 64 rotary channels. `kv_a_proj_with_mqa` [576,2048] emits a 512 latent and 64 shared rotary K channels. Normalize only the latent with `kv_a_layernorm`, then use `kv_b_proj` [4096,512] to emit 16 pairs of 128 non-rotary K and 128 V. Project concatenated values with `o_proj` [2048,2048].
2. Follow local `modeling_deepseek.py` for the even/odd rearrangement before rotate-half on the rotary suffix and YaRN frequencies. Theta 10000, factor 40, original context 4096, beta fast/slow 32/1, mscale and mscale_all_dim both 0.707. The attention multiplier is `(1 + 0.1 * 0.707 * log(40))^2 / sqrt(192)`. Start with explicit FP32 K/V and causal prefill/decode at 128 tokens. Replan memory before increasing context. Config lists 163840 and tokenizer metadata lists 16384.
3. Compare layer 0, a first sparse layer and the full stack against independent references. Exercise replay and reset, then final norm and LM head. Keep generation guarded until separately authorized and validated. Preserve Qwen's normalized top-k, sigmoid shared gate and fused BF16 layout. Add future layouts only from verified metadata.

## Verification

The Release targets built. The focused Compute Sanitizer memcheck passed 7/7 GPU storage and FFN tests with zero reported errors. This includes a 97-acquisition one-slot test that truncates its synthetic checkpoint after preload, cancels and cold-resets midway and checks bytes, a two-slot LRU test, and a scalar reference for E4M3 gate/up/down scales and shared output.

* DeepSeek ran in 10,880 ms in the final smoke. One GPU owner and 1,663 RAM owners remained after 162 misses and 161 writebacks. File I/O counters stayed at the single preload of 14,394,871,296 bytes. Free VRAM sampled after execution was 8,520 MiB device-wide.
* Every sparse FFN saw `x[j] = ((j % 17) - 8) / 8` with zero residual. A separate local NumPy FP64 calculation read BF16 by shifting its bits, decoded the three E4M3 matrices independently and computed the weighted sum plus shared output. Layer 1 selected IDs [5,46,27,55,43,4], selected mass 0.40285382, combined L2 norm 3.76038649 and first output 0.07652169. The harness checks all six probabilities, norm and first element. Other layers check finite, nonzero output. Replaying layer 1 after the other 25 layers gave identical output.
* The combined Qwen regression passed 15/15 including nine hybrid tests, two chat tests and four real prefix tests. Legacy disk mode passed 4/4 prefix tests. At 4 and 8 layers with 16 and 1 exclusive slots, both sequential and chunked hidden relative L2 stayed below 1.34e-6. The first exclusive test used the full 40-layer config for its expected preload size. The assertion was corrected to count only the selected depth.
* Final validation passed 264/264 in 42,880 ms. The final rerun of DeepSeek, Qwen prefixes and Qwen chat passed 7/7. CLI detected `deepseek_v2` and exited 1 with `0x80004005` before READY as expected. Logs under `out/` include `last-build.log`, `last-vbuild.log`, `last-validation.log`, `last-smoke.log`, `last-memcheck.log`, `last-guard.log`, `regress.log` and `disk.log`.

## Reproduce locally

The Release cache uses the handoff's disconnected preset, local dependency sources as read-only inputs, CUDA 13.2 and SM 120. Run GPU checks serially. The two optional Qwen dump directories are existing ignored reference data read from the MoE tree. No reference regeneration is needed.

```powershell
Set-Location 'D:\Projects\BlackwellLLM-DSV2'
$env:HF_HUB_OFFLINE = '1'
$env:VCToolsVersion = '14.43.34808'
$env:BLACKWELL_MODELS_DIR = 'F:/AI/models'
cmake --build out/build/x64-Release --config Release --target validation_tests integration_tests blackwell_llm --parallel 6
if ($LASTEXITCODE) { throw 'Release build failed' }
$v = 'out/build/x64-Release/tests/Release/validation_tests.exe'
$t = 'out/build/x64-Release/tests/Release/integration_tests.exe'
& $v '--gtest_filter=MoEConfig.*:MoeStorageCpu.*:MoeFfnCpu.*'
compute-sanitizer --tool memcheck --error-exitcode 50 $v '--gtest_filter=MoeStorage.*:MoeFfn.*'
& $v
$env:BLACKWELL_DSV2_INDEX = 'F:/AI/models/DeepSeek-V2-Lite-Chat-FP8/model.safetensors.index.json'
& $t '--gtest_filter=MoeCheckpointSmoke.Dsv2Exclusive'
$env:BLACKWELL_MOE_DUMPS_4 = 'D:/Projects/BlackwellLLM-MoE/dumps/qwen36_moe_4'
$env:BLACKWELL_MOE_DUMPS_8 = 'D:/Projects/BlackwellLLM-MoE/dumps/qwen36_moe_8'
$env:BLACKWELL_QWEN35_DUMPS_DIR = (Resolve-Path tests/integration/golden_dumps/qwen3.5_hybrid).Path
$env:BLACKWELL_MOE_EXCLUSIVE = '1'
& $t '--gtest_filter=*QwenMoePrefix*:Qwen35Hybrid.*:*QwenHybridChat*'
$env:BLACKWELL_MOE_EXCLUSIVE = '0'
& $t '--gtest_filter=*QwenMoePrefix*'
'' | & out/build/x64-Release/src/apps/Release/blackwell_llm.exe --model F:/AI/models/DeepSeek-V2-Lite-Chat-FP8 --ctx 128 --serve
```

The last command expects exit 1 with the explicit MoE generation refusal before READY. The DeepSeek case skips without its opt-in variable. The two Qwen depths skip independently without dumps. All new fixture tests are MoE-specific. The real smoke is inside the existing hybrid integration harness.
