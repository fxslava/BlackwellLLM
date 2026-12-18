# Session B handoff | DeepSeek V2 Lite FP8, exclusive experts and MLA

Worktree `D:\Projects\BlackwellLLM-DSV2` on `codex/dsv2-exclusive-offload`. B1–B2 branched from `88f1291`. The MLA bring-up started at `9ed19dc` and the implementation is `c26da80`. Keep Session A, the original E8 and Golden migration work isolated. Use the existing offline Release cache in this worktree. Model files are read-only.

**Current scope.** An internal single-sequence decoder now computes logits through all 27 layers with a compressed 128-position cache. The existing smoke verifies four forced inputs. CLI and COM MoE generation remain guarded. No sampled or greedy answers were generated. No long-context, throughput or multi-sequence claim follows from this result.

## Telemetry addendum | RTX 5070, one slot

**Swap-bound.** With the four acceptance inputs, every acquire missed and none reread weights. The unprofiled run times forward calls only, except the forced FFN loop includes its checks. Wait counts and durations come from a separate Nsight Systems capture with matching copy counts. Each wait is a blocking staging stream sync. Its duration includes DMA.

| Phase | Wall / CUDA event ms | Misses / evictions | Waits / blocked ms |
| --- | ---: | ---: | ---: |
| Forced eviction | 255.458 / 255.430 | 162 / 161 | 323 / 117.147 |
| Prefill 4 | 688.759 / 688.768 | 446 / 445 | 891 / 316.201 |
| Prefill 3 | 588.660 / 588.659 | 382 / 381 | 763 / 268.841 |
| Forced fourth token | 243.880 / 243.883 | 156 / 156 | 312 / 109.162 |
| Sequential replay, sum | 985.955 / 985.991 | 624 / 623 | 1247 / 437.242 |

For prefill 4 / forced decode, Max-Plus service paths were 643.385 / 228.169 ms. Staging copies took 350.586 / 123.709 ms and DMA 269.044 / 94.164 ms. Together they consumed 89.0% / 87.8% of profiled wall (696.548 / 248.072 ms). Dispatch and other unassigned gaps were 53.162 / 19.903 ms. GPU kernels totaled 17.519 / 7.161 ms, including YaRN 0.041 / 0.040, MLA with norms and residual 2.786 / 1.991, MoE FFN 11.621 / 4.234 and final norm with logits 2.663 / 0.670. The model joins last use, host issue and stream order without adding the full wait to DMA. No tuning.

Peak live CUDA device allocations were 2,581.69 MiB. Minimum phase-end free VRAM was 8,444 MiB, unchanged from baseline. Timed smoke and Golden each passed 1/1, validation 272/272, Qwen 15/15 and disk prefixes 4/4. The CLI guard returned 0x80004005 and exited 1 before READY.

After the setup below, use `BLACKWELL_DSV2_TIMING=1` with the decoder smoke. The [analyzer](../../scripts/analyze_dsv2_cpm.py) includes capture commands and writes phase, layer and DAG CSVs beside the trace.

## MLA and YaRN acceptance

The test guardian specified the contract before the three prototypes. Each received a short review before CMake registration. No autotuning, benchmark variants or hand-written PTX were used.

* **MLA.** `src/core/dsv2_mla.cpp` stores only the normalized 512-wide latent and shared rotated 64-wide K per layer and token. At capacity 128 the persistent cache is 7,962,624 bytes. A transient 4096-wide KV-B workspace expands the valid prefix for one layer on each call. There is no persistent expanded K/V. The test arena allocates zero generic KV positions. This simple approach repeats KV-B work on decode.
* **Warp review.** Eight warps partition causal keys per query/head. A lane handles four plain and two rotary channels. Shuffle reductions, max-subtracted softmax and shared planar partial sums keep FP32 through attention. Review replaced stride-four output stores with a contiguous float4 per lane. YaRN uses 17 warps per token, paired reads and a uniform barrier before in-place split stores. Two 256-thread blocks perform contiguous float4 residual adds per hidden row. The dense layer uses FP32 SwiGLU, warp GEMV and FP32 RMSNorm output with the existing double sum of squares. No BF16 activation latch or TF32 path. Release ptxas reported 39/32/14 registers for attention/rotation/residual, 4608/256/0 shared bytes, zero spills and a 40-byte stack frame for rotation.
* **YaRN.** The 32 pair frequencies use correction endpoints 10 and 23. The Lite amplitude ratio is 1. Multiply the combined 192-channel score by 0.11472138679 once. A first run missed the 2e-6 rotation tolerance by reaching 1.65e-5 error at position 125 under fast math. The final kernel keeps the FP32 phase and uses double sincos for range reduction and evaluation once per shared pair, then returns to FP32. The original tolerance passed.
* **Lifecycle.** `src/core/dsv2_decoder.cpp` validates the Lite layout, exclusive owners, resident arena, contiguous cursors, IDs and bounds. An exception after a partial advance requires reset. Reset drains the cache, returns GPU owners to RAM and invalidates per-layer KV cursors. The accepted prefix is overwritten before reads. The logits buffer doubles as dense and projection scratch. Planning includes 75,016,192 decoder bytes, 2,774,100,312 bytes overall with the smoke's 64 MiB allowance, below 9 GiB with at least 1,536 MiB free required.
* **Unit gate.** Eight synthetic tests cover latent-only normalization with BF16 coefficients, per-head K/V unpacking, causal attention vs independent FP64 including 33 rows starting at 95, future NaNs, equal and ±1000 logits, reset and single/chunk replay. YaRN checks all frequencies, unequal mscales, identity, preserved Q prefixes, split Q/K rotation at positions including 0, 1, 127 and 4095–4097, overflow and rejection before mutation. The larger positions test rotation in isolation. All five GPU tests passed memcheck, synccheck and racecheck with zero reported errors or hazards.
* **Real smoke.** `MoeCheckpointSmoke.Dsv2Exclusive` retains its FFN-only default when an index is supplied. Add `BLACKWELL_DSV2_DECODER=1` for the decoder. A layer-1 exception tests the reset gate. Inputs [100000, 5726, 25, 37727] then run as 4, 3+1 and 1+1+1+1. All 409,600 logits matched exactly across schedules. Argmax IDs were [100000, 1193, 304, 11]. The run took 13,291 ms with 8,444 MiB sampled free, 1,775 cumulative writebacks, 1,663 host owners, one GPU owner and no additional expert reads after preload.
* **External Golden parity.** The standalone local `D:\Projects\BlackwellLLM-Golden\scripts\check_dsv2_mla.py` runs the smoke and checks every hidden row and final logit row with independent offline CPU PyTorch FP32 using expanded causal K/V and dequantized E4M3 weights. It creates a fresh temporary directory under Golden's `dumps` for device traces and removes it on exit. Keep generated references, PyTorch code, full-layer dumps, long sweeps and golden answers outside this repository. Require exact ranked expert IDs and argmax, relative L2 below 1e-3 and max absolute error below 2e-3 times reference peak plus 1e-6 per row. All 624 ranked IDs and all four argmaxes matched.

| Stage | Maximum row relative L2 | Maximum absolute error |
| --- | ---: | ---: |
| Layer 0 | 5.46e-7 | 3.58e-7 |
| Layer 1 | 6.22e-7 | 5.96e-7 |
| Layer 26 | 1.48e-6 | 1.04e-3 |
| Logits | 1.28e-6 | 4.77e-5 |

**Regression gate.** Release built for validation, integration and CLI. Validation passed 272/272 in 42,611 ms. Qwen3.5 hybrid, Qwen3.6 exclusive prefixes and chat templates passed 15/15 in 72,231 ms. Legacy disk prefixes separately passed 4/4. The default DeepSeek case skipped without the index. Explicit decoder selection without the index failed as required. CLI detected the template and its COM engine creation returned 0x80004005 before READY with exit 1. Logs are in `out/mla-*.log` and `D:/Projects/BlackwellLLM-Golden/out/dsv2-mla.log`. The external checker is a local file in the separate Golden workspace, outside the engine commit.

## Follow-up boundaries

**Chat.** After explicit authorization and validation of a public generation path, extend the same smoke with a second explicit chat opt-in. Use the native tokenizer to render history and the generation cue, greedy selection with a short fixed cap and EOS 100001, UTF-8 decode and re-encode, reset replay and a KV append. Fail a requested run if the guard or required checkpoint prevents execution. Do not silently skip. No active chat flag or generation bypass is implemented.

**DSV4.** Use a separate future adapter and follow-up branch on the validated lifecycle and test contract. No branch or snapshot was created. Local `DeepSeek-V4-Flash/config.json` declares 43 layers, 64 heads of width 512, one KV head, query and output low-rank projections, sliding window 128, per-layer compression ratios, index selection, FP4 experts and sqrtsoftplus routing. These differ from Lite's 576-float cache, attention, tensorwise E4M3 and softmax. Reuse ownership, append/reset, budget and test principles. Verify V4 tensors and numerical semantics separately before enabling it. Only the V4 config was inspected.

## Earlier Session B baseline

| Wave | Commit | Result |
| --- | --- | --- |
| B1 | `34f2598` | Exclusive RAM cache, BF16 and split FP8 range validation, prefix opt-in and one-slot stress |
| B2 | `3b71697` | Strict DSV2 adapter, FP32 routed FFNs, native template, two-slot reset and real smoke |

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

## Decoder mapping used in this implementation

1. Map `self_attn.q_proj.weight` [3072,2048] directly to 16 heads of 192. Split off the final 64 rotary channels. `kv_a_proj_with_mqa` [576,2048] emits a 512 latent and 64 shared rotary K channels. Normalize only the latent with `kv_a_layernorm`, then use `kv_b_proj` [4096,512] to emit 16 pairs of 128 non-rotary K and 128 V. Project concatenated values with `o_proj` [2048,2048].
2. Follow local `modeling_deepseek.py` for the even/odd rearrangement before rotate-half on the rotary suffix and YaRN frequencies. Theta 10000, factor 40, original context 4096, beta fast/slow 32/1, mscale and mscale_all_dim both 0.707. The attention multiplier is `(1 + 0.1 * 0.707 * log(40))^2 / sqrt(192)`. Use expanded FP32 K/V in scratch for causal prefill/decode at up to 128 tokens. Replan memory before increasing context. Config lists 163840 and tokenizer metadata lists 16384.
## B1–B2 verification

The Release targets built. The focused Compute Sanitizer memcheck passed 7/7 GPU storage and FFN tests with zero reported errors. This includes a 97-acquisition one-slot test that truncates its synthetic checkpoint after preload, cancels and cold-resets midway and checks bytes, a two-slot LRU test, and a scalar reference for E4M3 gate/up/down scales and shared output.

* DeepSeek ran in 10,880 ms in the final smoke. One GPU owner and 1,663 RAM owners remained after 162 misses and 161 writebacks. File I/O counters stayed at the single preload of 14,394,871,296 bytes. Free VRAM sampled after execution was 8,520 MiB device-wide.
* Every sparse FFN saw `x[j] = ((j % 17) - 8) / 8` with zero residual. A separate local NumPy FP64 calculation read BF16 by shifting its bits, decoded the three E4M3 matrices independently and computed the weighted sum plus shared output. Layer 1 selected IDs [5,46,27,55,43,4], selected mass 0.40285382, combined L2 norm 3.76038649 and first output 0.07652169. The harness checks all six probabilities, norm and first element. Other layers check finite, nonzero output. Replaying layer 1 after the other 25 layers gave identical output.
* The combined Qwen regression passed 15/15 including nine hybrid tests, two chat tests and four real prefix tests. Legacy disk mode passed 4/4 prefix tests. At 4 and 8 layers with 16 and 1 exclusive slots, both sequential and chunked hidden relative L2 stayed below 1.34e-6. The first exclusive test used the full 40-layer config for its expected preload size. The assertion was corrected to count only the selected depth.
* Final validation passed 264/264 in 42,880 ms. The final rerun of DeepSeek, Qwen prefixes and Qwen chat passed 7/7. CLI detected `deepseek_v2` and exited 1 with `0x80004005` before READY as expected. Logs under `out/` include `last-build.log`, `last-vbuild.log`, `last-validation.log`, `last-smoke.log`, `last-memcheck.log`, `last-guard.log`, `regress.log` and `disk.log`.

## Reproduce locally

The Release cache uses the [Wave 2 handoff](orchestrator-handoff-wave2.md) disconnected preset, local dependency sources as read-only inputs, CUDA 13.2 and SM 120. Run GPU checks serially. The two optional Qwen dump directories come from the separate Golden workspace. No reference regeneration is needed.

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
$env:BLACKWELL_DSV2_DECODER = '1'
& $t '--gtest_filter=MoeCheckpointSmoke.Dsv2Exclusive'
foreach ($tool in 'memcheck','synccheck','racecheck') {
    compute-sanitizer --tool $tool --error-exitcode 50 $v '--gtest_filter=Dsv2Mla.*:Dsv2Yarn.*'
}
# Optional independent parity runs the same smoke again.
python -B D:/Projects/BlackwellLLM-Golden/scripts/check_dsv2_mla.py --model-dir F:/AI/models/DeepSeek-V2-Lite-Chat-FP8 --exe $t
$env:BLACKWELL_MOE_DUMPS_4 = 'D:/Projects/BlackwellLLM-Golden/dumps/qwen36_moe_4'
$env:BLACKWELL_MOE_DUMPS_8 = 'D:/Projects/BlackwellLLM-Golden/dumps/qwen36_moe_8'
$env:BLACKWELL_QWEN35_DUMPS_DIR = (Resolve-Path tests/integration/golden_dumps/qwen3.5_hybrid).Path
$env:BLACKWELL_MOE_EXCLUSIVE = '1'
& $t '--gtest_filter=*QwenMoePrefix*:Qwen35Hybrid.*:*QwenHybridChat*'
$env:BLACKWELL_MOE_EXCLUSIVE = '0'
& $t '--gtest_filter=*QwenMoePrefix*'
'' | & out/build/x64-Release/src/apps/Release/blackwell_llm.exe --model F:/AI/models/DeepSeek-V2-Lite-Chat-FP8 --ctx 128 --serve
```

The last command expects exit 1 with the explicit MoE generation refusal before READY. The DeepSeek case skips by default. An explicit decoder request without an index fails. The two Qwen depths skip independently without dumps. New fixture coverage in the decoder wave is limited to MLA and YaRN. The real smoke is inside the existing hybrid integration harness.

## Residency addendum | Offline Max-Plus replay of the 79af7b8 baseline

Run `python -B scripts/analyze_dsv2_cpm.py out/cpm-run.dag.csv` with the original sibling `.summary.csv`. The analyzer checks all eight cold phases and writes `.scenarios.csv`, `.paths.csv` (ordered layer and stage contributions), `.slack.csv`, `.sweep.csv`, `.thresholds.csv` and `.vram.csv` beside the inputs. The VRAM projection uses the summary exported with `--clock-log`.

| Phase | Cold service ms | Cold swap / profiled wall | Hot service ms | Hot kernels / host / sync tail / other device I/O ms | Warm hit-rate crossover |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill 4 | 643.385 | 89.0% | 20.141 | 10.488 / 9.342 / 0.258 / 0.053 | 96.64–96.86% |
| Forced decode | 228.169 | 87.8% | 9.134 | 4.578 / 4.199 / 0.304 / 0.053 | 95.51–96.15% |

**Cold.** Staging plus DMA account for 96.31% / 95.49% of the service paths. Edge slack is the target's latest start minus the source's earliest finish. All 891 / 312 DMA-to-host joins have zero slack. Prior expert use to eviction has median slack of 385 / 389 µs. Host issue gates these transfers.

**Hot.** Bypass staging, DMA, transfer calls and their waits on every hit. Kernels and host submission dominate together. Host time includes launch and other CPU work, which the DAG cannot separate. Keep all other service times fixed and leave dispatch gaps unassigned. Hot and warm times are modeled service paths, with no measured warm wall time or speedup claim.

**Warm.** Keep one eviction slot for misses and protect resident hits. Retain each miss's captured copy costs and reconnect eviction to the prior miss's last use. Across nine seeded placements, increase misses one grouped request at a time until median staging plus DMA reaches 50% of service. Prefill crosses from 49.13% at 14/446 misses to 50.84% at 15/446. Decode crosses from 47.62% at 6/156 to 51.46% at 7/156. Individual placements first cross at 15–16 and 7 misses respectively. The warm path uses the median swap-share placement at crossover. Expert IDs are absent, so the sweep cannot predict LRU hits.

**Capacity.** The 12 GB RTX 5070 reported 12,226.56 MiB total and 8,444 MiB free with one 8,650,764-byte slot already allocated. Grouping by layer and expert gives 446 prefill and 156 decode slots. Adding 445 / 155 slots leaves 4,772.74 / 7,165.25 MiB free, above the 1,536 MiB reserve. This assumes the requested experts are already resident. The current exclusive cache caps the pool at 96 MiB (11 slots). All 1,664 experts alone need 13,728.02 MiB. No runtime, residency policy or CLI/COM guard changes.
