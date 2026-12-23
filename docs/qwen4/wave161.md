# Wave 16.1 | Integer experts, GPU delivery and the selection gap

See [CPU arithmetic](wave161-integer.md) and [GPU-initiated delivery](wave161-delivery.md) for implementation details. All evidence paths below are relative to `evidence/wave161/` in Golden on the paired `experimental/wave16-1-integer-experts` branch.

**Keep the operational plan unchanged.** On this RTX 5070 and Ryzen 5 7500F the useful short-context change was the KV descriptor read inside the attention graph. The 128-token GPU control averaged 45.05 tokens/s on the new binary. The opt-in descriptor path reached 46.41, recovering 16.76% of the Oracle +2 improvement. No replacement for ordinary expert DMA won the matched decode matrix.

[Download the interactive Gantt](wave161-gantt.html?raw=true) · [Research history and viewer guide](research-history.md)

Additional Golden evidence includes timing tables (`tables.md`), selection gap analysis (`gap/README.md`), reproduction commands (`reproduce.md`) and the qualification policy (`policy.md`).

## Plain decode

Three interleaved repetitions on a single Release executable, 128 generated IDs per context, full 1,024-wide prefill and the existing 1,213-slot max14 configuration. Values are mean tokens/s. All 96 turns (`plain.json`) include the binary fingerprint, input hash, output digests, per-turn latencies, positions and run order.

| Assignment | 128 | 4K | 8K | 16K |
|---|---:|---:|---:|---:|
| GPU Copy Engine | 45.05 | 36.71 | 27.33 | 25.61 |
| Perfect Oracle +2 | 53.13 | 42.90 | 30.15 | 28.24 |
| In-graph KV descriptors | **46.41** | **37.29** | **27.62** | **25.77** |
| SM staging | 43.22 | 35.93 | 27.15 | 25.44 |
| Direct mapped | 12.56 | 12.03 | 11.02 | 10.69 |
| Direct with promotion | 24.74 | 22.33 | 19.29 | 18.36 |
| Adaptive delivery | 41.77 | 35.29 | 26.71 | 24.94 |
| VNNI, at most one CPU rank per layer | 35.83 | 29.13 | 23.52 | 22.51 |

All 10,752 IDs across seven exact arms, including the control, matched with identical stopping and positions. The approximate row matched 507/1,536 IDs position-wise in free generation. After the first divergent token the subsequent workloads can differ. This is separate from top-1 agreement under teacher forcing. The first GPU repetition was slower at longer lengths. The descriptor path won 3/3 comparisons at 128 and only 1/3 at 4K and 8K. At 16K the last two wins were just 0.02 and 0.01 tokens/s. Three repetitions do not support a reliable long-context speedup.

## Gap before #1940

**Completed for CUDA and the local fix. Blocked for WDDM attribution.** The original critical chain on forward 6 reached append_bf16 at 6556.083 µs, then waited 37.536 µs before a 144-byte KV page descriptor upload. That copy ran for 1.024 µs. A second 34.977 µs gap ended at compact_selection at 6629.620 µs. All three host submissions had already finished. Index selection had completed, with no pending host fence, intervening event wait or KV page-in on this boundary. The 72.513 µs without recorded GPU activity is excluded from DMA.

BW161_DESCRIPTOR=1 stages the mapped table in a kernel at the start of the existing attention output graph. The two graph launches remain. The median short boundary fell from 73.345 to 4.064 µs. Removing just the two measured release residuals from the original DAG saved 0.757 ms/step in replay, compared with 0.011 ms/step for removing the copy service alone. A new clean repeat measured 24.122 ms against 23.557 ms with the fix, a saving of 0.565 ms/step. The first new baseline coincided with compilation and is retained as a diagnostic only.

The 1,120-window audit (`gap/layers.csv`) scans all layers, all fourteen selections and four original contexts, plus repeat captures. This boundary occurs at all ten QSA layers. At long contexts a different selection readback and synchronization chain intervenes. Nsight disabled WDDM tracing because the session lacked administrative privileges. CUPTI establishes the graph-to-copy-to-graph boundary but cannot distinguish driver batching, engine handoffs and OS scheduling. See the correlations and predecessors (`gap/reference.json`).

## CPU arithmetic and qualification

**Completed using an attributed C++ port.** The pinned [Magnitude source](https://github.com/magnitudedev/magnitude/tree/7f984480c106209c931dda3147b29d2a6db31754/inference/engine/executor/src) was inspected directly, including experts/site.rs, experts/compute.rs, native/qualification/site.rs and native/tuning/precision.rs. Its worker pool and precision qualification are coupled to its executor and tensor layout. We ported the relevant arithmetic to the existing Blackwell record layout. We did not time Magnitude's Rust runtime. The implementation uses symmetric max/127 groups of 32, signed INT8 activations, corrected INT32 dots over 16 weights, E4M3 and global rescaling in FP32, fused gate/up and SwiGLU, requantization and down projection. It uses nearest-even reciprocal multiplication. See the paired Engine notes in docs/qwen4/wave161-integer.md for the precise differences.

The standalone screen ran first. The full ledger (`cpu.json`) includes quantization, packing, warm reuse, forty rotating groups, 1–8 selected experts and 1–12 workers. The initial screen favored AVX2, as documented in the Engine notes. Rankings varied with cache state and the run. In the repeated screen with scale checks, VNNI was the fastest compact implementation for a single rotating expert at 74.9 µs, against 78.85 µs on AVX-512BW and 87.65 µs on AVX2. Prepacking reduced the warm one-expert median to 39.6 µs. It cost 1,271.65 µs per expert to build, grew each record to 3,932,160 bytes and took 98.45 µs on rotating inputs. A full packed bank would add 37.5 GiB. It stays in the bounded harness.

The frozen criteria (`policy.md`) preceded measurement. All four implementations passed locally on 320 real routed experts. VNNI pooled relative RMSE was 1.1691%, cosine 0.999932 and max absolute error 0.04047, or 0.724% of the reference peak. The weighted routed contribution had 1.0216% relative RMSE and max absolute error 0.01138. These compare with FP64 matrix products on decoded weights and floating activations. The per-layer tests measure the routed sum before shared expert and residual addition. The rest of the decoder is unchanged in the end-to-end comparisons.

**Reject all-layer admission.** On an unseen 128-ID technical continuation, one VNNI rank at each layer produced perplexity 11.465 versus 11.953 native, with 118/128 top choices equal. Mean forward KL was 0.08537 nat, above 0.01. AVX-512BW matched VNNI. AVX2 had KL 0.08400 and 117/128 agreement. Even replacing one rank by FP64 at each layer had KL 0.09255 against native NVFP4. A separate same-binary comparison with FP64 on the CPU-assigned ranks gave VNNI KL 0.10104, 111/128 agreement and a 4.88% perplexity increase. Different arithmetic can change later routes even under the same token prefix. These tests are neither full-model FP64 evaluation nor a broad corpus quality claim.

**Restricted pass.** A second preregistered assignment (`extension.md`) permits one rank only at layer 39. On a fresh continuation its mean KL was 0.000458, perplexity 11.402 versus 11.352, and top-1 agreement 128/128. In the 128-token screen this assignment issued 122 CPU jobs, all in layer 39. This is the only approximate assignment tested that cleared both gates. It stays opt-in. Detailed numerical evidence (`qualification.json`) includes per-layer errors, vocabulary-wide logit comparisons and transcript hashes.

After skipping 39 unused activation readbacks, we repeated the teacher gate and ran a supplementary matched trial (`restricted.json`) on the final ordinary build. The teacher result was unchanged. Each cell below represents one turn in tokens/s.

| Assignment | 128 | 4K | 8K | 16K |
|---|---:|---:|---:|---:|
| GPU Copy Engine | 44.97 | 37.37 | 27.45 | 25.88 |
| Layer 39 VNNI | 44.35 | 36.85 | 25.35 | 24.31 |
| Perfect Oracle +2 | 51.86 | 42.27 | 28.54 | 26.73 |

The restricted path trailed its matched GPU control at every length. Free-running IDs matched at 128/128, 128/128, 77/128 and 128/128 positions respectively. The 8K run diverged despite perfect teacher-forced top-1 agreement on the separate passage.

## Persistent workers and Host Nodes

**Completed.** The generation counter publishes preallocated work with release/acquire ordering. Workers cooperate on row tiles with one intermediate barrier and a completion countdown. Four unpinned spinning VNNI workers took 36.0 µs for one rotating expert, including median 1.0 µs input quantization, 0.2 µs dispatch, 34.75 µs execution and 0.1 µs completion. Component medians need not sum to the total median. Physical pinning helped some tails. Twelve spinning workers on twelve logical CPUs starved the publisher and barrier participants. The median exceeded 21 ms for one expert. More than six distinct physical cores are **unsupported** here.

With six pinned workers a 64 MiB H2D transfer raised one-expert latency from 44.8 to 86.3 µs and eight-expert latency from 307.3 to 630.05 µs. The copy was still pending at CPU completion in 798/800 samples at roughly 28.8 GB/s. The earlier CPU pilot had unreliable overlap because Windows overslept. The final VNNI (`traffic-vnni.json`) and AVX2 (`traffic-avx2.json`) trials used a CUDA event and a bounded host spin before dispatch.

The actual stream-deadline table (`tables.md`) shows 449/466, 358/449, 272/447, 179/413, 41/415, 1/393, 0/422 and 0/480 batches on time for one through eight experts. These are separate connected caps using all-layer diagnostic execution. They exclude unfilled batches. A deadline precedes callback wake-up, result H2D and scatter. Changing assignments changes future cache contents. Even one CPU expert added 6.318 ms/step against the clean GPU profile. Winning release intervals before activation D2H, result H2D and scatter totaled 4.680 ms. Their physical copy services totaled just 0.079 ms. Recomputing all maxima after removing CPU expert service alone saved 0.0065 ms. CPU service overlapped kernels for 1.444 ms/step and expert DMA for 0.226 ms/step.

The CUDA 13.2 probe (`host.json`) used cudaGraphAddNode and cudaHostNodeParamsV2. Callbacks invoke no CUDA APIs. Every graph was instantiated once. The ticketed mapped path used pinned descriptors, a resident host relay, an independent team and GPU polling. A parallel GPU timer kernel ran for 80 µs. There were 100 trials per cell after warm-up. Spans use GPU timestamps. Host-to-GPU alignment used a bracketed handshake with sub-microsecond typical half-width and up to 0.932 µs measured drift. Individual sub-microsecond cross-clock figures should be interpreted at that resolution.

| Mode | Dispatch p50 / p95 / p99 µs | Continuation p50 / p95 / p99 µs | Median overlap µs | Median span µs |
|---|---|---|---:|---:|
| Empty blocking | 115.85 / 128.74 / 136.22 | 26.18 / 38.66 / 84.15 | 0.00 | 141.20 |
| Empty SpinWait | 2.21 / 18.62 / 27.41 | 92.08 / 96.18 / 208.43 | 0.10 | 94.43 |
| SpinWait inline, one | 2.25 / 19.20 / 19.54 | 25.71 / 44.51 / 124.90 | 73.70 | 119.39 |
| SpinWait team, one | 2.46 / 2.79 / 3.09 | 48.21 / 53.27 / 142.90 | 42.75 | 93.02 |
| Independent mapped, one | 1.81 / 1.99 / 2.03 | 0.85 / 1.13 / 1.31 | 39.84 | 81.89 |

Continuation includes any GPU scheduling delay behind the independent branch. The mapped mechanism removed 11.14 µs of median span against the one-expert SpinWait team in this isolated probe. Its timing uses real CPU kernels with host-resident inputs and outputs. The independent graph branch measures physical overlap with a timer kernel, not a full decode. The connected SpinWait and blocking experiments joined a previously dispatched team only when it was still outstanding. They used 94 and 100 Host Nodes across 12 steps. Median dispatch alone overstates the opportunity. The connected step means were 30.366 and 30.819 ms, both above the GPU control. The corresponding 128-ID research screens were 36.93 and 36.11 tokens/s, compared with 36.05 for the stream callback. These are single instrumented screens, separate from the ordinary matrix.

## GPU-initiated expert delivery

**Completed for all four delivery policies and promotion.** The [Magnitude staging kernel](https://github.com/magnitudedev/magnitude/blob/7f984480c106209c931dda3147b29d2a6db31754/inference/engine/kernels/kernels/cuda/routed_stage_host.cu) informed the coalesced SM implementation. The 12,700-sample sweep (`delivery.json`) uses real NVFP4 records, captured activations, the native bank kernels, vector width, CTA count, unrolling, independent loads, cache policies and a resident control. All staged bytes and outputs were verified. The paired Engine report docs/qwen4/wave161-delivery.md explains each variant and the paired-mask analysis.

SM staging removed per-miss CPU copy submission. Mapped reads eliminated staging. Both retain owner-side validation and transactional publication. In isolation SM staging beat host-submitted DMA at every count. At one miss, eight staging CTAs completed in 94.85 µs against CE 214.48 and direct 190.69. Parallel staging increased the seven-resident span from 51.68 to 111.82 µs. Integrated SM staging therefore ran before resident work. Router-to-first-CE activity was 52.83 µs median versus 20.42 µs to SM kernel start. The latter is a proxy. The first PCIe transaction and driver-queue residence are **blocked** by missing bus and privileged ETW telemetry. The microbenchmark additionally records device-side pre-load timestamps. No measurement establishes that WDDM delay disappeared.

With equal routed IDs and hit masks, The median SM penalty was 22.26 µs for one miss and 10.11 µs for two. At three, SM saved 2.96 µs. The crossover moved to six by mean. Median payload rates for nonempty groups were 26.97 GB/s on CE and 25.87 on SM. SM won 261/552 matched pairs. Direct lost all 56 matched all-cold groups. Without promotions, a cold cache remained cold. Consecutive reuse promotion overlapped 176.35 of 176.55 ms of CE work with mapped kernels but paid for two reads. The adaptive rule picked direct at one miss, SM at two to three and CE from four. It lost 315/506 matched pairs. The short decode slowdown persisted across all four lengths.

## Validation and limits

**Completed.** All 149 Q4 and MoE tests passed on the final build. Eight offline profile tests passed. Exact-mode validation, invalid scale recovery, mixed-mask scatter, transactional failures, continuation, cancellation at position 144, rollback, retry, reset and 12,288-token wide prefill at width 1,024 passed. The validation ledger (`validation.json`) contains 14 connected cases across seven policies. All measured captures had zero node parameter or executable updates. The profile ledger (`profiles.json`) contains all 20 schedules with independent CPU, kernel, DMA, idle, overlap and Max-Plus estimates. Winning path service is distinct from counterfactual savings after recomputing the DAG. Screens (`screens.json`) retain the separate connected diagnostics.

Both the Golden renderer and the blackwell-gantt extension passed 5,412 view checks covering the full step and 40 layer views across 12 steps in 11 configurations. They produced byte-identical HTML. The page was also checked in Chromium at 1,580 and 580 pixels wide.

The earlier Wave 16 exact CPU routing, Top-K and adaptive CPU tests remain in the paired Wave 16 evidence. This extension closes the unrun integer, traffic, Host Node, SM staging and mapped execution experiments. It does not promote a numerical mode, alter the cache capacity or enable any research switch by default. The timeline includes 11 representative arms, aligns steps by selection index while allowing approximate routes to differ, and separates the isolated Host Node trial from the connected host and worker lanes.

## Experiment register

| Investigation | Status | Evidence and scope |
|---|---|---|
| Magnitude arithmetic port, isolated Q8, AVX2, AVX-512BW, VNNI, packing, warm and rotating inputs | Completed | CPU (`cpu.json`) and paired Engine implementation notes. The alternative port was used. |
| FP64 error, layer sums, KL, perplexity and agreement | Completed | Qualification (`qualification.json`) and restricted rerun (`restricted.json`). All-layer rejection remains in force. |
| Persistent generation publication, spinning, affinity and 1–8 expert deadlines | Completed | Timing distributions (`tables.md`), traffic (`traffic-vnni.json`) and connected schedules (`profiles.json`). |
| One distinct physical core per worker above six | Unsupported | Six physical cores available. Unpinned SMT runs extend through 12 workers. |
| Empty blocking and SpinWait, inline integer, team SpinWait and independent mapped workers | Completed | Isolated graphs (`host.json`), timeline samples (`host-timelines.json`) and connected joins (`screens.json`). Independent mapped dispatch and inline computation were isolated probes. |
| CE, SM copy, direct, promotion, adaptive, resident contention, bandwidth and crossover | Completed | Delivery (`delivery.json`), critical paths (`profiles.json`), plain runs (`plain.json`). Fixed miss counts in the harness, naturally occurring counts for decode. |
| First physical PCIe transaction | Blocked | No bus-level instrumentation. CE start, kernel entry and pre-load timestamps are identified separately. |
| Event #1940, recurrence, Max-Plus replay and in-graph fix | Completed | Raw correlations, contexts and recurrence (`gap/README.md`). |
| Driver packet and WDDM scheduling attribution | Blocked | Trace warning and CUDA-only repeat (`gap/README.md`). No privileged ETW events. |
| Same-binary controls at four lengths, exact regression, recovery, prefill and graph stability | Completed | Validation (`validation.json`), measurements (`plain.json`) and profile checks (`profiles.json`). |
| Gold timeline with transfer, mapped, CPU, Host Node and Max-Plus lanes | Completed | Standalone viewer (`gantt.html`) and portable data (`gantt.json.gz`). |
