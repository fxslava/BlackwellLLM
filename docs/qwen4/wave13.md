# Wave 13 · CUDA Graph decode fusion

## Primary comparison

The fastest tested main configuration was **`--native-graphs 31 --fusion 183`**, averaging **41.63 tok/s** at 128 prompt tokens. This gains 9.6% over the same-binary graph control and falls short of the 45–50 research target. The setting combines HC, GDN, shared, QSA projection, checked greedy reduction and resident KV. It keeps graph updates at zero. There is no speculative decoding or precision change.

A single RTX 5070 ran the ordinary Release build of Engine a69ae61 and the connected Qwen4-35B-A3B-NVFP4 model. We ran 14 arms in each of three rounds, reversing and rotating the order. Every process used the same frozen code corpus, 16,544 capacity, 1,024 expert slots, 2,048 KV slots, 1,024 prefill width and 128 generated IDs after each reset. All 21,504 IDs matched the same-binary control and frozen Wave 9 digests. Throughput below is the arithmetic mean of three plain runs. Saved milliseconds are computed from unrounded paired decode intervals divided by 128. Positive means faster.

| Arm | 128 | 4K | 8K | 16K | Saved ms at 128 | Saved ms at 4K | Saved ms at 8K | Saved ms at 16K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fast12 | 37.99 | 32.52 | 25.00 | 23.74 | — | — | — | — |
| hc13 | 39.64 | 33.78 | 25.96 | 24.50 | 1.102 | 1.137 | 1.481 | 1.293 |
| gdn13 | 38.58 | 33.00 | 25.57 | 23.88 | 0.407 | 0.443 | 0.892 | 0.234 |
| shared13 | 38.19 | 32.80 | 25.46 | 24.00 | 0.140 | 0.261 | 0.736 | 0.446 |
| routed13 | 37.52 | 32.16 | 25.02 | 23.58 | −0.324 | −0.350 | 0.039 | −0.283 |
| qsa13 | 37.56 | 32.27 | 24.90 | 23.43 | −0.306 | −0.251 | −0.173 | −0.590 |
| greedy13 | 37.70 | 32.30 | 25.09 | 23.66 | −0.203 | −0.223 | 0.150 | −0.147 |
| tail13 | 38.19 | 32.62 | 25.30 | 23.89 | 0.140 | 0.091 | 0.483 | 0.265 |
| kv13 | 38.38 | 32.55 | 25.00 | 23.63 | 0.274 | 0.025 | −0.008 | −0.217 |
| f129 | 39.91 | 33.80 | 25.97 | 24.29 | 1.269 | 1.161 | 1.505 | 0.947 |
| f131 | 40.84 | 34.33 | 26.17 | 24.74 | 1.843 | 1.613 | 1.788 | 1.703 |
| f135 | 40.78 | 34.18 | 26.36 | 24.81 | 1.798 | 1.484 | 2.061 | 1.811 |
| f151 | 40.89 | 34.12 | 26.09 | 24.83 | 1.862 | 1.429 | 1.653 | 1.836 |
| **f183** | **41.63** | **34.85** | **26.59** | **25.02** | **2.307** | **2.054** | **2.395** | **2.148** |

The three short control rates were 37.76, 38.11 and 38.09. The corresponding f183 rates were 41.65, 41.59 and 41.66. A slower cluster affected several second-round arms, including f151 and qsa13. We kept those runs. Three repetitions establish the paired measurements here, with limited power for small effects. QSA projection and greedy alone regressed at 128 in this matrix. Their isolated results and the combined rates do not establish additivity. The resident shortcut is inactive at 4K and longer, making its small long-context deltas a useful indication of ordinary variability.

With the 16,544-position configuration, both main arms prepared 227 executables. Total bound nodes fell from 3,830 to 2,489. Summed host preparation averaged 25.11 vs 18.22 ms, outside steady decode. Device-wide free memory decreased by 30 vs 26 MiB on all three paired runs. These are allocator-level observations. The same 448-byte expert binding and scratch reservations remain in both arms. Per-phase timing is in Golden `evidence/wave13/summary.json`.

## Measurement and priority

Before changing the kernels we traced the preserved Wave 12 research binary (e4105d4) on an RTX 5070 with native graphs 31. The 12 interior selection-to-selection steps averaged 28.788 ms. GPU inactivity was 6.991 ms, including 5.487 ms after the next submitting API returned. There were 2,038.42 physical kernel executions and 273.17 host kernel or graph submissions per step. Split layers and pooled index variants account for fractional averages.

Max-Plus assigns each activity a finish time equal to its service plus the latest predecessor finish. The DAG includes host order, stream FIFO, graph nodes, transfer generations, explicit waits and joins. Residual device release time is fitted to the observed start. It includes unobserved scheduling dependencies. It cannot identify a specific driver bottleneck. An independent reverse walk verifies the makespan under 32 scenarios per step. Only winning intervals sum to latency. Inclusive host blocking overlaps device service. GPU idle is the complement of the union of kernels, transfers and clears.

| P0 subsystem | Physical kernels | Service ms | Winning kernel ms | Winning release ms | Principal logical bytes per step |
|---|---:|---:|---:|---:|---|
| GDN | 420 | 4.581 | 4.581 | 0.133 | 2,021,130,240 projection weights and 125,829,120 recurrent state read + write |
| HC reads and joins | 645 | 3.338 | 3.338 | 0.183 | 684,720,128 projection weights |
| Shared expert | 200 | 0.742 | 0.742 | 0.033 | 251,822,080 weights |
| Router | 80 | 0.237 | 0.237 | 0.053 | 41,943,040 weights |
| Routed, resident | 172.92 | 1.487 | 0 | 0 | Part of 566,241,280 aligned expert bytes across all phases |
| Routed, missing, unsplit and scatter | 240 | 1.342 | 1.342 | 0.212 | 195,382,733 actual expert H2D bytes on average |
| Score cast and merge | 80 | 0.051 | 0.051 | 9.431 | 1,280 FP32 score bytes one way |
| QSA projections and index | 167.5 | 1.311 | 1.311 | 0.477 | 571,473,920 projection weights and 82,040 IDs D2H bytes |
| KV service | 20 | 0.247 | 0.247 | 0.857 | 1,440 descriptor H2D bytes |
| Logits | 1 | 1.630 | 1.630 | <0.001 | 1,017,118,720 weights and 993,280 logits D2H bytes |
| PLE and embedding | 12 | 0.106 | 0.106 | 0.051 | 2,052 staged bytes including position |

The 40 route fences blocked the host for 15.598 ms in total. The ten index readbacks and waits accounted for 4.213 ms of blocking. State and selection outside layers accounted for another 1.862 ms and 66,763,776 D2D bytes, including the rollback plane. PLE blocked for 0.452 ms. The payloads above are derived from tensor dimensions except for copies measured by CUPTI. L2 reuse, repeated lane loads and cache-line amplification affect actual DRAM traffic. For example, the logits weights alone imply 624 GB/s at the observed time against the reported 672 GB/s peak. We kept that multiply intact.

### Why these candidates

The planning replay in Golden `rank.json` sets only selected durations to zero on the fixed baseline DAG. These are optimistic exposures in milliseconds per step. A replacement still has a cost, and changing a fence can move the winning path.

1. HC injection and epilogues exposed 1.052 ms. A one-block injection is poorly distributed. Co-issue its four rows with the 256 down rows and keep the original activation round. Leave up and collapse separate because the extra reduction needs cross-warp communication.
2. Shared gate, up and scalar exposed 0.358 ms. Test sharing input loads while keeping independent accumulators. Separately test the 2.455 ms fitted release before score casting. Moving the whole branch before route visibility risks losing DMA concurrency, so measure it as a scheduling control.
3. GDN conversion, beta and narrow projections exposed 0.338 ms. Read BF16 weights at use and keep the state update unchanged.
4. Inline expert scales exposed 0.231 ms. Repeated FP8 loads and conversion can outweigh eliminating a large temporary. No resident service lay on the winning chain. Preserve the asynchronous resident and missing split.
5. QSA K, V and gate splitting exposed 0.132 ms. Co-issue the index projection too. After the first traces, test a resident-prefix shortcut against the combined 1.334 ms of winning QSA and KV release delay. Preserve the page decision for misses.
6. Selection and logits readback exposed 0.112 ms. Test a checked one-block greedy reduction. Keep stochastic sampling on the original code path.

The original GEMV used 37 registers per thread, scan 40 and routed projection 39. On this 48-SM device their block shapes allow up to 48 warps per SM. An undersized grid can leave most of this capacity idle. See the timeline for register, shared-memory and grid limits, separately from GPU inactivity.

## Implementation

Use the Wave 12 mapped configuration with `--native-graphs 31`. Omitting `--fusion` gives the original graph control. The experimental mask is a sum of the bits below. Capture records the chosen kernel sequence and immutable pointers once. No node argument refresh, recapture, new workspace allocation or eager prefill kernel change is required. The session owns all captured buffers. Existing output publication, lease and rollback boundaries remain in force.

| Bit | Arm | Change | Logical intermediate traffic avoided per token |
|---:|---|---|---:|
| 1 | hc13 | Joint down and injection projection with rounded activations | 168,448 B |
| 2 | gdn13 | Four input projections, rounded beta sigmoid and direct BF16 weight reads in conv, scan and norm | 7,918,080 B |
| 4 | shared13 | One warp evaluates each gate/up pair with shared input loads and rounded SwiGLU. The independent scalar uses the same grid | 327,680 B |
| 8 | routed13 | Inline FP8 scales in both NVFP4 projections. The existing producer still publishes the binding | 503,316,480 B |
| 16 | qsa13 | Query, gate, key, value and index rows written directly to their consumers | 655,360 B |
| 32 | greedy13 | One direct finite check and stable argmax before the existing synchronous readback | 993,272 B less D2H per greedy selection |
| 64 | tail13 | Append score cast and shared work after the router before host visibility | No tensor change, 40 fewer host graph launches |
| 128 | kv13 | Use resident prefix page views on short decode | 82,040 B less D2H on ten hits |

The intermediate ledger counts one FP32 store and one FP32 reload per eliminated value. For example, HC removes `81 × 256 + 80 × 4` such values, GDN removes `30 × (32,768 + 32 + 32 + 128 + 32)`, shared removes `40 × 2 × 512` and QSA removes `10 × 8192`. Mask 183 avoids 9,069,568 B of logical intermediate traffic plus up to 1,075,312 B of D2H. It retains the full logits tensor and the established admission budget. GDN uses a smaller slice of the existing arena. Logical traffic is distinct from allocated memory and DRAM counters.

All projection variants keep the original 32-column lane stride, FP32 accumulation order, warp shuffle tree and BF16 round before the activation. GDN reuses the same recurrence and rounding logic. Router probabilities reach the mapped mirror before score rounding. Routed experts retain ascending ID order, the original rank permutation for scatter, the resident/missing split, the reader and upload fences, and one sticky failure status. The direct greedy reduction maps signed zero to a tie, checks every logit and selects the lowest ID on ties. The eight-byte result uses dead input scratch after the transaction join, including the first selection after prompt prefill. Temperature sampling still downloads all logits.

The prefix shortcut applies only during one-row graph decode through position 2,047. At most 512 complete groups and a causal tail can be selected. The GPU still computes and consumes exactly the original sparse IDs. The CPU supplies all causal views when replicas are already valid. It retains ascending touch order and validates each replica generation. The preceding mapped router join covers the previous descriptor upload and readers. A pending prefetch, missing page, trace observer or longer context takes the original lookup, upload and overflow path. The current mutable page stays in the append ring until commit. Cancellation drains streams and discards replicas before retry.

### Hardware counters

Measured on isolated CUDA validation fixtures with Nsight Compute. The number of invocations and the grid mix vary by fixture. The time column is the mean of profiled launches in that fixture. Occupancy uses SM active cycles. Only the graph traces and plain runs measure connected execution.

| Kernel | Samples | Registers per thread in trace | SM ceiling | Grid ceiling | Achieved occupancy | DRAM read MB | Duration µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| hc_down_inject | 2 | 38 | 100% | 11.1–11.3% | 11.16% | 4.349 | 14.69 |
| gdn_project | 3 | 28 | 100% | 100% | 89.79% | 51.087 | 82.29 |
| shared_swiglu | 1 | 38 | 100% | 22.4% | 21.18% | 4.283 | 10.08 |
| qsa_project | 1 | 37 | 100% | 100% | 89.21% | 40.833 | 66.30 |
| q4_checked_greedy | 7 | 16 | 66.7% | 1.4% | 66.35% | 1.142 | 26.52 |

Greedy uses one 1,024-thread CTA. Its active SM can occupy two thirds of the warp slots while the other SMs are idle. Counter samples include unrelated DRAM transactions and cache effects. A zero write count during one kernel says nothing about whether an eventual eviction reaches DRAM. Golden counters.csv retains all 347 observations, including the original projection kernels.

The scale experiment illustrates the bandwidth trade. Across 32 paired shapes per variant, mean gate/up projection DRAM reads fell from 6.51 to 5.02 MB, yet mean service rose from 22.48 to 40.30 µs. Mean down projection time rose from 11.13 to 15.35 µs. Inline unpacking repeats scale decoding across eight lanes. The shorter producer and less DRAM traffic failed to offset this cost.

## Incremental Max-Plus results

Each configuration below has its own connected trace, separately reconstructed from the same final research executable. Shown are means over 12 interior steps, in milliseconds except counts. Service is host time spent inside graph launches. Blocking is inclusive host API time. Overlap is actual resident-kernel and expert-DMA interval intersection. Fractional counts reflect the same layer routes across the runs.

| Arm | Wall | Idle | Physical kernels | Submissions | Graph service | Blocking | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| fast12 | 28.273 | 6.538 | 2038.42 | 273.17 | 1.872 | 22.438 | 0.850 |
| hc13 | 27.154 | 6.460 | 1797.42 | 273.17 | 1.788 | 21.424 | 0.862 |
| kv13 | 27.452 | 5.810 | 2038.42 | 273.17 | 1.846 | 21.862 | 0.880 |
| gdn13 | 27.921 | 6.517 | 1798.42 | 273.17 | 1.741 | 22.301 | 0.864 |
| shared13 | 27.930 | 6.369 | 1918.42 | 273.17 | 1.713 | 22.451 | 0.876 |
| qsa13 | 27.979 | 6.363 | 1998.42 | 273.17 | 1.789 | 22.355 | 0.877 |
| greedy13 | 28.061 | 6.299 | 2039.42 | 274.17 | 1.767 | 22.415 | 0.871 |
| routed13 | 28.630 | 6.367 | 2038.42 | 273.17 | 1.812 | 22.824 | 0.988 |
| tail13 | 27.533 | 5.998 | 2038.42 | 233.17 | 1.514 | 22.264 | 0.862 |
| f129, HC + KV | 26.335 | 5.716 | 1797.42 | 273.17 | 1.719 | 20.928 | 0.879 |
| f131, add GDN | 25.830 | 5.614 | 1557.42 | 273.17 | 1.574 | 20.654 | 0.900 |
| f135, add shared | 25.993 | 5.928 | 1437.42 | 273.17 | 1.670 | 20.510 | 0.852 |
| f151, add QSA | 26.065 | 5.882 | 1397.42 | 273.17 | 1.664 | 20.591 | 0.867 |
| f183, add greedy | 25.710 | 5.497 | 1398.42 | 274.17 | 1.580 | 20.537 | 0.879 |

Against the final control, mask 183 shortened the fitted winning chain by 2.563 ms. HC reads fell from 3.173 to 2.140 ms, GDN from 4.593 to 4.230, shared from 0.741 to 0.559, and QSA projection/index from 1.312 to 1.249. Fitted device release time fell from 11.265 to 10.723 ms and host gaps from 1.410 to 1.264. Blocking calls fell from 54 to 44. There were 186.58 graph launches per step in both arms. Fused nodes save physical work while checked greedy adds one direct submission. No measured path updated graph nodes or performed capture or allocation in the steady window.

The largest remaining idle intervals preceded direct expert H2D (1.980 ms) and the score cast (1.616 ms). Tail capture removed 40 graph launches but shifted 5.549 ms of expert H2D and 2.190 ms of expert compute onto the winning chain. An earlier pilot actually slowed from 27.947 to 28.129 ms with the same scheduling change. Inline scales increased winning routed compute from 1.347 to 1.692 ms. We excluded both experiments from the combined candidate. Shared and QSA each helped in isolation, but adding them in succession to f131 increased the profiled wall by 0.163 and 0.072 ms. These are single traces subject to clock and scheduling variation. Use the repeated plain rates above to judge the end-to-end effects.

## Validation

* 139 focused Q4 and MoE tests passed. Byte checks cover HC with and without injection, GDN intermediates and state across three transitions, shared SwiGLU, QSA split layout and greedy signed-zero ties, NaN and both infinities. Routed tests exercise all split counts, permutations, invalid scales in either phase and poisoned scratch. Cancellation and cold retry cover both replica misses and the resident fast path.
* All 14 fresh trace variants agreed on the prompt, 14 selected IDs and all 480 interior per-layer miss counts. The main and planning graphs passed 5,760 reverse checks. The interactive timeline was smoke-tested with a Node canvas and DOM stub for all 615 capture and layer combinations.
* At 12,288 prompt tokens, three interleaved wide gates averaged **581.91 vs 582.60 tok/s** for fast12 and f183. Mean instrumented TTFT was 21.117 vs 21.092 s. All six matched the frozen two visible IDs and advanced through EOS to position 12,291. Prefill remained on the original wide kernels. Small rate differences here are within observed variation.
* The matched lifecycle ran initial generation, continuation, cancellation at position 144, retry and reset. Positions were 136, 144, 269 and the same three again. The transcript hashes matched. Admission rejection for low pinned, RAM and VRAM budgets, reopen and invalid fusion masks passed. A 2,040-token prompt crossed the shortcut threshold with 24 matching IDs at both 2,048 and 64 KV slots. The small pool forces the ordered overflow fallback.
* Independent source review examined warp reductions, rounding, scaled expert indexing and sticky invalid status, graph ownership, mapped route visibility, staging reuse and transaction drains. It prompted an explicit rejection of inline scales without native expert graphs. No blocking correctness issue remained.

The paired Golden `evidence/wave13/README.md` lists commands, raw-data exclusions and the offline replay procedure. The two Release builds use the same runtime source. Only the research build records NVTX and graph nodes. The first planning binary was preserved separately. The experimental controls remain opt-in.

## GPU sampling on the integrated candidate

A second same-binary experiment starts with f183 as A. All arms retain native graphs 31 and fusion bits 151. CPU is the full-readback control. CPU and A were rebuilt in the trial binary to avoid comparing rates across builds. The trial source is Engine `experiment/w13-23587282-sample-trials`, commit `3740e85` on top of `a69ae61`. The slot handoff includes a verified incremental Git bundle.

* **CPU, f151** reads all 248,320 FP32 scores and scans them in vocabulary order. **A, f183** keeps the original logits on device and uses a single 1,024-thread checked argmax. A monotone integer key orders finite FP32 scores, treats signed zeros equally and makes any nonfinite value fatal. Ties resolve to the lowest vocabulary ID. Readback uses the existing selection synchronization and returns two 32-bit words for the token and invalid flag. This saves **993,272 D2H bytes per greedy selection**.
* **B, f439** adds 256. A separate prebuilt head graph uses the original lane-strided FP32 dot products and shuffle order. It retains the original final BF16 round before comparison. The rounded keys have 16 spare low bits. Each eight-warp block emits one packed winner with reversed local ID. One CTA reduces 31,040 winners. This replaces a 993,280-byte logits row with 124,160 bytes of scratch, avoiding 1,738,240 logical bytes of intermediate writes and rereads per eligible forward. The weight traffic remains 1,017,118,720 bytes. The local reduction is part of LM head time. The alternate capture adds one executable with eight nodes.
* **C, f695** adds 512 to A. It reads the checked device ID directly in one embedding kernel for all four HC streams. The two-word host copy runs asynchronously on the producer stream into the existing pinned lane after its PLE upload has completed. The transaction join covers this copy. The host still checks the flag and handles output, EOS, cancellation and the CPU n-gram hash. **B+C, f951** consumes B's packet the same way. All addresses are stable. The packet and first embedding plane are disjoint until consumption. No capture, node edit, extra blocking call or allocation is required in the steady window.
* First selection from prefill or a resumed session uses A for the GPU arms. Final, stopped and EOS forwards keep full logits for continuation. Diagnostics, positive-temperature sampling and rollback keep the original full head. A transaction abort clears transient bindings before committed-prefix replay. No device ID bypasses the host decision to advance.

### Where time went

Values in microseconds per step from 12 interior windows of a connected 14-ID run. DMA measures physical copy service. API is the inclusive host call. Issue to finish includes queued work. CPU spans readback return to the end of the marked selection, or the checked packet consumption for C. These times overlap.

| Variant | LM head | Separate reduction | D2H bytes | DMA | API | Issue to finish | CPU | Select entry to embedding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 1681.2 | 0 | 993280 | 36.59 | 119.94 | 62.87 | 130.06 | 525.0 |
| A | 1647.6 | 22.96 | 8 | 1.06 | 92.76 | 88.16 | 0.26 | 356.4 |
| B | 1613.8 | 3.26 | 8 | 0.90 | 25.49 | 23.03 | 0.24 | 285.5 |
| C | 1666.3 | 22.82 | 8 | 1.10 | 4.51 | 1787.55 | 0.40 | 260.6 |
| B+C | 1662.8 | 3.33 | 8 | 0.97 | 4.50 | 1769.05 | 0.39 | 260.3 |

The async copy is enqueued while the head is still running. Measuring only from selection entry would credit C for moving work across the transaction boundary. The first three columns below use the same 11 adjacent pairs in each trace and stop at the physical start of the next embedding. The remaining columns cover full interior windows. Positive savings mean a shorter observed Max-Plus path relative to A.

| Variant | Head start to embed µs | Head end to embed µs | Reduction end to embed µs | Kernels | Host submits | Blocking calls | Idle ms | Wall ms | Saved µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 2266.6 | 579.4 | — | 1397.42 | 273.17 | 44 | 5.747 | 25.710 | −111.1 |
| A | 2065.4 | 414.9 | 293.7 | 1398.42 | 274.17 | 44 | 5.672 | 25.599 | 0 |
| B | 1951.9 | 338.0 | 334.5 | 1398.42 | 273.17 | 44 | 5.683 | 25.718 | −119.2 |
| C | 2075.1 | 404.1 | 379.0 | 1395.42 | 271.17 | 43 | 5.624 | 25.638 | −39.9 |
| B+C | 2046.4 | 379.3 | 375.8 | 1395.42 | 270.17 | 43 | 5.578 | 25.623 | −24.0 |

A removed 129.8 µs of CPU work and 35.5 µs of DMA service against CPU. B shortened the measured head-to-embedding interval by 113.5 µs against A. On the full winning path B saved 105.5 µs across head, reduction, copy, CPU and embedding service and their fitted device delays, while other intervals grew by 224.7 µs. C eliminated one blocking copy and three kernels. Its matched handoff grew by 9.7 µs. B+C saved 19.1 µs on that handoff. These single-capture deltas include clock variation and changes elsewhere in the step. The ordinary repeated runs below govern promotion.

### Matched plain decision

Each cell at left is the mean of three plain runs in tok/s. The four right columns show paired savings against A in microseconds per generated token, calculated from decode durations. Rates were printed to two decimals by the CLI.

| Arm | 128 | 4K | 8K | 16K | Saved at 128 | At 4K | At 8K | At 16K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 41.30 | 34.55 | 26.47 | 24.89 | −134.0 | −157.2 | −133.6 | −176.3 |
| **A** | **41.53** | **34.74** | **26.56** | **25.00** | 0 | 0 | 0 | 0 |
| B | 41.58 | 34.73 | 26.55 | 24.99 | 28.8 | −5.4 | −21.9 | −10.1 |
| C | 41.51 | 34.80 | 26.54 | 25.00 | −9.2 | 55.5 | −29.1 | −5.7 |
| B+C | 41.54 | 34.75 | 26.56 | 25.01 | 7.6 | 15.4 | 0.1 | 21.5 |

**Keep A in the integrated candidate.** It beat the matched CPU control on all 12 paired durations, with one near-tie at 4K. B saved 7.4, 56.8 and 22.2 µs at 128 but lost ground on average at the three longer contexts. C improved all three 4K pairs and regressed on average at 128 and 8K. B+C's small positive means included reversals at every length. Its 8K pairs ranged from −137 to +256 µs. With no consistent end-to-end benefit over A, we retained B and C only on the trial branch. The main CLI accepts the original eight fusion bits.

### Sampling checks

* All 7,680 plain output IDs matched the frozen trajectories and the main graph baseline. The five 14-ID traces matched, with the same per-layer demand and zero graph updates. The independent graph checker passed another 1,920 reverse checks. The sampling viewer rendered all 205 capture and layer views in the Node smoke test.
* All five arms passed greedy continuation, cancellation at position 144, rollback, retry and reset. The first seeded invocation failed in the harness because the temperature flag separated the slot option from its value. After fixing the argument order, A and B+C matched each other and their own reset replay with temperature 0.7, top-p 0.9, top-k 20 and seed 911.
* Each GPU arm passed an additional 12,288-token wide gate. A, B, C and B+C measured 580.97, 581.64, 580.89 and 583.21 tok/s. All four emitted both reference IDs and committed EOS at position 12,291.
* The trial build passed 141 focused validation tests including block winner replay, packet embedding, invalid scores and scratch reuse. Independent review covered packet lifetime, transaction joins, fallback logits, EOS and cancellation boundaries.
* Connected trace register counts were 31 for the fused head, 28 for its final reduction and 16 for packet embedding. Grid occupancy ceilings were 100%, 1.39% and 2.78%. Separate Nsight Compute fixtures measured active-cycle occupancy of 93.84%, 58.61% and 16.29% respectively. The standalone checked reduction reached 66.35%. The head fixture used 8,216 rows. The connected timing uses the entire vocabulary.

Golden `evidence/wave13/sampling` includes the interactive handoffs, raw counter rows, timing breakdown, trajectories by digest and offline verification instructions.
