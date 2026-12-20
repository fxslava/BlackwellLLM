# Wave 10 · Expert memory and delivery

**Frozen experimental result.** For a 12 GB RTX 5070 with enough free host memory, use the 1,024-slot grouped LRU plan as the validation starting point. In three fresh processes it reached **28.13, 24.93, 19.64 and 18.61 tokens/s** at 128, 4,096, 8,192 and 16,384 prompt positions. These are connected, unprofiled runs with turn diagnostics. **No plain-mode run completed.** The transfer query is a promising separate opt-in. It reached 29.04 tokens/s at 128 in two runs. Keep it off in the reference configuration until the comparison is complete.

Both repositories use the local branch `experimental/wave10-expert-delivery`. The starting pair was Engine f51fb9e615fc687b903f8dc6ad79a36de74de4c0 and Golden 02101707aa85c9c403b369eb392bbdd206eadef9. The source freeze is Engine 10a2ff4. No default was promoted. The Golden companion directory `evidence/wave10` contains tables.md, summary.json, all ten portable profiles and the reproduction guide. See [continuation](wave10-handoff.md) for exact commands and unfilled cells.

## Connected results

Single user, batch one, native BF16, deterministic generation on the local Qwen4-35B-A3B-NVFP4 snapshot. RTX 5070 12 GB, Ryzen 5 7500F, 64 GiB, Windows WDDM, CUDA 13.2, MSVC 14.43.34808. Each grid process generated 128 IDs after each of four fixed code prompts, resetting between turns, at capacity 16,544. Rate is 128,000 divided by median decode ms. N counts independent processes. Two-run entries are **preliminary**. All grid timings include the CLI diagnostics and the final ID dump. Use a single column for like-context comparisons.

| Arm and difference | N | 128 | 4K | 8K | 16K |
|---|---:|---:|---:|---:|---:|
| base · staged wide, 768 total | 2 | 12.62 | 11.89 | 10.21 | 10.56 |
| p0 · pin the full bank | 2 | 16.29 | 15.23 | 13.07 | 12.53 |
| p1 · add early issue | 2 | 15.44 | 14.52 | 12.49 | 11.94 |
| p2 · reclaim both banks | 3 | 17.75 | 16.72 | 14.20 | 13.51 |
| p3 · p2 with individual status reuse | 3 | 18.10 | 16.63 | 14.06 | 13.25 |
| large · p3 at 1,024 | 2 | 17.76 | 17.42 | 14.88 | 14.22 |
| group · p2 with grouped execution and its own clear contract | 3 | 26.14 | 23.74 | 18.95 | 17.87 |
| group1024 · group at 1,024 | 3 | 27.07 | 24.52 | 19.49 | 18.45 |
| lru · group1024 with protection 0 | 3 | 28.13 | 24.93 | 19.64 | 18.61 |
| Same-build LRU control for query | 2 | 28.15 | 24.43 | 19.12 | 18.17 |
| query · LRU with one transfer query per nonempty burst | 2 | 29.04 | 25.58 | 19.97 | 19.01 |

**Ranking by observed 128-position latency.** Grouping on p2 saved about 18.1 ms/step and was the strongest completed comparison. Pinning alone saved about 17.9 ms in the two-run controls. Recovering the streaming banks saved about 8.4 ms relative to early issue. Increasing grouped capacity saved 1.3 ms and switching it to LRU saved another 1.4 ms. The query saved about 1.1 ms on its matched build. Reusing the individual resets saved around 1.1 ms at 128 and slightly regressed at the three longer prompts. Early scheduling alone cost about 3.4 ms even as it reduced issue latency. These are conditional differences across distinct configurations. They cannot be added to predict a new schedule.

The short-context staged result corresponds to the Wave 9 wide plan. Wave 9 plain wide was 13.19 tokens/s. Its 16.38 tokens/s fast plan used a different width, slot count and KV placement. The new staged control is the appropriate reference here. The first round coincided in part with offline processing and low-priority builds. GPU work was serialized and fresh processes released allocations. The staggered implementation meant the earliest controls used c17b9fc, grouped controls used a8eccb8, and the query comparison used the final executable with both switch settings. The two query pairs matched executable hash and misses at all four lengths. The off control varied from 18.58 to 17.78 tokens/s at 16K. No small effect here establishes a universal advantage.

| Grid, median of measured turns | ITL p50 / p95 ms | TTFT ms | Turn s | Hits | Expert MB/step |
|---|---:|---:|---:|---:|---:|
| Staged 128, preliminary | 78.89 / 85.84 | 1,543 | 11.69 | 20.50% | 450.17 |
| LRU 128 | 34.84 / 41.55 | 689 | 5.24 | 67.59% | 183.52 |
| LRU 4K | 39.73 / 47.29 | 7,099 | 12.25 | 63.34% | 207.58 |
| LRU 8K | 50.12 / 58.66 | 14,407 | 20.92 | 61.75% | 216.58 |
| LRU 16K | 52.99 / 61.12 | 29,190 | 36.06 | 64.69% | 199.91 |
| Staged 16K, preliminary | 93.76 / 101.82 | 34,785 | 46.91 | 18.71% | 460.31 |

Inter-token percentiles summarize intervals between visible callbacks within each turn. TTFT ends at first selection. Turn includes prefill and decode, excluding startup. At 128 positions the staged and LRU median expert initialization times were 11.06 and 10.24 seconds. Process-ready time was 15.45 and 14.56 seconds. Maximum initialization working set was 17.19 and 17.20 GiB. Maximum lifetime process working set was 17.51 and 17.53 GiB, with 24.67 and 25.10 GiB peak commit. The minimum reported available physical memory before LRU expert construction was 47.11 GiB. Board samples include the desktop. Page locking replaces the physical backing and greatly increases the nonpageable portion even though process working sets look similar.

## Prefill and correctness

| 12,288 positions at width 1,024 | N | Median tokens/s | Change vs 541.56 |
|---|---:|---:|---:|
| Staged | 3 | 541.08 | −0.09% |
| Group 768 | 3 | 561.94 | +3.76% |
| Group 1024 | 3 | 562.94 | +3.95% |
| LRU | 3 | 561.25 | +3.64% |
| Query, preliminary | 2 | 564.18 | +4.18% |

All 14 gate runs matched the frozen input hash, physical workload, stream bytes (217,436,651,520), useful bytes (190,526,034,688), KV counters, output IDs [3793, 13], EOS and position 12,291. Grouped 1,024 and LRU use extra VRAM relative to the 768-slot reference. The 768 grouped comparison retains the original slot count. The improvement includes direct streamed loading. These trials do not isolate the effect of individual decode flags on prefill.

- **Output checks.** All 108 turns across 25 grid and two paired control processes matched the four Wave 9 output hashes. Each generated 128 IDs. This is trajectory equivalence for one code corpus. The upstream parity question and inherited 5/7 answer gate remain open. No quality threshold, model, quantization or attention backend changed.
- **Regression checks.** The final query-capable Release build passed 125 focused tests across 38 suites. Earlier builds passed 122 and 124. The drafts-off build before the query change passed 22 applicable tests. Sixteen offline Python tests passed. The suites overlap. Full unfiltered validation and a post-query drafts-off run are outside the collected evidence.
- **Recovery.** Low pinned, host and device allowances were rejected. A valid plan opened without fallback. Base, group, group1024, LRU and the separate query build all reproduced the sequence of committed positions 136, 144, 269 twice, including continuation, cancellation at the third callback, rollback to 144, retry and reset. The tests cover poisoned scratch, status propagation, noncontiguous slots, two rank permutations and faults after upload, consumption and before publication. Query failures from the driver were not injected. See [review findings](wave10-review.md).
- **Measurement boundary.** Only accepted pre-freeze evidence enters the tables. One original P2 profile coincided with CPU builds and took 116.70 ms/step. Its summary is retained in noisy-p2.json. The replacement uses the same workload and 61.32 ms/step. The other short profiles span incremental builds. The earliest P0 capture lacks a separate lookup range. No WDDM packet trace was obtained. No speculative decoding was implemented.

## What changed

### P0 · One backing store

The [planner](../../src/core/inference_config.cpp) keeps the 96 MiB pin default and the staged option. The direct plan requires replicated GPU experts. If admission fails it rejects the request. An operator can explicitly choose staged storage. There is no second pageable bank behind the direct plan.

1. [TextWeights](../../src/core/q4_weights.cpp) loads dense parameters through a temporary 16 MiB upload arena. That arena is gone before session construction. For the routed experts the checkpoint field offsets are known. The [field reader](../../src/core/q4_record.h) validates the twelve extents before writing each final record. It reads three packed planes, three block-scale planes and six FP32 scalars at their final offsets. The I/O stream and Windows file cache may buffer reads during load. No application-owned second full record or per-miss file read is needed.
2. [ExpertCache](../../src/core/moe_storage.cpp) allocates 40 CUDA host pools of 256 contiguous records. Each record is 1,769,496 bytes plus eight bytes of padding initialized once. The stride of 1,769,504 is divisible by 16. The owner checks CUDA host memory type, exact address and alignment for all 10,240 pointers. [Batch](../../src/core/q4_offload.h) copies six launch scalars once per expert, 245,760 ordinary host bytes in total. Record leases retain the owning layer.
3. The old miss path copies a record from a pageable replica into a pinned ring before H2D. In direct mode a miss enqueues cudaMemcpyAsync from the checked authoritative pointer to the final slot. The pointer remains stable through transfer completion. There is no expert payload clear, intermediate memcpy, reformatting, registration or allocation on that path. The wide streaming producer also transfers contiguous record ranges directly. It still uses a worker per layer and prefill has its own counters.
4. The device holds read-only replicas. Eviction invalidates tags and waits on the slot's last reader before overwrite. There are no expert saves. Published tags change only after a covering event or joined group reader. On a recoverable interruption, drain, invalidate both maps and retry cold. A failed drain prevents reuse. Destruction joins workers and outstanding uses before freeing the pool. Tests exercise recoverable failures with a usable CUDA context.
5. The 64-byte route D2H still uses a synchronous host struct. Ungrouped issue copies a 32-byte host permutation back to the device. Both may incur driver staging for metadata. Grouping passes the permutation as kernel parameters. Status uses a preallocated pinned readback. KV, PLE, dense loading and logits traffic are separate from expert payloads. Pinned source kind alone cannot distinguish the old ring from the new backing. The allocation checks, ordered NVTX markers, per-transfer CUPTI source and destination kinds and stride-based byte reconciliation establish the distinction.

At 16,544 capacity, the pin ledger in bytes is as follows. The RAM and pin limits account for the same physical records. They should not be added together.

| Allocation | Staged | Direct |
|---|---:|---:|
| Expert ring or authoritative layers | 28,312,064 | 18,119,720,960 |
| KV | 30,235,556 | 30,235,556 |
| PLE workspace | 2,097,152 | 2,097,152 |
| Other, status | 224 | 224 |
| Requested, committed, current and peak after admission | 60,644,996 | 18,152,053,892 |
| Configured budget | 100,663,296 | 18,253,611,008 |

The session checks allocated capacities against the plan. Peak payload is the larger of the temporary load-only arena and the steady sum. This is a fixed-plan accounting proof. CUDA allocator granularity, file cache and WDDM charges require the additional process measurements. Admission limits RAM to the smaller of physical and commit availability less 8 GiB, the explicit RAM cap and 64 GiB. It also checks aggregate Windows commit including GPU mappings, reserving 2 GiB and bounding it by the RAM setting. Before each layer allocation the host must still have the remaining payload plus 8 GiB available. Allocation errors unwind the existing owners. No check can exclude an external consumer arriving immediately afterward.

### P1 · Exact Top-8 demand

The CPU owns the inverse map and replacement metadata. The [single-row FFN](../../src/core/q4_forward.h) downloads IDs and scores together after router Top-8, validates them, preserves the original ranks and visits experts by increasing ID. Early mode reserves all hits before selecting any victims. It queues every eligible upload on the nonblocking transfer stream before submitting shared projections. Compute waits on input readiness and on the corresponding generation's upload or last-use event. Individual readers can start as their dependencies clear. The grouped alternative accepts a single join across all eight records to reduce launch and synchronization work.

| Mean interval, µs | Staged | Pinned | Early | Reclaimed | Group 768 | Group 1024 LRU |
|---|---:|---:|---:|---:|---:|---:|
| Top-8 ready → first physical DMA | 346.01 | 216.92 | 259.06 | 319.74 | 171.14 | 153.31 |
| Host-visible → first submit | 223.68 | 107.47 | 9.92 | 12.59 | 13.31 | 11.19 |
| First submit → physical start | 84.53 | 73.74 | 214.19 | 273.86 | 122.11 | 109.61 |
| Within-layer inter-upload gap | 143.06 | 22.15 | 0.42 | 0.44 | 0.42 | 0.42 |

The Wave 9 layer-zero 390.06 µs from visibility to DMA was 145.47 µs of staging, 69.30 µs for the rank copy API, 21.59 µs for shared submission, 43.24 µs of other issue work and 110.46 µs after first submission. The new staged layer-zero mean was 330.74 µs, with 132.66, 54.16, 20.11, 34.45 and 89.36 µs in the same categories. Across Wave 9 layers, 71.67 µs of each 138.25 µs gap coincided with staging before the following submission. The P0 and P1 controls separate host copying from submission order. A shorter submission interval alone did not guarantee an earlier physical start.

For grouped LRU the projection end to Top-8 interval was 4.27 µs. Another 26.70 µs preceded the route transfer, which took 0.62 µs, then 5.25 µs elapsed before host visibility. Lookup averaged 0.23 µs per rank and victim search 3.28 µs per miss. The first upload started 153.31 µs after Top-8. Completion to grouped reader entry averaged 186.24 µs across misses. This includes other records and shared setup. The consumer timestamp is kernel start. The exact first load instruction is unobserved. The gap after submit includes API service, reader protection, queuing, scheduling and profiler effects. WDDM packets were unavailable.

Keeping CPU ownership removed the rank transfer with grouping and left one route visibility boundary. A GPU table would still have to communicate miss addresses and order to the host issuer for this DMA path. Even eliminating the entire measured Top-8-to-visible interval at every layer would only cover about 1.30 ms of service per token before considering alternate dependencies. There is no measured GPU-owner speedup. Current expert IDs depend on the current mixer and router. Work before that point can only predict a route.

### P2 · Bank reuse and prediction

The fixed pool has slot and inverse maps, preallocated event generations and a reserved bitset. With 768 total slots the two 256-record prefill banks leave 256 persistent demand tags. Reclaim joins both bank readers, exposes those addresses as empty demand slots and retains the lower tags. Restoration waits on occupied tail readers, invalidates the tail and gives it back to the streaming producer. No other records move. The 1,024-slot setting adds 452,993,024 device bytes. It was admitted with the existing reserve. No resize or allocator call occurs in fixed demand dispatch. This claim excludes other subsystems and dynamic budgets.

| 128 connected steps, 40,960 demands | Misses | H2D MB/step |
|---|---:|---:|
| Original staged or direct | 32,564 | 450.17 |
| Early, 256 persistent | 32,320 | 446.80 |
| Reclaimed 768 | 18,218 | 251.85 |
| Reclaimed 1024 | 15,578 | 215.35 |
| Reclaimed 1024, LRU | 13,275 | 183.52 |

Protecting all eight ranks before victim selection accounts for the first 244 fewer misses. The independent replay exactly reproduced the three early-policy counts and the 1,024-slot LRU result. LRU uses the existing protection depth zero setting. Hard leases and generation fences remain active. At 256 slots pure LRU missed every time in the simulation. The result depends on the working set. Unprotected frequency alone produced 16,386 misses at 1,024, worse than protected frequency.

A separate offline prefetch experiment used only prior steps. Optimistic shadow storage never displaced demand entries. With 1,024 protected slots, repeating the last route proposed 6,822 absent records, used 1,284 and wasted 76.56 MB per step. The historical top eight proposed four and used one. At 1,024 LRU the previous route was already resident. The frequent predictor used 855 of 12,193 proposals and would waste 156.74 MB per step for 6.44% miss coverage even before deadlines. No speculative transfers were enabled. These are replayed predictions.

### P3 · Grouped issue and remaining work

The [clear audit](wave10-clears.md) proves the 56 status words are already covered by a contiguous provisional clear synchronized with compute. Reuse removes 2,240 tiny resets per token. This saves 8,960 bytes while the remaining clears still cover 33,068,808 bytes. Reuse alone retains accumulator initialization and provisional writes. The grouped specialization has a different proof. The six [bank kernels](../../src/kernels/q4_bank.inl) write every live element for eight leased single rows. Invalid inputs set sticky status and supply initialized substitutes. The ordered scatter starts at positive zero and retains each BF16 product and accumulation boundary in sorted expert order. A fenced status clear, the final row initialization and two other per-step clears remain. See the [independent review](wave10-review.md) for scratch sizing, failure paths and arithmetic.

| Mean per profiled step | Base | P0 | Early | Reclaimed | Reuse | Group 768 | Group 1024 LRU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wall ms | 93.67 | 68.29 | 73.02 | 61.32 | 59.09 | 42.57 | 40.06 |
| No process GPU work ms | 54.73 | 29.99 | 34.38 | 31.51 | 30.17 | 19.32 | 17.79 |
| Physical expert H2D ms | 18.19 | 17.71 | 17.21 | 8.21 | 8.15 | 8.22 | 7.19 |
| Kernel launches | 5,465.5 | 5,465.5 | 5,465.5 | 5,465.5 | 5,465.5 | 1,865.5 | 1,865.5 |
| Clears | 2,362 | 2,362 | 2,362 | 2,362 | 122 | 82 | 82 |

At identical early-window 768-slot demand, grouping removed 3,600 launches per step. The kernel census loses 960 each of check_scales, gemm_native and quantize plus 320 each of decode_rows, product and scatter. It gains 80 bank projections, 80 bank quantizations, 40 scale decodes and 40 ordered scatters. The eight readers share one status join which covers incoming records. Separate upload-event synchronizations and the rank H2D disappear. Blocking calls fell from 173 per staged step to 93. Total blocking API time rose from 24.71 to 29.82 ms in the LRU profile because the remaining joins cover more outstanding work. It overlaps the GPU timeline. The old demand wait counter alone undercounts this path. Launch API time fell from 23.04 to 6.00 ms. No owner CUDA allocation or lifecycle calls appeared in any accepted decode window.

The implementation allows independent issue. The physical result was almost serial. In the 768 grouped capture all 453 layers with a miss finished submitting shared kernels before the first physical DMA. In 452 the GPU ran those kernels after the last upload. The remaining one ran them before it. Shared kernel service totaled 0.72 ms/step. No profile showed simultaneous shared and expert-copy activity. Individually issued P0 routed kernels overlapped 0.70 ms of uploads per step. The early queue reduced this to 0.02 ms. Grouped readers require all eight records and give up within-layer resident overlap. The much lower issue and join cost won the connected comparison.

The new staged trace spent 29.16 ms in CPU staging per step, including 16.98 ms with no process device activity. There were 472.16 MB per step both in host staging and on the link. P0 kept exactly those H2D bytes and removed all staging. Grouped LRU issued 195.38 MB/step in the early window, with no staging or victim saves. The active link moved from 25.96 to 27.17 GB/s, or 82.4% to 86.2% of the PCIe 4 ×16 coding limit of 31.51 GB/s. The prior isolated result at this size was 27.92 GB/s. Whole-window throughput was 5.04 and 4.88 GB/s. Less demand and bursty synchronization explain why the latter number did not rise. The 183.52 MB/step full-run LRU traffic implies a 5.82 ms link-only floor before packet overhead. Application throughput also depends on the rest of the critical path.

### P3 · Testing delayed submission

The 768-slot grouped trace showed an average 122.11 µs between first API entry and first physical copy. A research probe placed one cudaStreamQuery after the last eligible upload and before shared setup. The gap fell to 39.67 µs in that probe. This motivated a separate grouped LRU arm with the switch enabled. The query accepts success or cudaErrorNotReady and routes real errors through existing rollback. There is no polling, new wait or relaxation of any dependency. The driver need not respond identically on other systems.

Default Nsight runtime tracing omitted the query call. An explicit NVTX range around it in the instrumented build proved placement after all copies were queued and before shared submission in 431 of 431 miss layers, with zero queries in the 49 all-hit layers. It averaged 5.36 µs, p95 9.82 µs. At 1,024 LRU the physical bytes and hit fraction were unchanged.

| Profile interval | Query off | Query on |
|---|---:|---:|
| Host visibility → first submission, µs | 11.19 | 11.03 |
| First submission → physical DMA start, µs | 109.61 | 37.33 |
| Top-8 ready → first physical DMA, µs | 153.31 | 81.73 |
| Copy API per miss, µs | 2.81 | 2.76 |
| Physical copy per miss, µs | 65.14 | 66.07 |
| Completion → consumer per miss, µs | 186.24 | 187.49 |
| Top-8 ready → first read, µs | 519.36 | 450.65 |
| No process device activity, ms/step | 17.79 | 15.78 |
| Profiled wall, ms/step | 40.06 | 38.19 |

The count of layers finishing shared submission before physical DMA began fell from 431 to eight. Shared service still did not overlap. The physical difference is consistent with earlier issue. It does not establish a specific driver batching mechanism. The full grid and same-binary control determine whether this change helps ordinary generation.

## What the critical path can establish

The profiler captures cover 12 interior forwards each. Independent reverse recurrence agreed to the nanosecond for 3,840 original checks over 3,635,969 nodes, then 840 checks for an alternate release model. The largest absolute deviation from a matching visible-token interval was 0.119 ms. Keep these profiles separate from ordinary rates. Clock reconciliation checks extraction. Profiler overhead and completeness of the dependency hypothesis remain separate questions.

| Modeled saving in ms per profiled step | Base | P0 | Early | Reclaimed | Reuse | Group 768 | Group 1024 LRU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero DMA service, fixed releases | 2.14 | 3.63 | 14.46 | 4.19 | 4.21 | 0.00 | 0.00 |
| Zero DMA, host batch proxy | 0.97 | 0.34 | 2.70 | 0.49 | 0.90 | 0.00 | 0.00 |
| Zero DMA, observed order | 2.64 | 3.69 | 16.77 | 7.01 | 7.36 | 8.22 | 7.19 |
| Twice GPU expert speed, fixed | 3.20 | 4.06 | 4.07 | 4.03 | 4.05 | 1.24 | 1.24 |
| Eliminate host gaps, fixed | 0.61 | 0.39 | 0.49 | 0.68 | 0.71 | 0.99 | 0.80 |

A fixed release retains the measured delay from the latest modeled predecessor to device execution. In grouped LRU the winning chain contains 22.94 ms of such non-expert-copy delays, which include time concurrent with DMA. Keeping them fixed masks a faster upload. The observed-order experiment conditions each qualifying device start on the same layer's last DMA completion and keeps the remaining delay. It adds 431 edges to grouped LRU, changes no observed timestamp and produces 7.19 ms of DMA sensitivity. Doubling link speed saves 0.02 or 3.56 ms under those respective hypotheses. Full residency saves 0.31 or 10.53 ms, implying 25.16 or 33.86 tokens/s on the instrumented schedule. These sensitivity tests do not establish achievable rates or bounds. The entire expert set alone exceeds the board capacity.

With the query on, the corresponding fixed and observed-order DMA projections are 0 and 7.27 ms. Full residency saves 0.30 and 7.93 ms, implying 26.40 and 33.05 tokens/s on this trace.

A practical ranking must also use the ordinary ablations. The 768-slot grouped change cuts much more time than doubling just the routed device arithmetic in the replay. It removes host submissions, clears, intermediate kernels and joins together. Eliminating the 16.39 ms projected device start penalty in grouped LRU would require changing unobserved scheduling behavior too. No single CUDA optimization is credited with that figure.

## Remaining choices

- **Batched copies.** Exact demand already queues distinct destinations before consumption. Inter-transfer gaps average 0.42 µs and active bandwidth is close to the isolated result. A batch API might reduce host bookkeeping, but does not combine discontiguous destinations into a single payload. The remaining copy-call service is small alongside release delays. Retain the event-based queue.
- **Hybrid execution.** The current CPU-first and dynamic plans use exclusive placement and serial prefill. The [resolver](../../src/core/inference_config.cpp) requires replicated GPU placement for streamed wide prefill. Wave 9 measured about 324 µs per CPU expert, about 53 ms per steady token on the two hybrid controls and a crossover near one miss for the previous replicated path. That crossover belongs to the old dispatch. Grouped execution changes it. Four teams with two ranks each would spend about 25.9 ms per token in arithmetic alone under an equal split, before joins and other layers. An after-wide transition requires a new ownership and worker protocol. No connected hybrid-after-wide timing or claimed speedup is inferred from those controls.
- **Graphs.** Six grouped launches per layer remain, with changing record addresses, scalar parameters and ranks. The [prior graph experiment](cuda-graphs.md) measured patch and launch overhead for changing descriptors. Revisit static subregions only with a patch-inclusive comparison. Capturing the whole layer would cross the data-dependent route, host DMA submission, error publication and cancellation. The current trace offers stronger evidence for investigating the interval between ready data and device issue. GDN and attention remain unchanged.
