# Wave 6.1 critical path of connected prefill

This is the historical baseline. Follow [Wave 7](wave7.md) and [joint replay](joint-replay.md) for the shift to expert transfer delays, then [Wave 8](wave8.md#primary-nsight-profile-and-max-plus-reconstruction) for the integrated schedule and measured overlap.

[Execution](README.md) · [Reproduce](verification.md) · [Scaling](scaling.md) · [Python replay](../../scripts/q4_replay.py)

**Use 12,288 tokens for replay.** The full process took 63.31 seconds. The five-stream trace accounts for every bank and all twelve transactions. Keep the 16K input as a heavier pressure check. The largest contributions are grouped MoE, delays before device work begins and GDN. Raw DMA volume gives a misleading ranking on this schedule.

## Benchmark and controls

Qwen4-35B-A3B-NVFP4 on the RTX 5070, Windows WDDM, CUDA 13.2. Each process begins with empty session state. The code prompt is deterministic and includes chat framing. Each 1,024-position transaction visits all 40 layers. Each QSA layer processes sixteen 64-row slices per transaction. Late streaming uses 768 total expert slots and immutable host records. The pressure plan fixes 2,048 clean RAM-backed KV replicas (64 MiB payload, 92,633,652 planned device bytes including overhead). The resident plan keeps K/V on the GPU. Both use BF16 originals, reference attention and strict indexing. No overflow or resizing occurred.

| Unprofiled build and input | Process seconds | Prefill seconds | Prefill tok/s |
|---|---:|---:|---:|
| Wave 6 research, 4,096 GPU | 33.62 | 15.685 | 261.15 |
| Wave 6 research, 4,096 RAM async | 37.50 | 15.717 | 260.61 |
| Wave 6 research, 16,384 GPU | 83.52 | 64.333 | 254.67 |
| Wave 6 research, 16,384 RAM async | 86.96 / 83.14 | 69.863 / 63.069 | 234.51 / 259.78 |
| Integrated draft, 16,384 GPU | 75.59 | 58.843 | 278.44 |
| Integrated draft, 16,384 RAM async | 94.77 / 76.01 | 78.379 / 59.798 | 209.04 / 273.99 |

Process time includes startup and teardown. Prefill excludes tokenization and generation. Earlier controls use Engine 14e5f95619f1. Draft trials use f082cd0ce7d6 with research off. Some controls ran alongside CPU compilation or offline analysis. All four pressure trials completed in 76–95 s with identical traffic and output. Wall variation is larger than many projected gains. These controls do not establish a causal speedup. Run interleaved repetitions on a quiet machine before changing defaults.

Every 16K pressure turn had 1,095,534 sealed requests, 19,693 uncovered faults, 66,605 predictions of which 60,279 were used, 2,827,812,864 restored bytes, 2,849,194,304 total KV H2D and 1,679,851,832 KV D2H. These counters include decode. Both 4K and 16K inputs produced token 3793 and EOS. Under late streaming prefill sent 289,915,535,360 expert bytes, of which 255,089,927,136 were used. Avoiding the remaining 12.0% would require a decision before future routes are known. The 16K input including the exit line hashes to `8c89211a7810715c28ae4ea8ab3b058757b8b63ff16180fc02534731495c7b28`.

## Measurement and replay

The profiler runs the entire process and filters the wave3.prefill NVTX range offline. The direct CLI parent owns the GPU mutex and waits for exit. Input generation occurs outside profiling. No capture-range teardown or forced termination is needed. Nsight Systems 2026.2.1 reported dropped CUPTI records in the initial 16K exports at default, 100, 500 and 2,000 ms flush settings. The reader rejects these for whole-turn results. The 14-tile prefix of the 500 ms export is diagnostic only. The complete 12K run used a 2,000 ms flush interval. Verify every new export before interpreting it.

~~~text
owner thread → API issue → stream FIFO → event record ──────────┐
  │                     ↘ stream wait → next consumer           │
  ├─ bank issue → worker start → pack → H2D → drain → future ─┐ │
  ├─ host join ←───────────────────────────────────────────────┘ │
  └─ sync return ←──────────────────────────────────────────────┘
         ↓
   submit next operation → seal fence → host publication
~~~

GPU jobs inherit the innermost host range at CUDA correlation time. Match each bank issue, worker and future join by ordinal. Track event generations, stream waits, blocking APIs and last-use fences. Preserve observed same-direction copy order across streams when causal submission order permits it. Directional overlap uses the physical intervals. Worker launch delays, API tails and gaps between dependency release and device start are measured residuals. The Windows scheduler, driver queue and unmarked host work cannot be separated completely.

For each operation i compute **finish(i) = max(finish(predecessors)) + residual(i) + duration(i)**. Backtrack one winning chain. Replay the same graph with changed costs, allowing the winner to change at every join. Residuals make exact reconstruction within the trace a bookkeeping check. Compare against the CLI steady clock separately. Neither check validates a future schedule. A transfer outside all kernels can still have slack before a join. Never add wall, API, worker, GPU and chain columns.

## Measured 12,288-position critical path

With identical pressure and late streaming, a shorter source prefix gave a complete capture across 12 transactions and 480 bank joins. The CLI measured 46,395.466 ms of prefill in a 63.31 s process. NVTX and the chain measured 46,395.205 ms, within 0.262 ms. A separate ordinary draft took 44,821.921 ms versus 44,075.256 ms resident, 62.26 and 61.07 s including startup. The second pressure run completed in 60.81 s with 44,329.665 ms prefill. Both unprofiled RAM trials moved 1,713,995,776 bytes of payload across prefill and decode. The complete capture had 4.1% more prefill time than their midpoint. All four returned OK with a period and EOS (3793, 13). The original harness expected the 16K one-token answer. Its checks ran after process exit. The corrected per-length check passed on all archived records including the resident run.

| Family | Prefill GB | Active ms | Kernel intersection ms | Overlap | Active GB/s | Uncovered ms | Chain ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| KV including IDs and tables | 2.567 | 109.552 | 8.635 | 7.88% | 23.43 | 100.917 | 100.763 |
| Expert | 217.437 | 7,821.831 | 2,030.012 | 25.95% | 27.80 | 5,791.819 | 0 |

All KV intersection came from predictions. Host packing took 91.96 ms for KV and 13,060.57 ms for expert banks. Idle time was 9,616.21 ms, including 5,387.48 ms inside owner synchronizations, 2,219.01 ms in launches, 837.30 ms in other APIs and 1,172.42 ms between calls. An independent interval sweep reproduced the same idle total. Matched kernel durations changed by +0.35% for KV (81 overlapping jobs) and +0.29% for experts (153,308). These associations have limited causal value, especially for sparse KV overlap.

### Device and host dependencies

The replay follows embedding and PLE submission, hyper-connection reads, the recurrent or full attention substep, routing and shared and grouped experts, then final projection, status, seal and publication. Current-bank readiness gates the MoE join. Next-bank staging can coincide with current computation. ID return gates host lookup. Prediction runs ahead of exact demand and ready events precede use. The [dependency diagram](README.md#expert-and-kv-ownership) describes these leases.

| Component | Device work ms | One chain ms |
|---|---:|---:|
| Routed and shared MoE including router | 14,619.55 | 14,617.40 |
| Non-KV/expert release gaps | — | 13,928.32 |
| GDN | 9,274.15 | 9,274.15 |
| Hyper-connection reads and joins | 2,710.64 | 2,710.64 |
| Resets | 1,384.50 | 1,384.14 |
| QKV and output projections | 1,517.06 | 1,517.06 |
| Selected attention | 1,076.45 | 1,076.45 |
| Index projection and preparation | 93.42 | 93.42 |
| Scoring | 86.32 | 86.32 |
| Stable Top-K | 25.54 | 25.54 |
| Append | 81.10 | 81.10 |
| KV and expert DMA release gaps | — | 300.25 |
| KV DMA | 109.55 | 100.76 |
| Expert DMA | 7,821.83 | 0 |
| CPU, submission and synchronization tails | — | 519.66 |
| Embedding, PLE, logits and remaining copies | 680.93 | 679.99 |
| **Elapsed** | | **46,395.20** |

The owner spent 7.705 s in launch calls, 33.477 s inside synchronization and 2.516 s in other CUDA APIs. Its bank joins occupied 364 ms. The worker spent 4.331 s in sync APIs. Host lookup took 174.19 ms, KV prediction 400.15 ms and demand service 75.45 ms inclusive of nested work. Host publication occupied 38.70 ms. Packing overlaps these ranges. GPU idle counts time outside all observed CUDA jobs. The much larger release-gap term also includes time when a different stream was active.

Six event waits referenced generations outside the measured window. The replay treated them as ready. For 480 early synchronous API returns it retained host timing without a false device join. Eleven same-direction transfers arrived out of submission order. Their observed timing remains, with no inferred backward edge. CPU timing includes any OS preemption. The interval sweep counts decoder kernels as useful compute, excluding copies and memsets. The KV subtotal excludes four status bytes per transaction, tracked with other transfers.

| Transfer | Exact bytes | Active ms | Kernel intersection ms | Active GB/s |
|---|---:|---:|---:|---:|
| Predicted pages H2D | 981,172,224 | 48.945 | 8.635 | 20.05 |
| Demand pages H2D | 313,982,976 | 14.695 | 0 | 21.37 |
| Descriptors H2D | 11,857,920 | 1.938 | 0 | 6.12 |
| Selected IDs D2H | 1,008,107,520 | 35.048 | 0 | 28.76 |
| Sealed pages D2H | 251,658,240 | 8.926 | 0 | 28.19 |
| Expert banks H2D | 217,436,651,520 | 7,821.831 | 2,030.012 | 27.80 |

Only 13.57% of page restoration time intersected kernels. Uncovered transfer time means active transfer duration minus kernel intersection. A chain contribution counts time on one longest path. Exposed latency below is the reduction after removing a cost and recomputing all joins. For example, the expert worker moved 217 GB but finished early enough that another dependency won the critical joins.

### Counterfactual ranking

All rows are projections on the observed schedule. Do not sum them. Actual bandwidth depends on transfer length, direction and contention.

| Rank | Change | Saved ms | Replay assumption |
|---:|---|---:|---|
| 1 | Perfect transfer scheduling at recorded releases | 234.52 | Remove post-release DMA gaps. Keep CPU staging, copy durations, precedence and observed lane order |
| 2 | Eliminate KV transfers | 97.35 | Zero page, ID, persistence and descriptor DMA durations |
| 3 | Tensor Core indexing | 56.69 | Optimistic 3× score only, based on the 16K × 64 isolated ratio. Retain strict selection cost and ignore conversion overhead |
| 4 | Double PCIe bandwidth | 38.47 | Halve KV and expert durations beyond 1 µs per copy |
| 5 | Halve KV traffic | 36.98 | Same setup floor, halve only KV variable service, same number of submissions |
| 6 | Eliminate expert DMA | 0 | Keep observed launch gaps, host packing and ordering |

**Research priorities.** First investigate owner submission and the wait between dependency release and kernel start. Removing all non-KV/expert device gaps would save 11.579 s in replay. This extreme upper sensitivity includes unavoidable driver and contention costs. Next target grouped MoE and recurrent kernels, keeping exact ordering. For longer histories measure shared gather packing and descriptor traffic before changing replacement strategy. A 14-tile diagnostic prefix of the 16K input gave 25.28% expert overlap, 7.15% KV overlap and the same six-way ranking.

The result for expert copies is highly conditional. If every compute-start residual coinciding with expert traffic also disappeared when eliminating expert DMA, replay would save 2.389 s. This sensitivity assigns contention by assumption. Only a controlled schedule change could establish how much is recoverable. No automatic Tensor Core or streaming crossover follows.

### DMA interference controls

The connected comparison groups kernels by layer, role, demangled kernel, grid and block. Compare median times for overlap with only one DMA family against no overlap with either, requiring at least three exposed and five control samples. Weight by exposed count. This is observational. Long kernels have more opportunity to intersect DMA, and geometry cannot control for all input differences.

A separate CUDA-event experiment shuffled four graph variants in 25 paired trials after three warmups. Each branch runs 128 identical sweeps of four million FP32 elements. Time ends before joining the copy branch. Each loaded variant issues at least 192 MiB on a second stream. This measures interference including graph scheduling. It does not isolate a decoder kernel or guarantee simultaneous hardware activity.

| Concurrent copy size | Median compute ms | Median paired change | Interquartile change |
|---|---:|---:|---:|
| None | 3.636 | — | — |
| 32 KiB page H2D | 4.845 | +31.91% | +18.06 to +48.90% |
| 525,056-byte ID D2H | 3.630 | −0.42% | −8.00 to −0.01% |
| 14,156,032-byte expert H2D | 3.635 | −0.06% | −7.87 to +6.84% |

Use Golden scripts/q4_wave61_contention.cu with nvcc -O3 -arch=sm_120 -std=c++17 and run under the GPU lease. Negative changes near zero do not establish acceleration. The sensitivity of the page-sized sweep supports retaining coalescing and measuring contention directly.
