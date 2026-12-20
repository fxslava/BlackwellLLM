# Performance, memory and research decisions

[Architecture](README.md) · [12K critical path](wave8.md#primary-nsight-profile-and-max-plus-reconstruction) · [Verification](verification.md)

All rates below are measured on the RTX 5070 12 GB, Ryzen 5 7500F, Windows WDDM and CUDA 13.2. GB uses powers of ten. MiB uses powers of two. Compare paths **within** a row. Earlier studies used different binary revisions, histories, width limits, cache warmth and instrumentation. TTFT excludes loading and formatting. Prefill counts newly ingested positions. Visible decode rate includes EOS processing in time only.

## Connected evidence

| Study and workload | Measured comparison | Decision |
|---|---|---|
| Wave 3, 4,096 code, chunk 512 | Scalar QSA 14.654 tok/s, grouped pointer 15.417, intra 15.323. Pointer saved 13.845 s TTFT | Group projections and page descriptors. An isolated attention win did not establish the best decoder path |
| Wave 4, integrated CLI, 123 positions | Width 8 to 123 raised 24.75 to 107.50 tok/s and reduced uploads from 24.69 to 8.28 GB | Group routes over a physical tile and keep serial available |
| Wave 4, internal sweep, width 128 then 1,024 | Demand 83.29 then 235.58 tok/s, late 75.96 then 268.31, eager 75.87 then 206.70 | Stream only by explicit request. Wider tiles amortize full-bank traffic |
| Wave 5, 52-token prompt, 12 generated | Median decode 16.07 tok/s unified GPU, 16.43 RAM sync, 15.18 RAM async, 15.80 combined with tensor | Fewer demand faults alone cannot justify prediction. Tensor changed output |
| Wave 5.5, identical-input attention and connected generation | Three independent seeds and pooled real inputs met numerical limits. Both paths missed two of four exact answers | Allow explicit tensor attention. Preserve exact selector and ordered default |
| Wave 6, 4,096 code, eight fixed pages, async | 137.12 to 166.06 tok/s. Payload fell from 89.68 to 35.86 GB at identical ranks | Reuse the rank buffer for bounded shared overflow. 20,480 shared and 10,260 direct queries |
| Wave 6, 16,384 code, 2,048 fixed pages, sync demand | 194.10 to 232.84 tok/s with identical ranks and 2.621 GB restored in each run | Keep exact radix and coalescing. The comparison combines changes |
| Wave 6, 8,192 code, 128 initial pages, dynamic async | Reference 232.00, explicit tensor 236.14 tok/s. Seven pool changes, no failed resizes, trajectories diverged | Preserve explicit overrides and measure on the actual plan |

Wave 3 code and Wave 6 screens are individual runs. The 123-position comparison uses three rounds. Wave 5 short rates use two resets after warmup. Wave 6.1 adds repeated late-streaming controls in the [profile report](critical-path.md).

### Optimization history at 12,288 positions

All three stages below use the same natural code input, 1,024-row wide prefill, fixed 768 slots, late replicated experts, ordered BF16 execution, reference attention and a 64 MiB asynchronous KV payload pool. Ordinary prefill timings exclude loading. Overlap and idle time come from separate Nsight Systems profiles. They are descriptive and must not be subtracted from the ordinary timings.

| Stage | Ordinary prefill | Tokens/s | Expert DMA overlap | GPU idle | Main change |
|---|---:|---:|---:|---:|---|
| [Wave 6.1 control](critical-path.md) | 45.176 s | 272.00 | 25.95% | 9.616 s | Exact selector and coalesced page movement |
| [Wave 7](wave7.md) | 29.400 s | 417.96 | 36.72% | 6.974 s | Ordered projections, grouped banks, state carry and bounded clears |
| [Wave 8](wave8.md) | 22.661 s | **542.25** | 67.99% | 2.453 s | Router wait, causal PLE slices and owner workspace reuse |

The first row is the interleaved Wave 7 control. Wave 7 reports the median of two candidate times and Wave 8 the median of three. Wave 8 measured 520.86–547.89 tokens/s. Its separate Wave 7 control took 31.123 s. The [develop check](verification.md) uses fresh binaries. Do not extrapolate this speedup to the long histories below.

The expert payload stayed at 217.437 GB. Faster projections exposed waits for the next bank, so the first compute improvements reduced overlap. On this Windows host, blocking router reads also stalled the independent pinned upload API. [Moving the wait outside the readback](dma-submission.md) helped restore overlap. The [current replay](wave8.md#counterfactuals-on-the-new-trace) puts more compute back on the critical path. No inference mode selects graph replay, triple staging or Tensor Core expert arithmetic.

## Measured history growth

One preserved session used strict arithmetic, 320 demand replicas, width 1,024, 16,384 clean pages, sync RAM and group tracing. Each turn appended distinct code or prose and consumed one generated token. These are incremental turns. The 13-turn audit reproduced 66,557,984 requests, 9,395,386 faults and 307,868,008,448 bytes of restored payload. The last completed position was 196,608. Sustained generation remains a separate [4,096-output-token Wave 5 result](../wave5/LONG_GENERATION_RESULTS.md).

| End position | Prompt positions this turn | Prefill tok/s | Restored GB | Peak process private GB |
|---:|---:|---:|---:|---:|
| 4,096 | 4,095 | 219.45 | 0.080 | 27.34 |
| 16,384 | 12,287 | 221.75 | 0.245 | 27.59 |
| 32,768 | 16,383 | 181.60 | 2.250 | 27.93 |
| 65,536 | 16,383 | 192.74 | 17.220 | 28.60 |
| 131,072 | 16,383 | 192.14 | 32.530 | 29.95 |
| 196,608 | 16,383 | 175.24 | 47.183 | 31.29 |

At the last turn, 47.18 GB served 18.86 GB of needed four-row groups on misses. The 2.50× amplification makes shared gathers interesting. In a separate cold replay of the final 5,119-row window, 16,384-slot LRU missed 474,985 times. Segmentation missed 473,437 and LFU 1,804,204. Keep simple LRU. At 4K the code trace would save only 1.22% of union payload by transferring individual groups. Smaller transactions increase submission and descriptor costs.

## Capacity accounting and projections

For N positions, useful BF16 K/V costs 20,480 N bytes. Ten layers of FP32 pooled keys cost 5,120 floor(N/4) bytes. Shared score scratch costs at most 64 × floor(N/4) × 4 bytes. GDN carries fixed-size recurrence. Experts and clean pages scale with admitted slots. At the architectural limit the payload alone is 20 GiB, pooled keys 1,280 MiB and the score slab 64 MiB. [Backing allocation and fixed overhead](../wave5/KV_PAGE_OFFLOAD.md) explain the difference between logical bytes, reserved budget and actual residency.

| Resource | Admitted plan at 1,048,576 positions, GB | Limit in that run, GB |
|---|---:|---:|
| Device including allowance | 9.570 | 9.664 |
| Managed host | 42.016 | 44.545 |
| Windows commit estimate | 50.512 | 54.182 |
| Pinned | 0.0617 | 0.1007 |

The original eager backing failed during initialization. Lazy slabs retained the full admission charge and allowed the measured growth. At 196,608 positions observed peaks were 11.07 GB board-wide and 22.52 GB process working set. Private bytes reached 31.29 GB. Future allocation or paging can still fail. A second 640 MiB key mirror exceeds device slack. A separate 72 MiB staging arena exceeds pinned slack.

**Projection only.** Interpolating isolated prepared-index timings and calibrating other service from observed turns gives 117.2 incremental tok/s near 1M and 117.8 minutes for a full prefix. Optimistic adaptive indexing gives 132.9 tok/s and 109.1 minutes. These assume continued residency, comparable locality and the original synchronous demand schedule. The full prefix was never run. Retrieval was only 2/3 for both storage controls on the small quality screen.

## Isolated measurements and open questions

The 1,048,576-position fixtures process 1,024 final queries in one layer. Index timings begin with prepared arrays. Attention uses shifted support and forced misses. These measurements do not sum to a connected decoder time.

| Operator | ms | Disposition |
|---|---:|---|
| SIMT score and radix | 125.35 | Authoritative reference |
| BF16 MMA score and radix | 19.63 | One missing group and 105 rank differences |
| MMA and strict refinement of 640 candidates | 20.56 | Matched normalized and captured cases only |
| Adaptive 1,024 | 22.18 | Heuristic margin with retries |
| Ordered per-query RAM fallback | 606.94 | Control |
| Two-lane ordered gather | 225.35 | Investigate smaller descriptors and budget reuse |
| Two-lane tensor gather | 216.96 | Isolated research only |

* **Preserve support.** In cancellation stress, expanding the candidate set to 2,048 still missed 32,320 of 32,768 groups. An exact fallback needs a conservative bound on omitted scores, including ties. Isolated 1M × 64 broad-score selection fell from 3.584 to 0.909 ms with exact radix.
* **Reduce movement at long context.** The two-lane tensor fixture used 142.23 ms packing, 62.18 ms in copy windows and 14.58 ms in kernel windows with no observed adjacent overlap. About 1.55 GB payload plus 243 MB descriptors moved. The working hypothesis is that sharing and smaller descriptors matter more than another lane.
* **Keep scheduling conditional.** A modeled priority server cannot recover bandwidth when exact KV alone misses its deadline. One 16-expert slab funds six full 128-page blocks with credit left over. Whether this pays depends on marginal expert misses, grouping and pressure. Keep the existing drained controller and avoid a universal split.

## Priorities after integration

1. **Measure stable GDN submission.** In the [isolated graph trial](cuda-graphs.md), replay reduced 224 launches to one submission for a full layer. Dynamic MoE capture still rebuilt each kernel sequence and the single 12K pair differed by only 2.3%. Require repeatable connected TTFT and throughput, bounded graph storage and the same rollback checks before adoption.
2. **Target exposed gaps.** The [joint model](pipeline-replay.md) retains host order and event dependencies. Test launch and transfer changes together on a fresh trace. The Wave 8 1.413 s combined saving is a projection. The captured timeline cannot separate driver packet scheduling from CPU descheduling. A third staging slot and a stream query both lost to the double-buffer control at 12K.
3. **Keep precision gates independent.** The [ordered MoE study](moe-tiles.md) and [recurrence comparison](gdn.md) show why an attention-only tolerance cannot qualify changed routing or recurrent state. Upstream parity, the 5/7 answer gate and long-context quality remain open. The lifecycle byte comparison covers 82 rows. Long connected checks compare trajectories and counters.

## Evidence map

Golden evidence/wave7 and evidence/wave8 retain timings, test filters, hashes, numerical decisions and replay outputs. The private Wave78-e7fd084d archive contains the heavy traces, heap sites, logs and branch snapshots. See [Wave 8](wave8.md#verification-and-reproduction) for the exact pressure plan and reproduction steps.


The paired local Golden archive holds WAVE3_RESULTS, WAVE4_RESULTS, the Wave 5 runs, Wave 5.5 tensor contract and WAVE6_RESULTS. Under its evidence/wave6 tree, screens.csv, paired16.json, selector.csv, connected/growth.csv, connected/audit.csv, connected/window-196608, budget/splits.csv, refine/matrix-summary.csv and model/forecast.csv preserve the underlying observations and simulations. The full growth trace SHA-256 is `65a3621c17f49287241bc8b68268e604d93b3daac45ede2b5d758642ace304a5`. The [verification record](verification.md) describes replay without restarting long execution.
