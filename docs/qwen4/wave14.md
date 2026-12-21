# Wave 14 · Asynchronous GPU routing and expert residency

**45.10 tok/s at 128 tokens** with `--native-graphs 31 --fusion 7095 --slots 1213` (max14). The same-binary f183 control with 1,024 slots averaged 40.91. This is a 10.2% throughput increase and a paired saving of 2.271 ms per token. All 12 paired comparisons over four lengths favored max14. Its short runs were 44.74, 45.41 and 45.16 against 41.33, 41.00 and 40.41. The mean reaches the lower end of the 45–50 research target. The experiment establishes neither a 45 tok/s floor nor 50 tok/s.

For follow-up, use max14 as the short-context research configuration. Its GPU lookup reads a host-maintained inverse map. The producer starts the shared and resident work independently of CPU replacement. The owner submits only actual misses, gives recently reused experts a four-forward bonus and joins the last incoming transfer once. The most reproducible gains came from earlier shared work, additional cache capacity and the hit bonus. The single-wait advantage over the other 1,213-slot variant was small and inconsistent. Keep both paths available.

## Critical path

Before editing, we replayed the preserved f183 binary on the RTX 5070. It delivered 41.07, 34.08, 25.19 and 21.10 tok/s at 128, 4,096, 8,192 and 16,384 tokens. The original published numbers were 41.63, 34.85, 26.59 and 25.02. These single runs include machine variation. The paired comparisons below use fresh controls.

Over the 12 interior selection-to-selection steps, the planning trace averaged 25.742 ms with 1,398.42 kernels, 274.17 host submissions, zero graph updates, 5.735 ms idle and 0.857 ms of expert DMA overlapping resident work. Wave 13 reported 5.497 and 0.879 ms respectively. The same two gaps dominated.

| Next physical operation | Wave 13 idle ms | Fresh idle ms | Before next API | Inside next API | After API returned |
|---|---:|---:|---:|---:|---:|
| Direct expert H2D | 1.980 | 2.067 | 0.689 | 0.159 | 1.219 |
| Score cast | 1.616 | 1.685 | 0.057 | 0.031 | 1.598 |

These intervals are portions of the complement of the GPU busy union. They exclude time spent running another kernel or copy. A gap before a named operation does not imply that operation caused the gap. A layer can have several gaps between physical uploads. The control's cast starts about 295 µs after Top-8 on average. Most of that interval has other work in flight. The 1.598 ms above is the accumulated idle portion after issue across 40 layers. The original W13 split was 0.677, 0.143 and 1.161 ms for H2D and 0.054, 0.030 and 1.532 ms for cast. Neither capture identifies an exact WDDM driver cause.

**Baseline dependency chain**

1. The producer FIFO runs the HC graph through the gate projection and Top-8. The kernel writes IDs and unrounded probabilities to a mapped pinned row. A producer event makes this row visible. The owner returns from the wait after 7.59 µs on average in the planning trace.
2. On layers 1–39 it validates the preceding group’s sticky status and commits the private cache projection. It stably associates each score with the original Top-8 rank, sorts by expert ID, validates the route and reserves all hits. Miss layers average 12.24 µs from visibility to entry into the first H2D API. This includes host work, first victim choice and the overwrite fence.
3. Each miss waits on its old slot's last-use generation on the nonblocking transfer stream. The owner copies an immutable 1,769,504-byte pinned record and records readiness. The first physical upload follows API entry by 39.43 µs on average, for 59.30 µs from Top-8 to the first transfer. A one-shot transfer query is an issue hint.
4. In mixed groups the expert stream waits on the hit generations and runs scales, two quantizations and two projections. The baseline first resident kernel starts 132.32 µs after Top-8. A separate producer graph rounds scores and evaluates the shared expert. Its input event and each missing generation must reach the expert stream before the terminal subset can run. The first missing kernel starts 73.65 µs after the final physical copy. Uniform groups run the complete batch.
5. The terminal graph scatters all eight down rows in ascending expert ID order with the original score permutation. It preserves product and accumulation BF16 boundaries. The eight reader records cover all work through scatter. The producer waits for the terminal record before merging, usually at the front of the next graph. The next route fence covers the preceding status. The last layer joins on the host. A failed generation discards provisional results.

For each DAG activity the model adds its measured service to the latest predecessor finish. Edges cover host order, graph nodes, stream order, generation-matched events, copy serialization and joins. Residual time to the measured start is fitted release. Only winning intervals sum to the makespan. An inclusive CPU wait and a simultaneous transfer cannot both be charged to the same elapsed interval. Each trace uses 12 steps and 384 independent reverse checks.

**Planning order.** On the preserved DAG, removing cast release alone exposed 2.137 ms per token. Joint removal of cast and DMA release exposed 3.043 ms. Removing terminal expert service exposed 1.347 ms, all host gaps 1.316 ms, shared service 0.562 ms and expert submission API service 0.336 ms. Removing only DMA service or only resident release exposed essentially zero while cast release stayed fixed. These sensitivities overlap and overstate achievable savings. Moving the cast and the resident branch first was the best opportunity. The second priority was reducing physical misses once the changed graph exposed transfer service. The third was trimming redundant waits after both producers moved. End-to-end evidence takes precedence over that planning order.

## Implementation and safety

The measured arms use native graphs 31, the Wave 13 f183 arithmetic, fixed replicated pinned experts, a 1,024-row wide prefill, reference attention and asynchronous RAM KV with 2,048 replica slots. No model changes, speculation or lower precision enter any path. The default configuration remains unchanged. The masks in the Wave 13 sampling trial branch have different meanings. Always pair the binary with the correct experiment.

| Added bit | Behavior |
|---:|---|
| 256 | Enqueue the cast and shared graph between the mapped route event record and the host wait. The wait covers the route only. |
| 512 | After Top-8, compute the resident mask, sorted slots, compact misses and resident binding in a single CTA. Launch provisional resident kernels before host synchronization. With 256 set they follow shared work in one graph. Otherwise they use a separate graph before the later cast. |
| 1024 | Maintain an inverse directory in device memory. Reseed at layer 0 each token, then apply eight preceding reservation deltas per layer. Requires 512. |
| 2048 | Add 1,280 touches of recency credit on a hit. Misses have no credit. Use unadjusted recency for ties and clear on reset. Requires GPU lookup and LRU. |
| 4096 | Join the final incoming generation once per nonempty burst. Requires GPU lookup and LRU. |

The ordinary 512 path reads a 256-entry mapped inverse row from the private projected map. Host updates finish before graph launch. The GPU-maintained option consumes the same owner decisions. It owns the inverse directory between layer updates. Victim policy, hard leases, DMA calls and final publication remain on the engine thread in both cases. Resetting the directory from the host projection each token covers prefill transitions and retry without an extra persistent generation counter.

The lookup rejects out-of-range indices before address formation. It writes one sorted slot per requested ID and compacts missing ordinal positions in ascending order. The host checks slots, count, mask, compact order and scale factors against the private owner state before issuing overwrites. Cache admission reserves every hit before victim selection. The packet drives demand order. The miss destination still has to wait on its previous generation. Tags for incoming records stay provisional until the ordered join. No expert bytes are modified in host storage.

A fixed-grid producer masks unused rows. An empty hit set still costs five predicated launches inside the graph. With eight hits the terminal work is a scatter-only launch. Mixed groups write only the original down row positions. The early sticky flag lives in device scratch, disjoint from the previous group's mapped status word. The producer input event orders this flag, resident rows and scratch reuse before terminal scales or scatter. Those propagate any early failure to the common status. Cancellation drains producer and expert streams, clears disposable ownership and replays the committed prefix. No graph node arguments are updated in steady state.

The FIFO experiment keeps upload and last-reader events. All incoming transfers share one stream and its last ready event dominates the burst. The producer has already joined the previous group's readers, then performed the early reads. Its input event covers the new hits. This removes redundant per-hit waits, the query of an unused resident stream and all but the last incoming wait while preserving the victim overwrite fence. The analysis checks the final generation and transitive reachability of every physical upload.



## Plain performance

One RTX 5070 ran Qwen4-35B-A3B-NVFP4 under Windows. The first seven configurations use the same ordinary Release binary. The second seven use a second ordinary Release binary with a new f183 control and a repeat of the 1,152-slot combination. Each matrix changes only runtime options. The experiment keeps 16,544 positions, fixed greedy decoding and the same four code prompts with resets and 128 generated IDs each. Each matrix has three interleaved rounds. We reversed and rotated the core order. We queued the two ceiling configurations in the second experiment after the hit-bonus trial in each round. They have less order balance. Golden records actual timestamps and hashes.

Values are mean decode tok/s. The four Δ columns give saved ms per token against that matrix’s control. They use the paired decode times divided by 128, with positive values indicating improvement. All 42 runs count. During the first both14 run, CPU compilation overlapped slow 8K and 16K readings of 18.98 and 19.30 tok/s. The later readings were 27.05 and 26.88 at 8K and 25.37 and 25.09 at 16K. We retained the slow readings. No other benchmark ran on the GPU at the same time. Three pairs on one machine and one prompt per length limit conclusions about close results.

### Routing and capacity

| Arm | Mask | Slots | 128 | 4K | 8K | 16K | Δ128 | Δ4K | Δ8K | Δ16K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control14 | 183 | 1024 | 40.90 | 33.78 | 26.09 | 24.54 | +0.000 | +0.000 | +0.000 | +0.000 |
| shared14 | 439 | 1024 | 42.03 | 34.78 | 26.41 | 24.90 | +0.659 | +0.872 | +0.459 | +0.603 |
| gpu14 | 695 | 1024 | 41.56 | 33.99 | 25.43 | 24.18 | +0.393 | +0.194 | -1.005 | -0.610 |
| both14 | 951 | 1024 | 42.67 | 35.39 | 24.30 | 23.25 | +1.016 | +1.367 | -3.949 | -2.934 |
| device14 | 1975 | 1024 | 42.79 | 35.34 | 26.87 | 25.45 | +1.085 | +1.326 | +1.124 | +1.471 |
| capacity14 | 183 | 1152 | 42.17 | 35.24 | 26.33 | 24.99 | +0.739 | +1.244 | +0.347 | +0.746 |
| combo14 | 951 | 1152 | 43.71 | 36.20 | 26.81 | 25.46 | +1.568 | +1.993 | +1.019 | +1.480 |

### Replacement and synchronization

| Arm | Mask | Slots | 128 | 4K | 8K | 16K | Δ128 | Δ4K | Δ8K | Δ16K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| repeat14 | 183 | 1024 | 40.91 | 34.44 | 25.95 | 24.50 | +0.000 | +0.000 | +0.000 | +0.000 |
| paired14 | 951 | 1152 | 43.88 | 36.00 | 27.12 | 25.51 | +1.654 | +1.253 | +1.668 | +1.629 |
| bonus14 | 2999 | 1152 | 44.83 | 36.81 | 27.35 | 25.54 | +2.137 | +1.870 | +1.980 | +1.668 |
| fifo14 | 5047 | 1152 | 43.94 | 36.28 | 26.22 | 24.50 | +1.686 | +1.476 | +0.399 | -0.058 |
| joint14 | 7095 | 1152 | 44.56 | 36.42 | 27.21 | 25.33 | +2.000 | +1.574 | +1.780 | +1.331 |
| hot14 | 2999 | 1213 | 44.85 | 37.06 | 27.17 | 25.66 | +2.144 | +2.050 | +1.730 | +1.839 |
| max14 | 7095 | 1213 | 45.10 | 36.96 | 27.34 | 25.63 | +2.271 | +1.982 | +1.964 | +1.810 |

### One change at a time

Each cell gives mean ms saved per token followed by the number of faster paired trials. These contrasts change exactly one bit or one capacity. They share observations and cannot be summed as independent gains.

| From → to | 128 | 4K | 8K | 16K |
|---|---:|---:|---:|---:|
| control14 → shared14 | +0.659 (3/3) | +0.872 (3/3) | +0.459 (3/3) | +0.603 (3/3) |
| control14 → gpu14 | +0.393 (3/3) | +0.194 (2/3) | -1.005 (0/3) | -0.610 (0/3) |
| control14 → capacity14 | +0.739 (3/3) | +1.244 (3/3) | +0.347 (3/3) | +0.746 (3/3) |
| gpu14 → both14 | +0.623 (3/3) | +1.172 (3/3) | -2.944 (2/3) | -2.324 (2/3) |
| shared14 → both14 | +0.357 (3/3) | +0.494 (3/3) | -4.408 (2/3) | -3.537 (2/3) |
| both14 → device14 | +0.069 (2/3) | -0.041 (1/3) | +5.073 (1/3) | +4.405 (3/3) |
| both14 → combo14 | +0.552 (3/3) | +0.627 (3/3) | +4.968 (2/3) | +4.414 (3/3) |
| paired14 → bonus14 | +0.483 (3/3) | +0.617 (3/3) | +0.312 (2/3) | +0.039 (2/3) |
| paired14 → fifo14 | +0.032 (2/3) | +0.223 (2/3) | -1.268 (0/3) | -1.687 (0/3) |
| bonus14 → joint14 | -0.136 (1/3) | -0.297 (1/3) | -0.200 (1/3) | -0.338 (1/3) |
| fifo14 → joint14 | +0.314 (3/3) | +0.098 (2/3) | +1.380 (3/3) | +1.388 (3/3) |
| bonus14 → hot14 | +0.008 (1/3) | +0.179 (2/3) | -0.250 (1/3) | +0.170 (2/3) |
| joint14 → max14 | +0.271 (2/3) | +0.409 (2/3) | +0.185 (1/3) | +0.479 (2/3) |
| hot14 → max14 | +0.126 (1/3) | -0.068 (0/3) | +0.234 (1/3) | -0.029 (1/3) |

**Measured priorities at 128.** The combined early schedule saved 1.016 ms. Increasing capacity alone to 1,152 saved 0.739 ms. Within the early schedule, shared first saved 0.659 ms alone and adding the GPU reader saved 0.357 ms more. The hit bonus at 1,152 saved 0.483 ms on the second build. Going from 1,152 to 1,213 with bonus and single wait saved 0.271 ms. The device directory saved 0.069 ms in plain runs with a slower connected trace. The single wait lost 0.136 ms with bonus at 1,152 and gained 0.126 ms at 1,213. It won only one of three short pairs against hot14. For a smaller memory budget, bonus14 reached 44.83 tok/s using 61 fewer replicas. Its 8K mean was the highest by 0.01 tok/s.

### User-visible latency and wide prefill

Each cell shows mean TTFT in seconds and p95 inter-token latency in milliseconds. TTFT runs from the generation call to the first visible callback including formatting and tokenization. Model startup is separate. The nearest-rank p95 pools 381 chronological inter-token intervals per cell. The timing code collects steady-clock timestamps in the CLI with no GPU profiler in the plain processes.

| Arm | 128 | 4K | 8K | 16K |
|---|---:|---:|---:|---:|
| control14 | 0.683 / 30.53 | 7.116 / 37.55 | 14.327 / 45.31 | 28.761 / 47.97 |
| shared14 | 0.686 / 29.93 | 7.045 / 34.90 | 14.353 / 45.30 | 29.039 / 47.11 |
| gpu14 | 0.684 / 30.59 | 7.013 / 36.04 | 14.404 / 47.57 | 29.494 / 48.17 |
| both14 | 0.711 / 30.31 | 7.139 / 34.72 | 14.267 / 61.47 | 29.256 / 69.31 |
| device14 | 0.683 / 30.04 | 7.003 / 34.60 | 14.141 / 45.08 | 28.796 / 46.28 |
| capacity14 | 0.683 / 30.21 | 6.982 / 34.64 | 14.085 / 45.44 | 28.715 / 46.74 |
| combo14 | 0.684 / 29.68 | 7.070 / 34.21 | 14.326 / 44.81 | 28.800 / 47.22 |
| repeat14 | 0.728 / 30.69 | 7.000 / 35.05 | 14.188 / 45.66 | 28.805 / 48.10 |
| paired14 | 0.706 / 29.99 | 7.020 / 35.20 | 14.291 / 44.63 | 29.074 / 46.15 |
| bonus14 | 0.687 / 28.49 | 6.981 / 33.63 | 14.134 / 43.30 | 28.744 / 46.43 |
| fifo14 | 0.686 / 29.64 | 6.971 / 34.52 | 14.265 / 45.64 | 29.285 / 49.77 |
| joint14 | 0.685 / 29.54 | 7.003 / 34.56 | 14.179 / 43.99 | 28.971 / 47.20 |
| hot14 | 0.685 / 28.45 | 6.972 / 34.48 | 14.188 / 43.75 | 29.164 / 46.83 |
| max14 | 0.686 / 28.30 | 7.034 / 33.87 | 14.230 / 43.79 | 28.865 / 45.50 |

The separate 12,288-token wide gate averaged 569.24 tok/s for control14 and 572.54 for combo14. In the second build it averaged 568.22 for repeat14 and 569.88 for max14. The latter averaged 21.574 seconds to first output. These runs preserve wide prefill with a small positive difference against each fresh control. All four means fell below the historical 582.60. The other configurations exercised wide prefill at every plain length.

## Physical work and Max-Plus replay

Each row aggregates a single connected trace over 12 selection intervals. Times are ms per token. The overlap fraction divides the temporal intersection of expert H2D with any kernel by the physical expert H2D union. Zero-DMA gain measures the effect of deleting transfer duration in the fitted graph. Both idle columns classify gaps by the next physical operation. Profiling changes issue timing. Use the plain tables for throughput.

| Arm | Wall | Idle | Before H2D | Before cast | DMA | Overlap | Fraction | Zero-DMA gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control14 | 26.215 | 6.097 | 2.164 | 1.764 | 7.239 | 0.846 | 11.69% | 0.000 |
| shared14 | 26.964 | 6.635 | 2.418 | 0.109 | 7.338 | 0.827 | 11.26% | 3.041 |
| gpu14 | 25.599 | 4.744 | 0.787 | 1.877 | 7.183 | 0.265 | 3.69% | 0.000 |
| both14 | 24.397 | 3.870 | 0.368 | 0.140 | 7.179 | 0.672 | 9.35% | 6.389 |
| device14 | 25.023 | 4.258 | 0.478 | 0.155 | 7.291 | 0.651 | 8.93% | 6.479 |
| capacity14 | 26.051 | 6.287 | 2.224 | 1.858 | 6.998 | 0.831 | 11.88% | 0.000 |
| combo14 | 24.243 | 3.965 | 0.464 | 0.122 | 6.975 | 0.646 | 9.27% | 6.235 |
| repeat14 | 25.990 | 5.930 | 2.178 | 1.708 | 7.348 | 0.877 | 11.93% | 0.004 |
| paired14 | 24.071 | 3.857 | 0.350 | 0.132 | 6.970 | 0.662 | 9.50% | 6.216 |
| bonus14 | 24.162 | 3.821 | 0.285 | 0.121 | 7.132 | 0.764 | 10.71% | 6.297 |
| fifo14 | 24.526 | 4.105 | 0.382 | 0.154 | 7.021 | 0.692 | 9.86% | 6.201 |
| joint14 | 24.251 | 3.793 | 0.319 | 0.125 | 7.132 | 0.722 | 10.12% | 6.328 |
| hot14 | 25.007 | 4.493 | 0.597 | 0.130 | 6.995 | 0.452 | 6.47% | 6.223 |
| max14 | 23.867 | 3.740 | 0.284 | 0.130 | 7.009 | 0.877 | 12.51% | 6.071 |

### Layer latency

Values are mean µs from physical Top-8 completion, except the missing column, which starts at the end of the last expert DMA. Visible measures host return from the route wait. Submit measures first upload API entry. DMA measures the first physical upload. Resident and missing start at the first useful kernel, including scale expansion. Skip layers without the indicated work. Timing to the first matrix projection and p95 by stage are in each viewer's delivery.json.

| Arm | Visible | Submit | DMA | Resident | Last DMA → missing | Cast | Scatter end |
|---|---:|---:|---:|---:|---:|---:|---:|
| control14 | 8.04 | 21.34 | 62.51 | 139.66 | 76.62 | 302.61 | 356.42 |
| shared14 | 12.73 | 33.30 | 86.72 | 170.51 | 63.08 | 3.31 | 368.36 |
| gpu14 | 9.67 | 23.01 | 66.45 | 6.92 | 64.01 | 295.82 | 343.07 |
| both14 | 7.58 | 19.87 | 60.09 | 24.24 | 46.90 | 7.75 | 317.10 |
| device14 | 10.60 | 24.28 | 67.01 | 30.42 | 52.85 | 11.05 | 331.62 |
| capacity14 | 8.70 | 22.53 | 64.30 | 140.59 | 78.07 | 299.86 | 353.34 |
| combo14 | 7.15 | 19.90 | 62.60 | 23.89 | 46.19 | 6.75 | 312.31 |
| repeat14 | 7.79 | 20.77 | 62.47 | 136.72 | 71.99 | 301.40 | 355.27 |
| paired14 | 7.62 | 20.11 | 58.61 | 25.88 | 45.82 | 7.31 | 308.59 |
| bonus14 | 7.52 | 18.41 | 55.14 | 24.40 | 45.23 | 5.63 | 308.59 |
| fifo14 | 7.95 | 20.81 | 60.41 | 29.06 | 54.45 | 10.25 | 318.70 |
| joint14 | 7.93 | 19.19 | 56.84 | 24.77 | 44.51 | 7.62 | 311.43 |
| hot14 | 10.33 | 26.55 | 71.57 | 26.21 | 53.59 | 7.85 | 328.05 |
| max14 | 7.05 | 17.98 | 53.63 | 24.78 | 46.15 | 7.53 | 304.90 |

## Reading the physical traces

The primary control exposes the same W13 problem. On average, across layers with the relevant work, the first useful resident kernel starts 139.66 µs after Top-8. Launching the GPU reader alone reduces that to 6.92 µs. It starts before the host returns from its route wait in 96.55% of resident layers. But it leaves cast late, and the short resident branch often ends before DMA begins. The combined schedule issues both branches before waiting and executes shared work first. Its first useful resident kernel starts after 24.24 µs. Only 2.16% of these starts beat host visibility. They remain independent of host decisions, and 98.07% of mixed groups start before the last DMA completes.

The CPU-published projection is cheaper in this trace than the device-maintained directory. In the 1,024-slot comparison the latter increased mean Top-8 to physical DMA from 60.09 to 67.01 µs and increased profiled wall by 0.626 ms. It introduces per-token reseeding and per-layer delta application. Profile noise and transfer scheduling affect both measurements.

For the 1,213-slot single-wait arm, the lookup finishes 2.06 µs after Top-8 on average. The host sees the route at 7.05 µs. The first upload API starts at 17.98 µs and physical copy at 53.63 µs in layers with misses. These means use different populations. The mean lag from host visibility to submission on miss layers is 10.91 µs. The resident and missing projections start 39.36 µs after Top-8 and 54.34 µs after the last DMA respectively. The p95 times to resident scales, first DMA and missing scales are 22.11, 91.71 and 104.00 µs. A few late releases can raise the mean above the p95. Top-8 to scatter completion falls from 355.27 to 304.90 µs.

The second build's control has 5.930 ms of idle time. GPU lookup, early shared work, the hit bonus and one terminal wait at 1,213 slots reduce this to 3.740 ms. Direct H2D and cast account for 0.284 and 0.130 ms of the remaining idle. The extra lookup and masked resident grids increase physical kernel count from 1,398.42 to 1,443.42 per step, while host submissions fall from 274.17 to 200.58. Stream waits fall from 510.42 to 220.92. All traces have zero steady graph updates.

**Exposed migration.** Three quantities answer different questions. On this same arm, 6.132 ms of 7.009 ms of physical DMA has no concurrent kernel. The winning chain includes 6.835 ms of transfer service, some simultaneous with useful work that finishes earlier. Removing transfer duration while retaining all releases and edges saves 6.071 ms in the fitted model. The same counterfactual saves 0.004 ms in its control. Release of the missing group now exposes 1.589 ms, DMA release 1.191 ms and cast release 0.047 ms. No single fitted gap is a prediction of achievable speedup.

Absolute overlap is uneven. The 1,213-slot single-wait trace overlaps 0.791 ms of DMA with useful resident work and 0.085 ms with shared work. Total physical overlap is 0.877 ms, essentially level with the second control's 0.877 ms. The fraction rises as fewer bytes move. The 1,213-slot original-wait capture reaches just 0.452 ms. Earlier launch and higher throughput do not establish greater physical concurrency.

## Cache, memory and negative results

For 128 generated forwards after wide prefill, there are 40,960 demands. LRU with 1,024 replicas has 13,275 misses. With 1,152 replicas it has 12,128. At 1,152 the four-forward hit bonus reduces this to 11,947. At 1,213 with the bonus it reaches 11,487. All four connected diagnostic runs matched the offline counts. Relative to the control, the last saves 1,788 aligned records, or 24.72 MB per generated token. The matching-capacity Belady result is 7,211 misses. It sees the future and has no timing constraints.

| Policy and slots | 128 | 4K | 8K | 16K |
|---|---:|---:|---:|---:|
| LRU 1,024 | 67.59% | 63.34% | 61.75% | 64.69% |
| LRU 1,152 | 70.39% | 66.50% | 63.73% | 67.23% |
| Hit bonus 1,152 | 70.83% | 66.73% | 64.91% | 67.38% |
| Hit bonus 1,213 | 71.96% | 68.26% | 65.98% | 68.65% |

Each decode miss causes exactly one useful direct pinned transfer. Issued but unused predictive decode transfers, staged uploads and victim downloads are zero. At 1,213 slots the four useful transfer counts are 11,487, 13,000, 13,934 and 12,841. Wide prefill streams complete layer banks separately. For instance, the 16K prefill moves 289.916 GB, of which 255.129 GB is used. Counting this prefill excess as wasted demand DMA would misrepresent the decode experiment.

At 1,024 slots the best alternative replacement policy in the sweep was the hit bonus. LFU increased misses to 16,386. Uniform layer quotas and the protected hot half saved only 70 and 83 transfers. The gated previous-layer predictor covered 85 misses and proposed 102 wasted transfers. The ungated version would waste 4,075. Explicitly seeding 1,024 experts from the most recent 32 prefill rows cost 662–800 net extra transfers on held-out prefill suffixes. Neither predictive path shipped. Golden's cache directory contains all 189 policy and capacity combinations, per-layer counts, reuse distributions, placement and prediction data, and the oracle checks.

The immutable pinned bank is 18,119,720,960 bytes. The fixed pool grows from 1,811,972,096 to 2,146,408,352 bytes, retaining the 2 GiB migration ceiling. Slot 1,214 would exceed it. The original default stays at 1,024. The 1,213-slot plan at 16,544 positions reserves 9,295,861,396 device bytes, including slack, and 18,152,055,052 pinned host bytes. The 2,048 KV slots account for 92,633,780 device bytes including supporting buffers. Reducing the KV replica pool to 64 saves the equivalent of 36 expert payloads but cannot exceed the expert ceiling and risks additional KV faults. All connected runs used live admission with the 1,536 MiB reserve. We made no admission claim for larger offline capacities.

We also replayed 431 nonempty physical burst widths in isolation with three rotated repetitions. A persistent sleeping helper took 5.95 µs to reach first issue on average at normal priority, compared with 0.02 µs inline. End-to-end host handoff through stream completion took 244.16 µs with the helper versus 221.16 µs inline. Highest priority (−5) measured 247.83 and 223.85 µs respectively. This experiment isolates dispatch under no concurrent computation. It provides no evidence of an inference benefit. Keep the owner issuing copies. The mapped notification stays event-fenced. A polling flag without an ordering guarantee would risk reading a partial list.


The maximum sampled whole-board VRAM usage across three plain runs was 11.038 GB for repeat14 and 11.064 GB for max14. The largest observation across all plain runs was 11.830 GB for hot14. Board samples include other allocations and can miss transient peaks. Use the engine plan and live admission for capacity decisions.

## Verification and continuation

The first ordinary build passed 141 targeted tests and the policy build passed 142. Tests include permuted route ranks, mixed and uniform residency, invalid metadata, sticky scale errors, exact scatter and priority reset. An independent CPU-only review checked the lifetime of the projected map, graph pointer stability, overwrite generations, producer-to-terminal event order, all-hit scatter and recovery. The review led to additional argument guards and a stronger reset check. The single-wait proof assumes all incoming copies stay on a single FIFO. A future second copy stream would require separate dependencies.

* All 21,504 plain and 2,048 diagnostic output IDs matched the frozen trajectories by ordered digest. All 15 short captures matched the first 14 outputs. There were 7,200 exact layer miss-count matches and 5,760 forward/reverse checks on 180 complete steps. The original Wave 13 offline verifier also passed.
* Four lifecycle groups exercised continuation, cancellation after three provisional outputs, rollback to position 144, retry and reset. The committed positions were 136, 144 and 269 before and after reset. Forced host, pinned and device budget failures were followed by successful inspection. The 2,048-position boundary comparison matched through position 2,064 with both 64 and 2,048 KV slots. That test used the first build.
* All 12 dedicated wide trials matched the frozen two visible IDs, EOS, position 12,291, KV counts and byte totals. Offline replay cross-checked 100 small oracle cases by exhaustive dynamic programming. Four Python tests passed for the timeline logic. Node exercised all 533 matched configuration and layer combinations across the two viewers.

### Reproduce

Golden’s `evidence/wave14/README.md` lists the builds, launchers, cache replay and offline checks. The synchronized viewers are `timeline.html` for routing and `policy/timeline.html` for replacement and waits. Choose a layer to compare relative to Top-8, or the full step for the critical path. The pages display a representative matched forward from each matrix. The tables here aggregate all 12 interior forwards per capture. See `rank.json` for sensitivities, `summary.json` for pairs and traffic, and `runs.json` for the timings and ordered digests.

Use the second ordinary binary under the workspace GPU lease. To reproduce max14 with prompts provided on standard input, use the following arguments. Change 7095 to 2999 for hot14. For the control, use 183 and 1,024 slots.

~~~powershell
& $exe --model $model --execution gpu --ctx 16544 --max-new-tokens 128 `
    --prefill-width 1024 --prefill-mode wide --slots 1213 --trace-tokens `
    --attention-backend reference --expert-transfer late --residency fixed `
    --kv ram --kv-slots 2048 --kv-transfer async --expert-storage pinned `
    --pinned-mib 17408 --early-demand --reclaim-banks --group-decode `
    --protection 0 --query-demand --mapped-status --async-route --defer-status `
    --skip-merge-clear --split-decode --native-graphs 31 --fusion 7095
~~~

### Next experiments

1. Measure the release of missing work across more captures. In max14 the next operation after 1.482 ms of idle is missing scales, entirely after API return. Compare physical completion, the last ready event and the first missing node. Preserve the producer event, error propagation and last-reader records.
2. Investigate retaining records already in prefill banks without a second upload. Confirm demand savings across unrelated prompts and count every unconsumed speculative byte before proposing prediction.
3. Recheck both 1,213-slot options over a longer randomized series on a quiet host, including long-context KV pressure. Keep the existing default and the 2 GiB admission ceiling. Prove a safe total memory plan before considering additional capacity.
