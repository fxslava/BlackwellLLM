# Wave 8 expert submission and graph scheduling replay

The [Wave 7 replay](joint-replay.md) showed why faster kernels can expose transfers. The reverse occurs here. After the router wait moves outside the blocking readback, kernel execution returns to the winning path. Removing the remaining expert packing would recover only 145 ms in the sliced 4,096-token trace, even though the worker spends 4,541 ms packing.

## Measured traces and reconstructed chain

All three captures use strict arithmetic, 1,024 physical rows, a 64 MiB asynchronous KV pool and late expert streaming. The first is the [Wave 7 quiet profile](wave7.md). The second adds the router fence (810a8e7). The third also submits PLE in causal slices up to 64 rows (1612711). Compare absolute changes only at equal prompt length. These are single profiled runs. Use quiet, unprofiled runs to assess throughput.

| Metric | quietTrace, 12,288 | fence4, 4,096 | slice4, 4,096 |
|---|---:|---:|---:|
| CLI prefill ms | 30,052.148 | 8,059.620 | 7,811.119 |
| Replayed prefill ms | 30,051.896 | 8,059.354 | 7,810.870 |
| GPU idle ms | 6,973.901 | 1,158.047 | 935.369 |
| Expert GB transferred | 217.437 | 72.479 | 72.479 |
| Expert GB/s during copies | 27.69 | 27.50 | 27.68 |
| Expert overlap with kernels | 36.72% | 67.56% | 66.66% |
| KV overlap with kernels | 5.07% | 0% | 0% |
| Host wait for bank workers ms | 6,081.847 | 90.941 | 124.244 |

| Winning chain, ms | quietTrace | fence4 | slice4 |
|---|---:|---:|---:|
| DMA release residuals | 12,499.666 | 631.188 | 762.273 |
| Bank packing | 6,544.108 | 741.798 | 816.440 |
| Expert copy service | 3,747.631 | 384.233 | 398.093 |
| Other device release residuals | 2,013.635 | 1,156.939 | 830.456 |
| MoE | 1,173.503 | 1,809.657 | 1,841.988 |
| GDN | 154.313 | 1,548.703 | 1,543.482 |
| Hyper-connection read | 552.557 | 779.529 | 768.847 |
| PLE | 592.662 | 199.336 | 24.239 |
| All other arcs | 2,773.822 | 807.972 | 825.051 |

The DMA residual includes expert release of 12,226.853, 587.371 and 712.734 ms respectively. The fence changes when bank uploads can proceed. Packing, copy bandwidth and transferred bytes per tile stay broadly similar. PLE's 175.097 ms decline and the 326.482 ms decrease in other device gaps overstate the net 248.484 ms improvement if counted together without the changing critical chain.

## Counterfactuals

Run from Engine with a [verified SQLite export](verification.md) and its matching CLI file.

~~~powershell
python -B scripts/test_q4_replay.py
python -B scripts/q4_replay.py "$trace/turn.sqlite" --trial "$trace/turn.json" --joint 25 25 55 40 --pipeline 50 50 25 50
~~~

The four pipeline arguments are **percentages retained**. They apply to the following costs.

1. Expert H2D submission API time on the host and expert release residual on the device. Both paths branch at API entry. The residual starts after all observed predecessors, including applicable copy-lane and stream dependencies. A blocked API can coincide with a large residual. The replay shortens both arcs and recomputes joins.
2. Host bank packing, with expert bytes unchanged.
3. Kernel launch API time for jobs classified as GDN, attention or MoE.
4. Device release residuals immediately preceding those kernels.

The graph proxy assumes broad coverage. It leaves copies, event generations, host routing, arithmetic and reset costs intact. The residual also contains driver, resource and OS effects. The parameters are illustrative. No graph creation, update, reordering or instantiation cost is modeled. Actual graph coverage and timing require connected measurements.

| Projected savings vs recorded, ms | quietTrace | fence4 | slice4 |
|---|---:|---:|---:|
| Expert API only | 0.988 | 0.290 | 0.474 |
| Expert release only | 2,387.873 | 125.951 | 141.596 |
| Both issue costs | 5,581.845 | 126.283 | 141.948 |
| Bank packing only | 2,534.910 | 119.070 | 140.558 |
| Producer, issue and packing together | 6,007.288 | 154.362 | 175.432 |
| Graph launch only | 1.142 | 1.599 | 2.144 |
| Graph release only | 141.246 | 260.077 | 300.855 |
| Both graph costs | 142.552 | 261.760 | 303.158 |
| Producer and graph together | 6,908.598 | 503.424 | 567.955 |

| Projected extra savings from expert DMA, ms | quietTrace | fence4 | slice4 |
|---|---:|---:|---:|
| Free expert copies on recorded schedule | 3,264.467 | 144.051 | 160.714 |
| Free after graph changes only | 3,391.980 | 232.880 | 255.461 |
| Free after producer and graph changes | 213.049 | 14.607 | 7.373 |
| Double bandwidth after producer and graph changes | 129.351 | 9.639 | 5.140 |

Every profile replays the same dependency graph at recorded, doubled and free expert service. Doubling retains up to 1 µs of setup per copy. KV service is unchanged. For example, on slice4 the producer and graph changes together project 567.955 ms saved, exceeding the sum of their isolated gains by 89.365 ms. Applying the doubled expert rate to this new schedule yields 7,237.775 ms overall. Reducing launch API cost alone has little value. A graph experiment must also show reduced device gaps, and faster compute can increase the benefit of improving the producer.

## Integrated 4K check

The experimental binary in ordinary dispatch mode, after route and lookup reuse, reproduced the same 4,096-token trajectory under node tracing. The CLI reported 7,409.722 ms and replay reported 7,409.215 ms. Expert overlap was 68.15% with 99.774 ms of owner wait. The winning chain included 736.607 ms of transfer residuals, 828.160 ms of packing, 419.362 ms of expert DMA, 720.243 ms of other device residuals, 1,749.707 ms of MoE, 1,424.375 ms of GDN and 24.524 ms of PLE. Four of 5,120 pinned bursts took at least 1 ms inside their issuing API. None of those slow calls overlapped a blocking router read. The joint projection saved 502.958 ms. These timings include profiling and process variation. Use the [primary Wave 8 profile](wave8.md) to compare 12K paths.

## Validation and limits

The [replay](../../scripts/q4_replay.py) checks transfer volume, complete tiles, profile integrity, monotonic DMA projections and agreement with CLI time to 0.1%. The first three measured paths agree within 0.27 ms. This validates accounting. Release residuals are fitted to the observed timeline. Across the three traces there were 388, 7 and 6 copy ordering inversions respectively, retained as timing without a backwards edge. Eliminating a residual cannot identify its cause. Compare fresh traces after changes that alter ordering or contention.

The [CPU tests](../../scripts/test_q4_replay.py) include a two-branch schedule where both individual interventions save zero and the combined change saves 2 µs. The original measurements and all prior replay scenarios matched the archived JSON exactly on these three captures. The independent Golden wide lifecycle check compares every PLE output and the nine committed history rows at positions 3, 70, 71 and 82, including preservation on cancellation and injected allocation failure. Width 128 exercises a 67-row transaction spanning a 64-row slice plus a tail. Width 64 commits that tail separately.

Evidence uses the S01 Wave 7 quietTrace and Wave 8 fence4 and slice4 directories. Each contains turn.sqlite, turn.json, dma.json and replay.json. Wave 8 path holds the three expanded JSON results under the capture names.
