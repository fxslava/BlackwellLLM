# Wave 8 CUDA Graph feasibility

**Retain ordinary session dispatch.** On this RTX 5070, static graphs remove host submissions, but most of those submissions already overlap device work. The strongest candidate for a future connected trial is a complete GDN layer with stable addresses. The first measurements use real kernels and synthetic buffers. The [connected MoE test](#connected-moe-capture) below measured actual session overhead separately.

[Standalone fixture](../../research/perf/bench_q4_graphs.cu) · [Reader](../../research/perf/read_q4_graphs.py) · [Ordered GDN](gdn.md) · [Expert tile](moe-tiles.md)

## Coverage and correctness

* GDN uses four weight promotions, four input projections, convolution, sigmoid, split and normalize, ordered recurrence, gated normalization and output projection. Test one 64-row slice and a full 16-slice layer. The fixture launches the existing ordered kernel explicitly on the capture stream. The ordinary launcher uses the legacy stream. A session implementation would need a stream-aware launcher and entry and exit fences.
* QSA computes exact pooled scores and stable radix selection for 64 queries near 12K positions. Page lookup, demand restore, prediction and the attention kernel stay outside this experiment. Host decisions require readback.
* MoE uses eight real records of synthetic NVFP4 data, the five bank kernels and eight ordered scatters. Group one has 37 rows per expert. Group two uses 1, 8, 7, 9, 37, 2, 16 and 3 rows. Each test holds input, status and scratch addresses stable and switches the projection and scatter arguments.
* Every graph path reproduced direct execution bytewise across two consecutive submissions. Comparisons cover recurrent and convolution state, GDN outputs, QSA scores and IDs, MoE down and routed rows and sticky status. An independent 14,156,032-byte pinned transfer waits on the previous use event and records readiness outside each graph during correctness testing. This checks event sequencing with asynchronous copies. It does not test model weight migration or concurrent bandwidth.

## Measured times

Microseconds, Windows WDDM with CUDA 13.2, SM120, Release math. Each row is a static shape. Setup is one observation after warming ordinary kernels. Capture and explicit reconstruction both create a linear dependency chain. Explicit setup uses parameters extracted from the first graph, excluding extraction. Update is the average cost of patching every executable node over 100 alternating parameter sets. First launch includes stream synchronization and excludes setup.

| Region | Kernels → submissions | Capture / instantiate | Explicit / instantiate | Patch | First captured / explicit |
|---|---:|---:|---:|---:|---:|
| GDN 64 | 14 → 1 | 100.9 / 55.5 | 18.1 / 90.0 | 3.67 | 802.5 / 792.7 |
| GDN 1024 | 224 → 1 | 176.4 / 530.1 | 269.8 / 599.8 | 61.02 | 15616 / 14506 |
| QSA | 2 → 1 | 12.1 / 23.6 | 6.7 / 12.8 | 1.23 | 127.8 / 121.8 |
| MoE | 13 → 1 | 20.5 / 34.5 | 18.7 / 30.7 | 6.82 | 550.3 / 814.6 |

Steady medians of eleven shuffled batches after one warmup. CPU issue excludes final wait. Wall includes the end event and wait, amortized over 16, 2, 64 and 16 calls respectively. Gaps are from one separate Nsight Systems node trace, summed between successive kernel intervals and divided by calls. Profiler overhead can inflate direct launch gaps. Do not combine profiled and unprofiled columns.

| Region | CPU direct / captured | CUDA events direct / captured | Wall direct / captured / explicit | Profiled gaps direct / captured |
|---|---:|---:|---:|---:|
| GDN 64 | 22.95 / 1.25 | 888.01 / 832.17 | 893.10 / 834.68 / 801.73 | 34.50 / 4.71 |
| GDN 1024 | 401.55 / 16.60 | 13778 / 13285 | 13821 / 13332 / 12940 | 766.40 / 67.34 |
| QSA | 5.04 / 1.43 | 99.30 / 97.97 | 100.53 / 98.94 / 99.65 | 3.83 / 2.33 |
| MoE | 23.74 / 1.16 | 461.53 / 439.50 | 466.26 / 445.86 / 443.62 | 69.89 / 3.99 |

The GDN layer rate is 74.1k versus 76.8k rows/s for direct versus captured execution. First-use cost with setup reaches 16.32 ms for capture. Both captured and explicitly built graphs execute the same kernels. Different reported timings do not establish superiority of either construction method.

Variable execution alternates GDN input addresses, QSA positions or expert sizes. Compare only within each row. Bucket mode selects one of two prebuilt executables keyed by the exact argument set. Real routes can differ even with the same total row count. The update path patches all nodes, including unchanged ones, using precomputed parameters.

| Region | CPU direct / updated / bucket | Wall direct / updated / bucket |
|---|---:|---:|
| GDN 64 | 22.72 / 6.43 / 1.54 | 859.81 / 828.85 / 854.04 |
| GDN 1024 | 367.35 / 146.35 / 22.10 | 13702 / 13339 / 13260 |
| QSA | 4.94 / 3.00 / 1.64 | 103.73 / 100.52 / 99.08 |
| MoE | 24.68 / 12.29 / 1.36 | 330.98 / 313.73 / 308.01 |

Session admission would require accounting for graph storage, alternate state addresses, per-layer weights, partial rows and pointer updates. Capture only stable compute sequences on a dedicated stream. Keep host route validation, cancellation, publication, status checks, slot reuse and page ownership outside. Fall back before launch for unsupported geometry. Drain and roll back failed launches before retry. The ordinary path remains available for dynamic work.

## Reproduction

Build in a private VS 2022 x64 developer prompt (MSVC 14.43). Use the [GPU lease](../workspace/GPU_LEASE_PROTOCOL.md) separately for both runs. The benchmark has no model dependency.

~~~powershell
nvcc -O3 -std=c++20 -arch=sm_120 --use_fast_math -DBLACKWELL_Q4_DRAFTS -I"$Engine/src" -Xcompiler=/utf-8,/MD,/Zc:preprocessor "$Engine/research/perf/bench_q4_graphs.cu" -o bench.exe
.\bench.exe > graph2.log
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none --export=sqlite -o nsys2 .\bench.exe trace
python -B "$Engine/research/perf/read_q4_graphs.py" graph2.log nsys2.sqlite
~~~

Private evidence under Evidence/S01/e7fd084d2e314889be04a5f26cb4b402/w8/graphs includes graph2.log, nsys2.sqlite and results.txt. The earlier graph1 lacks the alternating direct control.

## Connected MoE capture

The separate S01 experiment at 5b9af65555b171021523d38bb7d50b7471103f3d captures the bank kernels and ordered scatters on the existing nonblocking compute stream. It keeps one executable per expert count from one to eight. Each call recaptures current pointers, row extents and bank descriptors. It instantiates on first use and updates the executable thereafter. Uploads, events, KV operations, route validation and status checks stay outside capture. Ordinary dispatch is mode zero. The test binary has no automatic fallback after an update failure.

One 4,096-token connected node trace per mode, matching prompt, traffic and final tokens. Intervals below are exclusive activity unions on the GPU or inclusive owner CPU API totals. They are different clocks of work within the same prefill and must not be added together.

| Measured quantity | Direct | Capture and update |
|---|---:|---:|
| GPU kernel count | 159,722 | 159,722 |
| Graph nodes executed | 0 | 58,162 |
| Graph launches | 0 | 4,518 |
| Direct kernels plus executable launches | 159,722 | 106,078 |
| Host kernel launch calls including capture | 159,722 | 159,722 |
| Kernel launch API ms | 702.24 | 576.22 |
| All launch, capture and graph API ms | 702.24 | 1,192.34 |
| Kernel union ms | 5,766.01 | 5,758.23 |
| Gap outside kernels, copies and clears ms | 788.65 | 838.22 |
| Expert DMA overlap with kernels | 68.15% | 67.53% |
| CLI TTFT ms | 7,410.08 | 7,463.22 |

Capture begin and end cost 11.33 ms combined, excluding captured launches. Eight instantiations took 74.71 ms, 4,510 updates took 429.60 ms, graph launches took 84.24 ms and graph destruction took 16.25 ms. Node tracing perturbs submission. See the [ordinary trials](wave8.md) for timings without tracing. At 12K the unprofiled graph run took 20.907 s versus 21.393 s direct on the same research binary. A 2.3% difference in one pair is too small to separate from observed run variation. The full graph session still lacks budget accounting and independent rollback and all-logit validation. Keep the graph experiment separate.

To reproduce use the experimental Release research CLI, set BW8_RING to 0 or 3 before each independent process and add --graph-nodes to the Golden q4_wave61.py --nsys invocation with --length 4096. Use [q4_graph_trace.py](../../scripts/q4_graph_trace.py) with the direct and graph result directories in that order. The ordinary Max-Plus reader requires one GPU operation per correlation and does not support captured nodes.
