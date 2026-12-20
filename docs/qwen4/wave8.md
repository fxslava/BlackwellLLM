# Wave 8 connected prefill and runtime overhead

**542.25 tokens/s** at 12,288 tokens on the local RTX 5070. The ordinary Release draft passed the 500 tokens/s threshold in all three trials. This result applies to one strict late-streamed workload. The default configuration stays unchanged. Upstream parity and the [quality gate](../workspace/NUMERICAL_ACCEPTANCE.md) remain open.

[Submission diagnosis](dma-submission.md) · [Expert layouts](bank-layouts.md) · [Asynchronous pipeline](async-pipeline.md) · [CUDA Graphs](cuda-graphs.md) · [Allocations](allocations.md) · [Replay](pipeline-replay.md)

The [develop reproduction](verification.md#integrated-release-results) uses fresh Release builds and the same benchmark protocol.

## Connected benchmark

Natural source code formatted to exactly 12 × 1,024 rows, context 12,320. One session, greedy generation, reference attention and overflow, strict BF16 model arithmetic, replicated GPU experts, late uploads, 768 fixed slots, 2,048 asynchronous RAM-backed KV slots with 64 MiB payload. Windows WDDM, CUDA 13.2, SM120, Release, drafts enabled. Ordinary timings exclude model load and profiler. Each process owns the GPU through exit and releases its model. Times below are in seconds. Runs are in execution order after the historical control.

| Build and trial | Prefill | Tokens/s | TTFT | Bank wait |
|---|---:|---:|---:|---:|
| [Wave 7 historical](wave7.md) | 29.400 | 417.96 | — | — |
| Wave 8 p1 | 23.592 | 520.86 | 23.592 | 0.305 |
| Wave 7 ref | 31.123 | 394.82 | 31.124 | 7.032 |
| Wave 8 p2 | 22.661 | 542.25 | 22.661 | 0.178 |
| Wave 8 p3 | 22.428 | 547.89 | 22.428 | 0.131 |

The candidate median saves **6.739 s** against the historical median and **8.462 s** against the interleaved control. The threshold is 24.576 s. Variation between processes exceeds several small experimental differences. Avoid attributing the full change to one intervention. The streaming plan uploaded 217,436,651,520 bytes including 190,526,034,688 useful bytes. The two generated IDs 3793 and 13, EOS, position, input hash, routing traffic, KV payload, predictions and faults matched. The frozen fast decode test uses a separate production plan. Its three rates were 16.73, 16.55 and 16.65 tokens/s with exact transcripts, compared with medians of 16.29 in Wave 7 and 16.22 in Wave 5.

## What changed in InferenceSession

~~~mermaid
flowchart LR
  A[Owner submits layer and router] --> B[Wait on legacy stream]
  B --> C[Read IDs and probabilities]
  C --> D[Validate and permute routes]
  W[Worker waits for last use] --> P[Pack eight records in a free pinned half]
  P --> H[Enqueue H2D and record reuse event]
  H -->|more bursts| P
  H -->|bank ready| J[Expert compute]
  D --> J
  J --> S[Ordered scatter and status]
~~~

* [Router wait](../../src/core/q4_wide_moe.inl) at 810a8e7. Drain the legacy stream before the first blocking router copy in streamed wide execution. The caller still validates every rank. Worker copies can now submit during this wait. The [controlled two-thread test](dma-submission.md) reproduced the stall with an otherwise empty transfer queue. Neither pinning the destination alone nor a pageable asynchronous read removed it.
* [PLE](../../src/core/q4_forward.h) at 1612711. Use the existing causal kernel in slices up to 64 rows when the tile has at least 64 rows. For the primary run this reduces status reads from 12,288 to 192. Each slice produces nine history rows and advances the provisional state once. Smaller tiles and one-token decode keep their original ordering. The [4K profiles](pipeline-replay.md) measured 8.060 s after the router fix and 7.811 s after slicing. A separate unprofiled 12K run before workspace reuse took 24.082 s.
* [Workspace](../../src/core/q4_session.h) through 3f8c483. Reuse 98,304 bytes of route arrays, 131,072 bytes of hash rows at width 1,024 and a reserved 128-character lookup key plus terminator. The host plan increases from 2,281,856 to 2,511,361 bytes. A synchronous callback borrows its capture. No worker retains the key or route workspace. The reader drains before reuse on success and failure. Device workspace and pinned staging are unchanged. Keep both host halves, two alternating GPU banks, KV dependencies, slot fences and specialized decode.

The runtime makes no new selection, precision or quantization choices. [Allocation measurements](allocations.md) support reduced heap churn. They explain only milliseconds of elapsed time.

## Primary Nsight profile and Max-Plus reconstruction

Measured on a separate research build. The replay follows observed CPU issue order, submission times, worker creation and join, stream order, event generations, slot ownership and transfer serialization. Residual time closes gaps to observed device starts. Each row assigns time to one winning predecessor at a join. An exposed chain segment can become hidden after a change. Each counterfactual reruns the whole graph.

| Seconds on one winning chain | Wave 7 | Wave 8 |
|---|---:|---:|
| Transfer release residual | 12.500 | 1.739 |
| Packing | 6.544 | 1.670 |
| Expert H2D | 3.748 | 1.034 |
| MoE | 1.174 | 6.035 |
| GDN | 0.154 | 4.451 |
| Hyper-connection read | 0.553 | 2.385 |
| PLE | 0.593 | 0.071 |
| Attention kernel | 0.900 | 0.902 |
| QKV projections | 0.645 | 0.635 |
| Indexer score and selection | 0.087 | 0.087 |
| KV lookup and pack | 0.153 | 0.149 |
| KV and descriptor DMA | 0.077 | 0.080 |
| Other device release residual | 2.014 | 2.437 |
| Host launches | 0.139 | 0.153 |
| Other work | 0.774 | 0.665 |
| Reconstructed wall | 30.052 | 22.494 |

The CLI reported 22.494110 s, within 0.263 ms of replay. All 480 banks were present. There were 60 link ordering inversions. The replay preserves their timestamps without adding backward dependencies. This checks accounting on one capture. It cannot validate predictions on unseen schedules.

| Measured activity | Wave 7 | Wave 8 |
|---|---:|---:|
| Outside kernels, copies and clears, s | 6.974 | 2.453 |
| Kernel union, s | 17.979 | 17.391 |
| Worker packing, s | 12.853 | 12.859 |
| Owner wait for banks, s | 6.082 | 0.237 |
| Expert bytes | 217,436,651,520 | 217,436,651,520 |
| Expert GB/s during copies | 27.69 | 27.59 |
| Expert overlap | 36.72% | 67.99% |
| Expert outside kernels, s | 4.969 | 2.523 |
| KV bytes including descriptors | 2,566,778,880 | 2,566,778,880 |
| KV GB/s including descriptors | 21.96 | 21.27 |
| KV overlap including descriptors | 5.07% | 4.54% |
| KV outside kernels including descriptors, s | 0.111 | 0.115 |

Expert DMA overlapped kernels for 5.358 of 7.880 s. KV overlapped for 5.476 of 120.683 ms, entirely on predictive H2D. Total MoE and GDN device time was 7.174 and 4.758 s respectively. More of this work is now on the winning chain because the worker finishes earlier. Overlap measures the fraction of copy-active time intersecting device kernels. Time outside kernels can coincide with CPU work or other activity. The matched kernel duration differences under expert and KV traffic were +1.78% and +0.81%. These associations do not isolate contention from scheduling.

Of the transfer release residual, 0.060 s fell inside issuing APIs, down from 5.621 s. 0.05 ms of the expert portion coincided with blocking router reads, previously 5,535.29 ms. Among 15,360 pinned bursts, 12 issuing calls reached 1 ms, down from 356. The trace found 0 instances of reuse before the previous transfer completed. WDDM packet scheduling and CPU descheduling are unresolved.

### Counterfactuals on the new trace

Projected savings in milliseconds. Use the [pipeline model](pipeline-replay.md) for definitions. The joint case halves expert issue time, expert release residuals and pack service. It also retains 25% of eligible launch cost and 50% of associated kernel gaps. Actual graph measurements are separate.

| Change | Projected ms saved |
|---|---:|
| Joint producer and graph | 1,413.17 |
| Graph launch and gaps | 827.75 |
| Perfect transfer issue | 608.71 |
| Free expert DMA | 499.61 |
| Producer issue and packing | 404.92 |
| Double link bandwidth | 382.39 |
| Halve expert issue costs | 345.00 |
| Remove packing | 301.19 |
| Halve packing | 299.74 |
| Free KV DMA | 77.39 |
| Host graph launch alone | 4.22 |

Doubling expert bandwidth after the joint intervention adds only 92.53 ms. Do not sum isolated benefits. Prioritize a bounded trial of stable GDN submission and device gaps, then remeasure exposed transfer and packing costs. Dynamic MoE capture still rebuilds each command sequence. Any future graph must charge storage, keep status and publication outside capture, retain ordinary fallback, and pass the same cancellation and bytewise checks.

## Controlled alternatives

One unprofiled process per cell on the **same experimental research binary**. Modes ran 0, 1, 2, 3 at 4K and 3, 0, 2, 1 at 12K. The 12K direct run itself outperformed the ordinary three-run median. Compare within this table. No confidence interval is available from a single pair.

| Mode | 4K tokens/s | 12K tokens/s | 12K TTFT s | 12K worker wait s | Decision |
|---|---:|---:|---:|---:|---|
| 0 · eight records × two slots | 542.97 | 574.39 | 21.393 | 0.161 | Keep |
| 1 · eight records × three slots | 553.26 | 548.00 | 22.424 | 0.130 | Reject extra pinned slot |
| 2 · query after each event | 556.88 | 565.94 | 21.713 | 0.108 | Reject query |
| 3 · capture streamed MoE | 573.62 | 587.74 | 20.907 | 0.257 | Experimental |

The query and third slot reduced worker waits but both lost time at 12K. The third slot also increased pinned admission from 60,640,772 to 74,796,804 bytes. A [registered whole layer](bank-layouts.md) would take 452,993,024 bytes under a 100,663,296-byte total pinned cap. Contiguous pageable uploads occupied the worker in CUDA, and a second representation would duplicate host weights. The [persistent split producer](async-pipeline.md) and adaptive queue did not consistently beat the best single-worker fixture. Keep demand staging available for decode. The [graph experiment](cuda-graphs.md#connected-moe-capture) reproduced connected output and traffic but increased CPU API cost when traced. Test stable GDN addresses before pursuing dynamic MoE capture.

## Verification and reproduction

Use the [Release build recipe](verification.md) with paired Golden sources. The ordinary draft was built from Engine 3f8c483 and Golden 926c511. The research build used bad705f and e3fd5b3, adding the diagnostic history read and comparison. Later commits cover offline tools and reporting. Always use separate fresh output directories. Run each process to exit before starting another. Use the [GPU lease](../workspace/GPU_LEASE_PROTOCOL.md) for direct executables. The Python drivers acquire their own lease.

Set $E and $G to the Engine and Golden roots, $P to a private evidence directory and $model to the read-only checkpoint. Set $plain, $research and $ref to the corresponding blackwell_llm.exe paths and $nsys to the Nsight Systems executable. The Wave 7 checkpoint is 0f82130 with 926c511. Run the following in a fresh PowerShell shell.

~~~powershell
$driver="$G/scripts/q4_wave61.py"
python -B $driver $E $plain $model "$P/p1"
python -B $driver $E $ref $model "$P/ref"
python -B $driver $E $plain $model "$P/p2"
python -B $driver $E $plain $model "$P/p3"
python -B "$G/scripts/q4_wave55_connected.py" $plain $model "$P/fast" --fast-only
python -B $driver $E $research $model "$P/profile" --nsys $nsys
$T="$P/profile"
python -B "$E/scripts/q4_replay.py" "$T/turn.sqlite" --trial "$T/turn.json" --joint 25 25 55 40 --pipeline 50 50 25 50 > "$T/replay.json"
python -B "$E/scripts/q4_dma_attribution.py" "$T/turn.sqlite" "$T/replay.json"
python -B "$E/scripts/q4_gaps.py" "$T/turn.sqlite" --replay "$T/replay.json" --dma
python -B "$G/scripts/q4_wave7_check.py" "$P/ref" $T "$P/p1" "$P/p2" "$P/p3"
python -B "$E/scripts/test_q4_replay.py"
~~~

The profiler exports at process exit. Analyze the single wave3.prefill interval. Use --length 4096 for smoke trials. For alternatives build Engine 5b9af65 with research enabled, set BW8_RING to the numeric mode for each separate process and run the same driver. Compare result directories with Golden scripts/q4_wave8_check.py followed by 4096 or 12288 and the list of directories. Use --graph-nodes only for the node comparison. Reserve --memory-audit for a dedicated diagnostic capture.

Follow the [Wave 7 lifecycle recipe](wave7.md#numerical-and-lifecycle-gates) twice. Set capacity 384 with width 64, then capacity 4100 with width 128. Each compares 82 rows to width-eight demand execution. The 67-row call splits at a physical boundary in the first case and within a tile in the second. Both use GPU KV for the byte comparison. The pressure trials exercise asynchronous RAM KV and validate the visible transcript and traffic. They do not compare every 12K activation.

Use the draft validation and integration filters in Golden evidence/wave8/verification.json. The draft Golden filters cover Q4Integrated.* and Synthetic/Q4Projection.*. For Compute Sanitizer use each of memcheck, initcheck and synccheck with --error-exitcode 91 and --gtest_filter=Q4BankCuda.*:Q4WideCuda.*:Q4CudaPle.*:Q4CudaMigration.Replica* on validation_tests.exe. These checks cover selected kernels and ownership transitions. Whole-session sanitizer coverage remains open.

Paired summaries live in Golden evidence/wave8. Private artifacts under Evidence/S01/e7fd084d2e314889be04a5f26cb4b402/w8 include the experimental builds' logs, p1/ref/p2/p3, fast, profile, fence4, slice4, slice12, ring0–3, long0–3, trace0, trace3 and the six workstream directories. The handoff records binary directories and recovery bundles.

### Regression matrix

| Gate | Local result |
|---|---|
| Draft validation and integration | 352 and 13 passed |
| Connected Golden | Eight Q4Integrated cases passed, including eviction and cancelled turn |
| Synthetic projection | Three passed |
| Research Golden | Both wide lifecycle plans passed bytewise, including committed PLE history after both rollback paths |
| Compute Sanitizer | 11 cases each under memcheck, initcheck and synccheck, zero errors |
| Offline | Five replay and 14 Golden tests passed |
| Fast decode | All three frozen trajectories matched |
| Primary | Three of three ordinary runs above 500 tokens/s, complete profiled replay |
