# Joint replay of kernels, scheduling and expert transfers

[Wave 6.1 trace and methodology](critical-path.md) · [Capture recipe](verification.md) · [Replay implementation](../../scripts/q4_replay.py)

The GPU can execute useful kernels, wait for an earlier submission or wait for weights on the same timeline. Shortening one branch may cause a previously hidden producer to win the next join. The exposure test changes one cost at a time **within each candidate schedule**.

## Reproduce

From the Engine tree, point the commands below at a verified Nsight Systems export and the CLI timing JSON from the same process. Capture the whole short process and analyze only the prefill range. Use a fresh profile for each changed implementation.

~~~powershell
python -B scripts/test_q4_replay.py
python -B scripts/q4_replay.py "$trace/turn.sqlite" --trial "$trace/turn.json" --joint 25 25 55 40
~~~

Arguments are integer percentages of original cost **retained**, in order of device release gap, device memset, MoE including router, and GDN. For example, 55 preserves 55% of each MoE kernel duration. The first cost covers non-KV and non-expert-DMA launch residuals. KV DMA, expert DMA release delays, CPU scheduling, packing, launch calls, synchronization tails, FIFO dependencies and event generations retain their recorded service or ordering. This experiment holds the operation graph fixed. Grouping and fusion also change the graph, so validate predictions on new traces.

Each row in `projections` repeats Max-Plus recurrence with three expert H2D costs. First use the recorded duration. Next double bandwidth above a 1 µs per-copy floor. Finally remove the full expert H2D duration, retaining host and release costs. The latter two columns below give the decrease in prefill time **relative to that row**. A copy can intersect no useful computation and still have slack before its consumer. The replay measures exposure through dependencies. It cannot establish how resizing launches affects driver contention.

## Baseline sensitivity

The original 12,288-token trace was captured at 1,024 rows, 64 MiB asynchronous KV, late expert streaming and strict attention. The stock replay's measured fields and prior sensitivities agree exactly with Golden evidence/wave61/replay.json. All changed-cost rows below are projections on that trace. Times are milliseconds.

| Profile | Prefill | Saved vs baseline | Expert 2× saving | Expert exposure |
|---|---:|---:|---:|---:|
| Recorded | 46,395.205 | 0 | 0 | 0 |
| Zero non-transfer gaps | 34,816.388 | 11,578.816 | 126.375 | 209.166 |
| Keep 25% of resets | 45,369.284 | 1,025.920 | 10.220 | 10.220 |
| Keep 55% of MoE | 40,095.138 | 6,300.067 | 75.483 | 150.222 |
| Keep 40% of GDN | 41,043.158 | 5,352.046 | 47.137 | 92.282 |
| Gaps and resets at 25% | 36,383.726 | 10,011.479 | 91.053 | 173.183 |
| MoE at 55%, GDN at 40% | 34,744.000 | 11,651.205 | 78.953 | 157.873 |
| Joint 25/25/55/40 | 26,492.124 | 19,903.081 | 553.736 | 949.252 |
| Joint 0/25/55/40 | 25,123.191 | 21,272.014 | 595.258 | 1,126.128 |

**Eliminating gaps exposes expert transfers.** Removing only gaps makes 209 ms of 7,822 ms of recorded service recoverable by deleting expert copies. Changing all four costs exposes 949 ms. Adding independent scheduling and compute savings would overstate the joint gain by 1.760 s. The joint projection yields 463.84 tokens/s. Even its zero-gap variant reaches 489.11 tokens/s, below the 500 target. This leaves room for fewer submissions, reduced worker staging and faster remaining projections. Each changes the assumed schedule.

## Connected 4,096-token checks

The three ablations used the same pressure configuration and independently checked 72,478,883,840 expert bytes, 160 bank joins and four transactions each. Each row incorporates the preceding change. These single profiled runs establish path changes. Their clocks can vary under CPU load. Compare like lengths only.

| Change and Engine revision | CLI prefill ms | Replay ms | Idle ms | Expert overlap | Exposed expert ms |
|---|---:|---:|---:|---:|---:|
| Narrow resets cacdff6b3284 | 15,260.418 | 15,257.365 | 3,261.578 | 35.41% | 0 |
| Ordered carry 2a0accf26842 | 14,050.146 | 14,049.928 | 3,171.040 | 34.48% | 0 |
| Grouped streamed banks c49a7d63867e | 12,321.663 | 12,321.385 | 3,858.102 | 29.73% | 1,089.174 |

| Chain component in ms | Narrow resets | Ordered carry | Grouped banks |
|---|---:|---:|---:|
| MoE | 4,942.434 | 4,943.127 | 159.940 |
| GDN | 3,201.160 | 2,090.780 | 68.829 |
| Non-transfer release gaps | 4,673.746 | 4,560.751 | 692.687 |
| Memsets | 55.579 | 55.690 | 1.760 |
| Bank packing | 0 | 0 | 3,360.656 |
| DMA release gaps | 71.432 | 76.824 | 5,198.086 |
| Expert DMA | 0 | 0 | 1,273.437 |

On the reset trace use --joint 25 25 55 66. The GDN estimate retains 66% because recurrence accounted for 3.562 of 9.274 seconds and the isolated 64-row kernel took 88.789 versus 782.939 µs. The GDN-only replay gives 14,234.644 ms, 1.31% above the carry CLI time. The joint replay gives 9,727.223 ms, 21.1% below grouped execution. The worker became limiting. Device MoE still took 2,422.957 ms and GDN 2,119.940 ms even though little of either appeared on the winning chain. Bank wait time increased from 169 to 3,190 ms. The host worker spent 2,915 ms in non-sync CUDA APIs versus 202 ms before batching.

## First 12,288-token check under CPU load

The [quiet repeat](wave7.md) is the primary Wave 7 profile. This earlier capture coincided with CPU compilation and offline replay.

With the panel optimization included (Engine eae83c01a457), the prefill range measured 34,598.451 ms and the CLI reported 34,598.738 ms. The original joint projection underestimated measured time by 8.107 s (23.4%). Expert DMA exposure reached 3.295 s, over triple the projection. The new winning chain includes 13.931 s of DMA release delays, 8.521 s of packing and 3.703 s of direct expert copy service. Release delays include driver and submission timing. In particular, a copy can start during or after an API call. The replay starts eligibility at API entry and keeps the remaining delay as a residual. For 404 copy-lane inversions the tool retains timing without a backwards edge.

On that updated graph, repeating the joint percentages saves 1.783 s. Removing host bank packing alone saves 4.086 s, perfect DMA issue saves 3.430 s, and removing non-transfer release gaps alone saves 1.850 s. Each is a separate sensitivity. The [subsequent controlled test](dma-submission.md) identified blocking router reads as a cause of delayed submission. Use the [new replay](pipeline-replay.md) for the changed schedule.

For archived evidence use the Wave 6.1 bounded trace and Wave 7 reset4, carry4, bank4 and panel12 turn.sqlite and turn.json pairs. Their JSON replays are in the Wave 7 path directory and panel12/replay.json. The forecast replay uses reset4 with GDN at 66%.
