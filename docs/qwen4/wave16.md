# Wave 16 | Exact CPU routing and hybrid expert execution

**Keep the Wave 14 max14 GPU plan.** On this RTX 5070, adaptive CPU placement was the fastest hybrid option at every length. It lost all 12 paired comparisons against the GPU control. None of the eight deployable experiments recovered any of the oracle gain. No default, cache size, weight precision or sampling policy changed.

## Matched ordinary decode

Means in tokens per second. One Release executable ran three interleaved rounds per arm, each with the same four prompt prefixes and 128 generated IDs per context. The first run of the preserved Wave 15 executable separately reproduced 44.99 tok/s and 53.22 tok/s at 128, against the historical means of 45.00 and 53.22. That diagnostic is excluded from the following comparison. The earlier real predictor's 43.92 is historical only.

| Assignment | 128 | 4K | 8K | 16K |
|---|---:|---:|---:|---:|
| A · GPU | 46.22 | 37.28 | 27.86 | 26.29 |
| Oracle +2 | 54.23 | 44.72 | 31.57 | 29.09 |
| A · up to one CPU miss | 34.58 | 29.95 | 23.71 | 22.21 |
| A · up to two | 33.14 | 29.25 | 23.06 | 21.82 |
| A · up to three | 30.58 | 27.33 | 22.25 | 20.75 |
| A · up to four | 28.83 | 25.83 | 21.41 | 20.12 |
| A · adaptive | 40.31 | 33.88 | 25.87 | 24.27 |
| B · GPU projection, CPU Top-K | 38.68 | 32.97 | 25.26 | 23.55 |
| C · CPU projection and Top-K | 36.06 | 31.01 | 24.28 | 22.92 |
| D · C with one CPU miss | 32.86 | 28.40 | 22.70 | 20.83 |

| Context | A ms/token | Oracle ms/token | Adaptive ms/token | Adaptive cost ms | Rate gain recovered |
|---|---:|---:|---:|---:|---:|
| 128 | 21.64 | 18.45 | 24.81 | 3.169 | −73.8% |
| 4,096 | 26.83 | 22.36 | 29.51 | 2.681 | −45.7% |
| 8,192 | 35.90 | 31.67 | 38.65 | 2.752 | −53.5% |
| 16,384 | 38.05 | 34.38 | 41.20 | 3.153 | −71.9% |

Recovery divides the candidate's difference from A by the oracle's difference from A, using mean rates before display rounding. Negative values denote regressions. At 128 the three GPU runs ranged from 45.83 to 46.67 and adaptive from 40.15 to 40.59. Oracle knowledge won 12/12. This is one shared-prefix corpus on a desktop GPU. It does not characterize unrelated prompts, concurrent users or other host interconnects.

## Why the oracle wins

The MLP hyper-connection collapse first produces a valid 2,048-float hidden row. A projects the BF16 router, ranks eight logits, publishes unrounded scores in mapped memory and looks up the projected directory. The owner queues score rounding, shared work and resident experts before waiting on route visibility. It validates the preceding group, sorts by expert ID while carrying rank, protects hits and selects victims. An incoming transfer must wait for the victim's last-use generation. After the last DMA and producer inputs, the expert stream executes the missing subset, scatters all eight rows in order and records last use. The producer waits for the terminal generation before the residual merge. The next visibility fence covers deferred status. The final layer joins explicitly.

Oracle +2 uses the same execution dependencies. It inserts actual recorded future IDs two layers ahead after current demand submission. No weights or scores come from the trace. Every current rank must match. A ready forecast moves execution to the early resident subset. A late one still supplies its original readiness dependency to the terminal subset. Only new demand pays for another upload. A measured oracle is conditional on this lookahead and cache.

In the 12 interior short steps per arm, the Max-Plus recurrence adds each service to the latest predecessor finish. The fit includes host order, graph nodes, streams, copy direction, generation-matched events, worker forks, joins and residual release gaps. Backtracking one chain avoids charging a blocked owner and the work it awaited twice. The short control spent 19.600 ms inside synchronization calls, but only 0.203 ms of synchronization tail lay on the winning chain. Changing the graph can switch winners.

| Mean per step, ms | A | Oracle +2 | One CPU miss | Adaptive |
|---|---:|---:|---:|---:|
| Fitted wall | 24.118 | 19.832 | 33.668 | 29.038 |
| Critical-path saving vs A | 0 | 4.286 | −9.550 | −4.920 |
| Kernels active | 13.893 | 13.505 | 13.193 | 13.404 |
| No compute kernel | 10.225 | 6.327 | 20.475 | 15.635 |
| Kernel and DMA overlap | 0.817 | 2.933 | 0.031 | 0.429 |
| Entire device inactive in trace | 3.852 | 2.132 | 14.300 | 9.053 |
| Winning expert DMA | 6.819 | 1.638 | 5.683 | 6.588 |
| Winning CPU expert service | 0 | 0 | 1.881 | 0.381 |
| Saving if weight DMA service were zero | 6.123 | 0.700 | 5.307 | 5.462 |

Kernel coverage measures elapsed intervals, not SM utilization. The compute complement includes periods of active copying. Full idle excludes the union of kernels, copies and clears. All activity here is limited to the captured process. Mapped stores and other clients are outside copy-engine accounting.

**Physical transfers dominate the baseline.** Zeroing routing plus all measured host gaps, synchronization tails and expert submission APIs saved 0.860 ms in the refitted control. Zeroing only physical weight transfer service saved 6.123 ms. Zeroing only fitted expert release saved 1.198 ms. These separate edits cannot be summed. After oracle prefetch, zero DMA saves only 0.700 ms. Ordinary throughput takes precedence over profile wall time.

## CPU routing and the first upload

B asynchronously copies 256 GPU logits. C copies the hidden row as soon as the hyper-connection produces it and keeps all 40 BF16 gate matrices in host RAM. The CPU reproduces 32 ordered FMA chains, shuffle-down reduction and nearest-even BF16 rounding. Both select by descending finite logits with lower-ID ties, use the CPU inverse directory and submit actual misses without waiting for GPU normalization. C returns its 256 logits. GPU Top-K runs as a score calculation and rank check to preserve CUDA exponential, reduction and probability rounding exactly. B and C only move the scheduling decision to the CPU. The normal score path remains a dependency of accumulation.

The shared graph is submitted before the visibility wait. The scoring and residency graph follows the CPU decision and demand submission. The first pilot detected that the next layer could overwrite the host directory before this later graph read it. Moving directory refresh behind the existing input fence removed the race. A mismatch in ranked IDs or projected slots rejects the group before publication.

| Mean µs | A | B | C | D |
|---|---:|---:|---:|---:|
| Hidden to host visibility | 14.48 | 52.97 | 43.90 | 49.00 |
| CPU route service | — | 1.69 | 25.90 | 27.27 |
| Hidden to decision | 6.08 | 63.03 | 77.32 | 86.70 |
| Decision to first demand DMA | 55.33 | 50.36 | 47.61 | 68.29 |
| Hidden to first demand DMA | 61.42 | 113.25 | 125.14 | 155.27 |
| Earlier first DMA on matched layers | — | 8/427 | 6/427 | 4/361 |

The A handoff after Top-K averaged 8.40 µs across layers. On demand layers 11.20 µs elapsed from visibility to the first upload API and 35.73 µs from API entry to physical start. B and C spent only 0.62 and 0.58 µs on physical input D2H but waited 40.04 and 37.26 µs for that copy to start after the producing kernel. Matched first uploads moved **later** by 51.83, 63.72 and 91.73 µs for B, C and D. All 1,440 CPU decisions missed overlap with the actual shared kernels despite independent submission. No single WDDM cause is established.

## Placement, contention and return cost

CPU-selected experts read immutable pinned replicas with no eviction, VRAM publication or weight upload. One 8,192-byte input is captured per enabled layer before the hit count is available, even on an all-hit row. Each selected result returns only an 8,192-byte down row. Persistent workers use the existing native NVFP4 quantizer, AVX-512 projections and BF16 boundaries. GPU readers remain protected through the final scatter. If the team has already finished, the owner consumes readiness inline. Otherwise a CUDA host function joins only worker state on the expert stream. This introduces a stream dependency and callback cost but no new blocking owner wait in the steady loop. The subset and single ordered scatter use the existing native bindings. No graph nodes are updated.

For one CPU miss, the 128-token diagnostic assigned 4,739 rows to CPU. The number of uploads fell from 11,487 to 8,289, saving 5.66 GB. Skipped cache insertions changed later hits. Counting every assigned record as an avoided upload would overstate the saving. Up to four saved 15.41 GB yet had the lowest mean short rate. In the one-miss profile, CPU service overlapped 2.926 ms of weight DMA and 1.323 ms of resident work per token. Transfers intersecting workers averaged 66.36 µs vs 65.34 µs otherwise. This small observational difference includes selection effects. No hardware DRAM counter was used.

| CPU cap | Full-size batches | Ready by GPU dependency | CPU service µs | Removing last k DMA µs |
|---|---:|---:|---:|---:|
| 1 | 464 | 310 (66.8%) | 187 | 54 |
| 2 | 449 | 156 (34.7%) | 299 | 121 |
| 3 | 433 | 35 (8.1%) | 404 | 189 |
| 4 | 416 | 7 (1.7%) | 444 | 259 |

Each row uses only batches that reached the specified cap. Readiness is evaluated before callback wake-up, from the latest stream and launch dependency. It excludes result transfer and scatter. The final column is a separate baseline replay over layers with at least k misses. It removes the last k physical transfers and recomputes all maxima. The detailed table also removes the complete missing GPU batch when no misses remain. A partial batch can have nearly unchanged kernel cost, so no fractional GPU speedup is assumed.

With one CPU miss, input and result copies occupied just 0.024 and 0.056 ms per step. Winning release gaps before those copies and the scatter were 1.578, 1.408 and 2.094 ms respectively. The callback release contributed another 1.463 ms. One chain included 1.881 ms of worker service, yet removing worker service alone saved only 0.483 ms after recomputing maxima. Improving SIMD alone cannot close this gap. At four misses the CPU service sensitivity grew to 7.756 ms.

The six-worker screen had the best median of 173 µs and effective record throughput of 9.25 GB/s. One worker needed 300 µs median. Five workers with affinity reached 179 µs median but 802 µs p95. The matched matrix retained five unpinned workers. Worker ranges include coordination, barriers and possible descheduling.

Adaptive mode checks team availability and considers only actual misses. The previous token's FIFO has drained through the route dependency. The outstanding same-layer burst supplies the backlog. The heuristic prices a record at 76 µs, a remaining GPU subset at 34 µs, independent work at 80 µs and return overhead at 18 + 4k µs. It probes eligible batch sizes and updates worker costs with an eighth-weight moving average. These priors approximate service and underestimate graph release and callback cost. In the short audit the first single-row sample cost 1,209 µs and was never revisited. The selected policy then used mostly pairs. Cold-start sensitivity and omitted future cache cost are material limitations. This research policy should stay off.

## Controls and checks

Use the fixed replicated GPU configuration, 1,213 slots, fusion 7095, graphs 31, 2,048 asynchronous RAM KV slots, BF16, pinned storage and 1,024-wide prefill. Keep drafts enabled only in the experimental build.

- Leave all BW16 variables unset for ordinary execution. `BW16_ROUTE=A|B|C` and `BW16_CPU=0|1|2|3|4|auto` are independent. D combines C and 1. Forecasting is rejected on Wave 16 paths except for nonpredictive baseline logging.
- `BW16_WORKERS` accepts 1–12. `BW16_AFFINITY=1` spreads over physical cores before SMT siblings. AVX-512 capability is required for CPU projection and experts.
- `BW16_LOG` records per-layer masks and timings. `BW16_AUDIT` records ranked IDs and raw score bits and verifies CPU gate logits against the GPU. Neither option was used for plain timing. The 15 short audits have identical 5,120-packet digests. Both C and D checked every logit.
- The paired Golden directory `evidence/wave16` contains all 120 ordinary turns as timings and hashes, the profile ledgers, interactive gold-template Gantt, validation, tables and reproduction commands. All 15,360 plain IDs matched the frozen control with the same positions and EOS. GPU, hybrid, adaptive and combined transcripts each covered continuation, cancellation at position 144, rollback, retry and reset. The 12,288-token wide gate returned 3793, 13 and EOS at physical width 1,024. Worker tests cover invalid scales, retries, bytewise down-row equality and ordered mixed scatter. These are internal equivalence checks.

## Longer-context captures

Separate 14-ID captures at each length used the same research executable. The table gives mean milliseconds for the 12 interior selection windows of each configuration. No KV spill DAG was fitted for longer contexts. The exported 480-step ledger includes H2D, D2H, D2D, expert counts, bytes and worker intersections across all ten configurations.

| Context | A no kernels | A fully idle | A DMA overlap | Oracle no kernels | Adaptive no kernels |
|---|---:|---:|---:|---:|---:|
| 128 | 10.225 | 3.852 | 0.817 | 6.327 | 15.635 |
| 4K | 12.848 | 5.276 | 0.530 | 8.514 | 17.348 |
| 8K | 25.297 | 14.473 | 1.323 | 22.347 | 29.897 |
| 16K | 29.851 | 17.555 | 1.151 | 26.895 | 34.684 |

At 8K the adaptive capture even uploaded 4.13 MB more expert weights per token than the matched GPU control. At 16K it avoided 6.49 MB yet still lost throughput. A shorter queue of immediate demand misses cannot guarantee fewer future uploads.

The initial validation suite passed 145 tests. The final run passed all 147 including two further GPU comparisons for native CPU projection, stable ties and rejection of nonfinite logits. The original operational and oracle code paths remain available with every new switch unset.
