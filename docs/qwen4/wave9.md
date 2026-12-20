# Wave 9 · Single-session Qwen4 decode

## Findings

**The observed limit changes with placement and history.** The fastest ordinary 128-token code turns reached 18.87 tok/s on both hybrid policies. With progress logging and statistics disabled, dynamic repeated at **16.87 and 16.89 tok/s**. This is the more defensible short-context planning rate. On the fixed fast-prefill plan, steady generation at 16K reached **9.71–10.16 tok/s** across three prompts. No test establishes an absolute hardware maximum. The highest combined dynamic replay here projects 23.23–26.11 tok/s under two different assumptions about release dependencies.

The leading short-context opportunity is to retain fast prefill while avoiding repeated staging of nonresident experts. At longer histories, page movement becomes a separate constraint. The experiments below isolate configurations already available. No arithmetic change, speculative decoding or new execution architecture was implemented.

## Connected measurements

A fresh CLI process loaded the checkpoint for each trial, then generated 128 tokens in one session. Input length includes chat formatting. Code requests an implementation and tests. Prose requests a magazine article from technical source material. Reasoning asks for an algorithm and proof over seeded records. These are one trajectory per cell. They vary in route locality, desktop load and timing. Rates below use 119 visible intervals per cell, excluding the first eight. The additional p95 column describes the code intervals only.

| Existing positions | Code ms / tok/s | Prose ms / tok/s | Reasoning ms / tok/s | Code p95 ms | Code ready s | Code TTFT s | Code first forward ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 75.63 / 13.22 | 78.00 / 12.82 | 77.58 / 12.89 | 81.80 | 15.77¹ | 1.433 | 84.12 |
| 1,024 | 81.26 / 12.31 | 81.79 / 12.23 | 75.36 / 13.27 | 89.52 | 19.28 | 1.882 | 91.86 |
| 4,096 | 83.12 / 12.03 | 103.27 / 9.68 | 87.38 / 11.44 | 91.01 | 15.89 | 7.567 | 100.13 |
| 8,192 | 98.09 / 10.19 | 100.94 / 9.91 | 94.45 / 10.59 | 110.25 | 17.43 | 15.493 | 107.79 |
| 16,384 | 100.52 / 9.95 | 98.42 / 10.16 | 102.99 / 9.71 | 111.64 | 15.95 | 36.220 | 135.67 |

¹ Launch to the first flushed input prompt, polled at 25 ms. The 128 code ready value comes from the matching plain repeat. This measures a cold process with potentially warm filesystem caches. TTFT excludes loading. In the 16K prose case the original log parser mistook a literal error marker inside the echoed input for a CLI error. The input hash, exact echoed text, clean return, 128 callback IDs, position and counters were verified before including the trial.

Expert uploads on code stayed within 450–465 MB per step. At 4K, 8K and 16K the separate profiles saw 8.58, 86.25 and 101.50 MB of KV payload H2D per step. At 16K, 87.15 MB came from prediction. Prediction occupied 20.28 ms of host time including 6.87 ms of event synchronization and 6.08 ms of async copy API time. It overlapped device work. The exact score and Top-K kernels together took only 0.178 ms. The compact attention kernel grew from 0.213 ms at 128 to 3.008 ms at 4K and 2.861 ms at 16K. GDN stayed near 4.46 ms, about 3.66 ms in projections and 0.58 ms in recurrence. HC cost about 3.3 ms and PLE about 0.10 ms of kernel time. Logical rates and launch geometry point to bandwidth pressure on large projections and latency sensitivity on narrow kernels. Counters do not establish a compute-bound stage.

### Placement at 128 positions

Full ordinary decode clock including first and final steps. The first column of rates includes low-cost callback recording. Plain disables diagnostic timing and progress, retaining token IDs. All compared output IDs match. The route diagnostic independently matched all 40,960 demands across the five original policy arms. It inflated latency by 14–26%, so its clocks are used only for conditional comparisons.

| Plan | TTFT s | Ordinary tok/s | Plain tok/s | GPU hit share of all requests | Expert H2D / D2H MB per token |
|---|---:|---:|---|---:|---:|
| Wave 8 wide late, RAM KV | 1.433 | 13.18 | 13.19 | 20.5% | 450.17 / 0 |
| Width 128, demand, 768 replicated, GPU KV | 1.514 | 15.47 | — | 52.3% | 270.33 / 0 |
| Width 128, demand, 768 exclusive, GPU KV | 2.366 | 12.22 | — | 52.3% | 270.33 / 270.33 |
| Width 128, demand, 1,024 replicated, GPU KV | 1.516 | 15.27 | 16.38, 13.45 | 57.8% | 238.74 / 0 |
| Serial GPU, exclusive | 10.572 | 12.53 | — | 52.3% | 270.17 / 270.17 |
| Serial CPU-first | 6.930 | 18.87 | 16.20, 16.46 | 0% | 0 / 0 |
| Serial dynamic | 6.885 | 18.87 | 16.87, 16.89 | 17.7% | 0 / 0 |

The 768-slot wide pair made precisely 19,555 uploads each. Exclusive ownership also made 19,555 saves. It cost 17.17 ms more per token on these runs. The separate exclusive trace reached 25.90 GB/s H2D and 27.31 GB/s D2H during copies, yet opposite directions overlapped by only 0.070 ms per step. In dynamic the remaining 82.3% of requests ran on CPU. Zero recorded GPU misses therefore does not mean all experts were resident.

The hybrid modes currently need serial prefill and do not support this wide long-context path. On the ordinary code runs, dynamic saved 2.92 s in 128 decode steps relative to Wave 8 wide but spent 5.45 s more to reach first selection. A short reply favored the wide path in total turn time. The measured dynamic advantage over the 1,024-slot GPU path is too variable for a general scheduler threshold.

### Matched 8,192-position code controls

Each row uses the same input and emitted the same 128 IDs. All kept 1,024-row prefill, GPU execution and replicated records. Only the stated option changed from the first row. Late streaming reserves 512 records for the two banks. Demand allocates no such banks. H2D below counts expert records only.

| Configuration | Persistent slots | Hit share | H2D MB / step | Prefill s | Full decode s | Full tok/s | Steady ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Late, 768 total, RAM KV | 256 | 18.02% | 464.20 | 15.492 | 12.559 | 10.19 | 98.09 |
| Demand | 768 | 36.62% | 358.89 | 30.168 | 10.603 | 12.07 | 82.80 |
| Late, 1,024 total | 512 | 44.27% | 315.58 | 14.875 | 10.233 | 12.51 | 79.87 |
| Late, 768 total, GPU KV | 256 | 18.02% | 464.20 | 15.422 | 10.497 | 12.19 | 81.73 |

The larger pool added 453 MB of device record capacity. It reduced uploads by 32% and improved full decode throughput by 22.7% in this pair. The 512 persistent slots after late prefill achieved more hits than 768 demand slots on this trajectory. Initial cache contents and replacement order matter. Converting the whole run to demand lost 14.68 s of prefill to save 1.96 s of decode. GPU KV saved 2.06 s of decode with identical expert traffic. Each treatment was measured once on a live desktop. The savings may overlap and are not additive. Neither a larger cache nor local KV has been validated against the 12K prefill gate or the full context grid here.

## Scope and comparison

One connected greedy chat turn on the RTX 5070 12 GB, Ryzen 5 7500F and 64 GiB RAM. Batch one throughout generation. The [541.56 prefill result](verification.md#integrated-release-results) measures 12,288 input positions with 1,024-row tiles, late uploads and a 64 MiB pool of RAM-backed KV replicas. The historical ~16.3 decode result came from a different, 52-position prompt with three 12-token replies, resets, width 128, 768 replicated demand slots and resident KV. One rate cannot be used to predict the other. See the paired [Golden evidence and runbook](../../../Golden/evidence/wave9/README.md) for all data, commands and limitations.

Engine dc683190844e2d22cbb2905a12da66132fa9aa7e and Golden 4a4c9fba8b640ef6672307ef3b308aaf5fee7fdc. Reused the pair manifest's Draft Release CLI at b76183c and the Wave 8 NVTX Research CLI at bad705f. The first differs from the requested Engine only in documentation. The second matches the requested src tree. The route diagnostic adds counters and NVTX in private build copies. Production arithmetic, source, configuration, kernel dispatch and quality thresholds are unchanged. The inherited upstream parity and 5/7 answer gate remain open. Transcript checks here test trajectory stability. Semantic quality requires the separate quality gate.

## Where the time goes

The [generation loop](../../src/core/q4_generation.h) samples from the preceding logits. The first choice uses the prefill result. Every sampled token is then forwarded, including the final one so the session can continue. TTFT ends at first selection. First decode measures the ensuing forward. The full CLI decode interval includes all selections, output handling and forward passes. Steady inter-token time uses visible callbacks after eight passes, omitting the unobserved last pass.

1. Copy 993,280 bytes of logits, check scores, select greedily and emit. Start the PLE reader and create provisional decoder state. Launch embedding and the first layer while the reader works. Join for PLE at layer 1.
2. Execute 40 layers. Hyper-connection reads feed 30 ordered GDN blocks and ten attention blocks. Attention projects QKV and index keys, scores four-row groups, selects exact Top-512 plus tail, resolves pages and attends. The RAM path can restore missing pages and predict additional ones. Residual joins feed the next projection.
3. At each MoE, retrieve eight IDs and scores. The host sorts IDs and preserves original ranks for scatter. A cache miss requires last-use protection, an optional exclusive victim save, pinned staging, upload and an event before consumption. Publish only after the terminal upload. In hybrid execution the owner also sends input to CPU, forks team jobs, issues GPU work, joins the workers, sends their outputs back and checks GPU status. The ordered scatter and shared expert join precede the residual.
4. Finish the last mixer and vocabulary projection, commit KV and recurrent state, then select the next token. Driver queues can overlap work inside a forward. The next selection still needs its predecessor's logits.

### Critical path in profiled milliseconds

These are mutually exclusive contributions on one longest path per token, averaged over interior steps. Wide uses ten code steps at 128 positions with the Wave 8 plan. Fast uses eight with 1,024 demand slots and GPU KV. Dynamic uses 18 with 768 exclusive slots and four one-thread CPU teams. Long uses eight at 16,384 positions on the Wave 8 plan. All traces include instrumentation. See Golden rank.json for all 40 layer contributions, individual path files for slack and the offline viewer for intervals.

| Winning service | Wide | Fast | Dynamic | Long |
|---|---:|---:|---:|---:|
| Device start residual, excluding expert copies | 58.81 | 48.82 | 21.08 | 73.04 |
| Expert copy start residual | 2.73 | 1.20 | 0 | 2.37 |
| Expert H2D | 2.19 | 1.00 | 0 | 1.94 |
| Other H2D including KV | 0.03 | 0.03 | 0.13 | 6.09 |
| CPU record staging | 3.19 | 1.46 | 0 | 3.13 |
| CPU expert work | 0 | 0 | 15.32 | 0 |
| GPU routed experts | 7.51 | 7.76 | 0 | 7.46 |
| GDN including projections | 4.47 | 4.32 | 4.48 | 4.32 |
| QSA including projections | 1.52 | 1.69 | 1.71 | 3.90 |
| Hyper-connections | 3.31 | 3.24 | 3.28 | 3.23 |
| Logits | 1.61 | 1.75 | 1.71 | 1.79 |
| Sync return tails | 2.67 | 1.64 | 3.11 | 2.41 |
| Remaining owner work, waits, kernels and copies | 3.55 | 3.05 | 4.25 | 4.26 |
| **Total** | **91.59** | **75.97** | **55.06** | **113.93** |

Across 40 layers the average contribution per individual layer ranges from 1.88 to 2.93 ms on wide, 1.33 to 2.31 on fast, 0.89 to 1.55 on dynamic and 1.73 to 4.79 on long. Rounding can affect the final hundredth of a millisecond.

A device start residual is time from the latest modeled prerequisite until execution. It can contain missing driver dependencies, later CPU submission, actual scheduling delays, trace overhead or contention. The explicit WDDM trace attempt required administrator privileges. Nsight disabled that channel. Packet delays and OS descheduling therefore remain unresolved. Wide has 52.27 ms per step outside this process's GPU kernels, copies and clears. A residual in one stream can overlap activity on another. Observed CPU staging occupies 30.92 ms, including 17.64 ms with no device work. The GPU launch APIs occupy 21.90 ms across 5,464 launches and asynchronous clears occupy 4.64 ms across 2,362 calls. None of these inclusive totals should be added to the table.

On dynamic, 40.85 ms has no process GPU activity. The CPU works in many of those intervals. Worker spans intersect 18.67 ms of owner waiting per step in the 19-forward expert audit. Almost all GPU expert work overlaps workers. The 18-step replay gives a median worker float near 70 µs and GPU expert float near 467 µs. Every GPU expert kernel has positive slack here. Faster worker service brings the next GPU or owner dependency onto the path.

### What constrains throughput

Each forward requests 320 routed expert records across 40 layers. The [streaming allocation](../../src/core/moe_storage.cpp) subtracts two 256-record banks from 768 slots. **256 persistent slots remain**. On the 128-position code run, 4,897 distinct layer-expert pairs appeared in 40,960 demands. Half of repeat requests crossed at least about 479 distinct intervening keys. The full set of 10,240 aligned records needs 18.12 GB. Even this turn's observed set needs 8.67 GB in addition to 5.65 GB of device model weights.

| Resource | Bound under stated assumptions | Observation |
|---|---|---|
| PCIe 4 ×16 | 31.51 GB/s per direction before packet overhead. At 450.17 MB of wide expert uploads per token this implies at least 14.29 ms or at most 70.0 tok/s from the link alone. Prior same-size isolated H2D reached 27.92 GB/s. | Wide measured 25.99 GB/s during record DMA and 5.24 across its shorter profile. Fast measured 26.57 active and 3.48 over the window. |
| GPU weight reads | 672.048 GB/s peak. One 566.23 MB pass over routed expert weights would require 0.843 ms. Three 2048 × 512 matrices give 3.56 useful FLOP/B at batch one. | Native GEMV equivalents were 110.13 GB/s and 391.6 GFLOP/s. Full routed expert kernels averaged 23.55 µs per expert, about 7.54 ms per forward. |
| CPU expert teams | Assuming two populated 64-bit channels at the reported 3,600 MT/s, 57.6 GB/s theoretical. A single 566.23 MB pass would take 9.83 ms. | Four one-thread AVX-512 teams reached 18.76 GB/s in CPU-first worker windows. Job time occupied 85.8% of those windows and 41.4% of whole diagnostic steps. |
| Dense BF16 | GEMV gives about one useful FLOP per weight byte. A 248,320 × 2,048 output projection reads 1.017 GB assuming one pass. | Logits reached about 633 GB/s and GDN projections 553 GB/s on the short capture. HC GEMVs reached about 256 GB/s. |

These logical weight rates assume a single pass and exclude extra traffic and cache effects. No hardware counters measured DRAM bytes or peak arithmetic utilization in these connected runs. The driver reports a Gen4 ×16 link. DMA reaches a large share of the isolated rate while active. It spends little time active because routing must resolve, records must be staged, and short consumers and fences separate transfers. The rate ceilings in the table apply to individual resources. They cannot be combined by summing reciprocal rates.

For placement, the conditional median dispatch difference versus CPU-first favored the replicated GPU by 145 µs for eight hits. One miss reduced that advantage to 6.7 µs. Two misses favored CPU-first by 126 µs. Exclusive GPU lost 128 µs at just one miss. These are matched route strata in the separate diagnostic. Shared expert submission falls inside the CPU interval and just before the GPU interval. Job distribution across four teams matters. These measurements guide experiments and do not establish a dispatch rule.

### Counterfactual throughput

Tokens/s from the reciprocal of mean replay time. Each intervention changes costs and recomputes every maximum, holding resource order, routes and placement fixed. No speedup is applied to an ordinary wall clock. Each column has a different measured baseline.

| Intervention | Wide | Fast | Dynamic | Long |
|---|---:|---:|---:|---:|
| Profile observed | 10.92 | 13.16 | 18.16 | 8.78 |
| Perfect residency for GPU demand | 11.94 | 13.81 | 18.16 | 9.35 |
| Zero expert DMA service | 11.18 | 13.34 | 18.16 | 8.93 |
| Double PCIe bandwidth | 11.05 | 13.25 | 18.18 | 8.97 |
| Double CPU expert speed | 10.92 | 13.16 | 21.07 | 8.78 |
| Double GPU expert speed | 11.30 | 13.78 | 18.16 | 9.03 |
| Double QSA and GDN | 11.28 | 13.70 | 19.25 | 9.10 |
| Zero unmarked owner gaps | 10.98 | 13.22 | 18.58 | 8.84 |
| Zero device release residuals | 13.03 | 16.59 | 21.63 | 11.03 |
| Zero owner and device release gaps | 13.96 | 18.28 | 22.92 | 12.87 |
| Combined | 12.23 | 14.80 | 23.23 | 9.86 |
| Combined with perfect GPU residency | 13.05 | 15.34 | 23.23 | 10.33 |

Zero expert DMA removes physical migration service, retaining release and staging. Perfect residency also removes attributed staging, publication, expert copy API and release residuals, keeping conservative event edges. Hybrid already has no migrations. Moving its CPU experts to GPU would require a new schedule. Double PCIe preserves 1 µs per copy where available. Owner gaps include some useful unmarked work. The combined case removes those gaps and doubles worker, routed GPU, QSA, GDN, staging and link speeds.

In a second model, a device delay over 20 µs spanning a later owner API return is split at that return. The extra predecessor represents a possible submission dependency. Under this assumption perfect residency saves 24.91 ms on wide instead of 7.84 ms. Dynamic combined reaches 26.11 instead of 23.23 tok/s. Neither estimate is a measured optimized rate. This sensitivity makes direct placement and submission controls more informative than assigning every idle interval to a single cause.

## Validation and confidence

The complete 12-step wide trace reconstructed 1,113.195 ms against 1,113.213 ms on the independent CLI decode clock. On six portable graphs spanning 62 steps and 2,440,176 nodes, an independent reverse solver agreed on all 1,984 comparisons across two release models. Each chain and layer partition sums to its window. The maximum absolute discrepancy between a matched interior step and its callback interval was 0.133 ms rounded up. Both solvers inherit the extracted dependencies, including delays required to close the observed schedule. This validates accounting. It cannot prove the cause of the residuals.

A separate 128-token scoped capture of the fast plan put passes 97–104 at 73.892 ms in replay and 73.893 ms between callbacks. Ordinary execution on those passes took 66.052 ms. Device start residuals excluding expert copies still contributed 46.40 ms, routed experts 7.83 ms and GDN 4.32 ms. Across all six matched windows the profiles ran 2.14–17.68% slower than their ordinary counterparts. Use the plain and ordinary controls to budget real turns. Use replay to choose the next controlled experiment.

The [verification audit](../../../Golden/evidence/wave9/verify.md) describes the clock boundaries. The [runbook](../../../Golden/evidence/wave9/README.md) regenerates the interactive CPU, GPU and copy timeline, per-node slack CSV and scenario rankings from sanitized local fixtures. All 46 accepted trials passed geometry, fallback and common-prefix checks. CLI wall time peaked at 70.21 seconds including load. Two serial GPU exports lost CUPTI records and were excluded. The exclusive trace instead uses width 128 with GPU KV. All throughput comparisons here concern a single active user generating one token at a time.

## Wave 9.1 implementation priorities

1. **Keep the fast prefill schedule and test the transition to decode.** First repeat the existing 1,024-slot late control wherever memory admission permits. Compare it with the original 768-slot plan. Then prototype returning the two streaming banks to the demand cache after the final prefill events drain. Keep validated persistent tags, invalidate unproven bank contents and preserve last-use barriers, pinned lifetimes, publication and rollback. Drain and restore banks safely when the next user message arrives. Measure transition latency, first decode, hit share, staged bytes and whole-turn time. The 8K results favor this test. They do not predict the new cache contents.
2. **Measure the KV tradeoff at a fixed memory budget.** Cross the same expert allocations with local KV or bounded RAM replicas at 4K, 8K and 16K. Track useful predictions, copies completed before use, evictions, p95 and allocation headroom. Fall back to the admitted plan on pressure. Test limiting prediction only if the demand fault penalty stays below the saved host and copy time.
3. **Test hybrid execution after wide prefill separately.** Current hybrid control timings include serial prefill. Validate ownership and exact scatter order through the transition before comparing worker counts, locality or missing-expert placement. Measure pinned input waits, worker bandwidth and critical join time. Twofold CPU service was the strongest individual compute intervention on dynamic. One miss was already near the measured replicated GPU crossover.
4. **Isolate submission costs before pursuing fusion.** Compare direct issue to fixed-address GDN graph replay, including update and validation cost. Next measure record-pointer patching for routed experts and check whether redundant clears can be removed with identical sticky errors. Attribute packet delays with an authorized WDDM capture if available. Defer persistent kernels and link-only changes. The measured routing boundaries and low exposed DMA give little support for either as the first intervention.

Interleave fresh baseline and candidate runs with at least three repeats per prompt and length. Report median, p95, TTFT, total turn time and matched output IDs. Recheck the 12,288-position fast-prefill workload against 541.56 tokens/s under identical conditions. Reject regressions outside repeated control variability, unsafe memory admission, changed arithmetic, fallback, state divergence or weakened numerical and answer gates. Include continuation, reset, interrupted upload and failure recovery. These are proposed tests for the next wave. No runtime change was made here.
