# Wave 15 · Predictive expert prefetching

**Keep the Wave 14 control.** Future knowledge unlocked 53.22 tok/s at 128 tokens on the RTX 5070. The best offline predictor family, deployed with a training-only cutoff and one upload per eligible target, averaged 43.92 tok/s. The same binary without forecasting averaged 45.00. The 50 tok/s research target was reached only with oracle knowledge.

| Context | Control | Oracle +2 | Predictor only | Real +2 | Oracle saved ms/token | Real saved ms/token | Oracle rate gain recovered |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 | 45.00 | 53.22 | 45.04 | 43.92 | 3.430 | −0.541 | −13.09% |
| 4,096 | 37.33 | 43.21 | 37.16 | 36.78 | 3.643 | −0.400 | −9.30% |
| 8,192 | 27.71 | 30.55 | 27.71 | 27.24 | 3.349 | −0.623 | −16.43% |
| 16,384 | 25.79 | 27.73 | 25.91 | 25.55 | 2.730 | −0.356 | −12.16% |

Rates are mean CLI decode tok/s for three interleaved repetitions of four fixed prompts. The comparison uses one ordinary Release executable and 128 generated IDs per context, greedy BF16, native graphs 31, fusion 7095, 1,213 slots, 2,048 RAM KV slots, wide prefill and permanent pinned experts. The short baseline repeated the earlier 45.10 tok/s within 0.10 tok/s. The oracle won all 12 pairs. Its short runs were 54.04, 53.62 and 52.01. Real prefetch lost all three short pairs and eight of twelve overall. Rate gain recovery is (real − baseline) / (oracle − baseline). A negative value denotes regression. The full timings, order, per-run digests and pooled callback p95 are in Golden.

At 128, ranking without speculative transfers saved an average 0.015 ms/token against the control, with paired differences ranging from −0.696 to +0.583 ms. The gate and host work have measurable service cost, but these three runs do not resolve a stable net predictor-only effect. Enabling transfers on top of the predictor cost 0.557 ms/token on average. Increasing coverage by sending low-confidence experts runs into the same H2D link needed for demand.

## What the oracle bought

The trajectory contains 40 ordered Top-8 routes per generated token, including the final forward. The short control missed 11,487 of 40,960 requested experts, a 71.96% hit rate. All 5,120 sorted expert sets agreed with the frozen Wave 10 trace. For each of the four prompts the recorder wrote the eight ranked IDs, a pre-demand bitmap and the 2,048 FP32 inputs to the gate. The oracle reads only the stored IDs. It checks every actual route in rank order and aborts on disagreement. It never substitutes a score, drops a router, suppresses computation or adds cache space. The prediction is for layer L + h of the same token. The first h layers have no source. This gives a measured ceiling for this scheduler and horizon, without claiming a bound on a different execution schedule.

The short diagnostic sweep below used the same pre-GPU-predictor executable for all horizons. It generated 128 IDs and logged every layer. The physical measurements in the last columns come from separate matched Nsight captures of the final comparison code, with 12 interior steps per arm. See Golden evidence/wave15 for the raw observations.

| Shared lookahead | Single screen tok/s | Demand copies | Timely miss coverage | Zero demand layers | Profile expert DMA overlapping kernels | Profile idle ms | Profile path saved ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 52.26 | 494 | 2.76% | 97.75% | 37.48% | 2.726 | 2.766 |
| 2 | 53.91 | 837 | 89.31% | 95.06% | 42.73% | 2.149 | 4.146 |
| 3 | 47.57 | 1,151 | 90.25% | 92.64% | 41.86% | 2.053 | 4.013 |
| 6 | 52.85 | 2,074 | 82.44% | 85.49% | 39.50% | 2.007 | 3.919 |

One layer saved the most demand calls. It missed the early projection on 10,684 of 11,001 uploads. The missing expert group could still consume these records after the transfer fence. Waiting for two layers cut late reuse to 409 of 10,677. At three and six every admitted transfer met the projection deadline. More layers also lost the chance to prefetch a larger prefix and exposed more intervening evictions. The one-shot three-layer rate is weaker than its profile suggests. We chose two for the full matrix because it had the best short screen and the largest measured path reduction. These screens cannot establish a stable ordering between nearby horizons.

The measured control took 23.996 ms in the profile. A fixed-DAG counterfactual removing all expert copy service saves 6.059 ms, leaving 17.937 ms or 55.75 steps/s in that instrumented model. That hypothetical removes real PCIe cost and is only a sensitivity. The two-layer oracle actually spent 6.940 ms transferring experts, with 2.965 ms overlapping kernels. The control spent 6.823 ms transferring experts, with 0.687 ms overlapping kernels. The oracle reduced winning DMA service by 5.183 ms, from 6.681 ms to 1.498 ms including speculation. Its end-to-end Max-Plus path fell by 4.146 ms. Only 0.666 ms more would disappear by zeroing all DMA service on that new fitted path. Exposed host and device releases, joins and compute still count.

## Predictions on held-out documents

We trained on 18 documents and held out four LongBench examples plus the code prompt. This is a routing study on generated continuations of short excerpts. It does not evaluate LongBench answer quality. The 1,152 training and 384 evaluation tokens yielded 61,440 layer rows. The target mask in the offline comparison assumes instantaneous transfer and no interference. It can expose intervening evictions at horizons greater than one. Only the connected runs measure admission, deadlines and pollution.

| Predictor | +1 P/R at one | +2 P/R at one | +2 P/R at eight |
|---|---:|---:|---:|
| Oracle | 100 / 34.90 | 100 / 33.93 | 100 / 92.63 |
| Training frequency | 7.18 / 2.90 | 7.18 / 2.82 | 4.71 / 14.81 |
| Recency | 4.42 / 1.78 | 4.42 / 1.74 | 4.12 / 12.95 |
| Transition | 20.24 / 8.16 | 17.63 / 6.92 | 10.76 / 33.80 |
| Linear | 26.47 / 10.67 | 25.37 / 9.96 | 12.14 / 38.16 |
| MLP | 24.47 / 9.86 | 24.00 / 9.43 | 11.40 / 35.81 |
| Linear + frequency | 22.12 / 8.91 | 21.23 / 8.34 | 11.14 / 34.99 |
| Future gate | 45.94 / 18.52 | 34.48 / 13.54 | 15.10 / 47.46 |
| Future gate with cutoff | 61.13 / 14.28 | 51.70 / 8.95 | 37.15 / 17.87 |

P/R gives precision and recall in percent. All budgets and four horizons appear in Golden tables.md. The future gate was strongest at budget one. A training-only confidence threshold allowed abstention. The short H1 hardware run covered 14.56% of baseline misses, yet only 0.10% met the projection check. H2 covered 8.97%, all timely. We chose H2 with a cap of one for the primary real comparison. The threshold is a heuristic optimized for a fixed cost ratio. Choosing the family after observing held-out scores makes this exploratory model selection.

## Runtime and accounting

The engine owner submits speculation immediately after enqueuing the current demand group and its last-use events. One nonblocking transfer FIFO keeps current demand ahead of speculation. Subsequent demand cannot preempt an issued burst. The transfer source is the permanent pinned 18,119,720,960-byte bank. The 1,213 existing slots occupy 2,146,408,352 bytes in either layout. New requests skip resident or in-flight keys, protect current readers and outstanding predictions, and wait on the old slot generation. A slot lease covers the upload through the target group. The projection checks its event once. A late rank joins the missing phase through the same FIFO. Unused predictions lose their lease, retaining the overwrite fence. Abort drains pending readers and uploads before rebuilding the committed prefix. An explicit reset advances the oracle origin. Recovery rewinds to that origin.

The future gate uses a captured BF16 projection into a permanent 1,024-byte tail of the mapped route row. Its weights belong to the future layer. The original gate still executes on its original input. The existing route visibility event publishes both outputs. CPU ranking and thresholding then operate on the forecast only. No nodes are updated. The CPU linear and MLP screens read the first 128 coordinates through a captured copy. The full recorder reads 2,048. Dry mode evaluates the same predictor and nonresident selection without filling slots.

The 32-slot partition kept the total budget constant by excluding those destinations from ordinary victim selection. It did not promote successful predictions into the ordinary region. The oracle then refetched so many records that it issued 38,912 speculative and 332 demand copies, moving 69.44 GB versus 20.37 GB shared. Its diagnostic rate fell to 39.14 tok/s. The calibrated real predictor lost 659 baseline hits and retained 201 former misses with dedicated slots. With shared slots those counts were eight and zero. These results reject this particular static partition. They leave promotion and dynamic reservation untested.

The two-layer real profile used 0.143 ms GPU projection, 0.044 ms CPU ranking, 0.260 ms dispatch and 0.018 ms of projection queries per step. These intervals can overlap other work. It covered 10.13% of baseline misses before projection and eliminated new demand DMA in 14.58% of layers, against 11.04% in the control. It sent 19.08 speculative records per step, serving 10.67 early and wasting 8.42. Total traced H2D rose from 186.39 to 201.43 MB per step. Of speculative service only 4.65% overlapped kernels. Free H2D totaled 16.08 ms across the step, but much of it was unavailable at the prediction's issue time. GPU inactivity fell from 3.902 to 3.023 ms. The path shortened by 0.510 ms, including only 0.187 ms over predictor-only. This one capture overstates the benefit observed in the plain comparison.

## What overprediction cost on the RTX 5070

The 128-token connected screens log all proposals. With two layers of lead and no confidence threshold, the native future gate raised timely coverage from 13.41% at budget one to 33.61% at four and 41.66% at eight. Precision fell from 31.66% to 19.91% and 13.88%. At eight, the engine issued 38,912 speculative copies. Of these, 4,828 arrived early for selected experts, 574 arrived late and 33,510 went unused. Another 6,205 records still needed demand DMA. The screen lost 120 baseline hits. Expert traffic rose from 20.33 GB in the control to 79.83 GB, or approximately 20.77 GB/s averaged over decode. The physical control copy rate during expert transfers was about 27.3 GB/s. A gap somewhere in a step cannot help an earlier layer that already exhausted its lead time. Throughput fell from 42.59 at budget one to 33.30 at eight.

The calibrated two-layer gate sent 2,155 records over 128 tokens. It served 1,030 early and wasted 1,125. Demand fell from 11,487 to 10,465, but total expert traffic grew by 2.00 GB. In the same single-screen protocol with a budget of one, the transition model served 542 early, frequency 177 and recency 217. The linear model served 616, the MLP 597 and the hybrid 460. Each ungated method sent 4,864 records. At this operating point a faster predictor alone cannot remove the cost of those unused transfers.

## Checks and boundaries

All matched generations reproduce the ordered Wave 14 output hashes. Replay preserves the live router, scores and expert accumulation order. The new synthetic test checks resident and in-flight duplicates, a deferred error with uploads outstanding, retry, bytewise results and both layouts. The targeted validation suite passed 142 tests. The baseline, real predictor and oracle recovered the same cancellation transcript at position 144, including continuation, retry and reset. The 12,288-token wide gate returned 3793, 13 and EOS with physical width 1,024. Measured prefill was 558.37 tok/s baseline, 584.43 real and 555.05 oracle in one run each. No prefill optimization claim follows. Across the eight node captures there were zero graph updates in 96 interior steps.

Use Golden evidence/wave15/README.md for the executable revision map, reproduction commands, trace formats, thresholds and private-data boundary. The principal limits are one desktop RTX 5070, short training samples, one benchmark corpus and three timing rounds. Longer evaluation prompts share prefixes. One-step availability, the query deadline and final GPU completion are different measures. No changes were promoted to defaults.
