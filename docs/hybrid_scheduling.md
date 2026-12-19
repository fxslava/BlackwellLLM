# Wave 1 scheduling calibration

Use actual router IDs only. Prefer GPU hits and reject unsafe leases before starting either branch. No overlapping rows can enter the decoder. Availability is sampled once, so an unavailable team contributes no capacity. In the first design only the current row can queue a second job on a team. Equal-size cold experts are exchangeable under this immediate latency model. Enumerate c = 0 through the eligible CPU count and give the lowest admissible IDs to CPU, preserving sorted order within each branch. Break ties in favor of fewer CPU jobs. Compare against c = 0, c = all eligible, and c capped at four.

For each median and tail scenario estimate host submission H as resident count times hit plus the first free misses times upload plus the remaining misses times swap, plus one terminal wait for any migration. Include publication within swap. CPU completion C includes queued waves, activation preparation and dispatch. With activation D, return U and GPU status S, predict D + max(H + S, max(C,H) + U). Drop D and the second branch for GPU-only, H and S for CPU-only. This models the dependency on host publication before the return enqueue. Common router, shared and ordered scatter costs cancel. Minimize three times median scenario plus one tail scenario. This is a conservative ranking heuristic, not a statistical P95 prediction.

## Evidence in microseconds

Run Golden scripts/q4_hybrid_costs.py out/hybrid-async.sqlite against the baseline. P50/P95 host intervals measured on warm rows except free uploads from the first repeat after prefill. Each interval ends at the rank's last-use event submission. The intervals include staging and kernel submission. Do not separately add DMA or kernels.

| Component | Samples | P50 | P95 |
|---|---:|---:|---:|
| Hit | 2424 | 56.71 | 81.00 |
| Free upload | 704 | 185.84 | 229.53 |
| Swap before publication | 1416 | 226.55 | 306.23 |
| Publication per eviction | 219 batches | 89.00 | 106.75 |
| Terminal upload wait | 219 | 148.75 | 213.78 |
| Status wait | 480 | 135.87 | 251.98 |

The connected probe supplies 31/44 for activation and an approximate 25/30 return allowance. The local Golden out/probe.cpp repeatedly called 8fd24fc cpu::expert (automatic AVX-512, /O2 /fp:precise) on a rotating 64-record synthetic bank using four persistent barrier-synchronized threads. Three runs of 201 timed iterations after 20 warmups gave median-of-run P50/P95 for counts 1..8 of 227/334, 237/352, 303/538, 254/492, 434/599, 446/621, 447/673, 452/700. The offline model pools the noisy third entry with the fourth. It excludes leases, actual Team submission, different arithmetic modes and simultaneous DMA. Prior 8fd24fc DMA measurements show a small bandwidth loss under four workers. Recheck under connected load before relying on this table.

Build Golden scripts/q4_hybrid_oracle.cpp with MSVC 14.43 /std:c++20 /O2 /EHsc. The full 256-mask search, count search and stopping at the first non-improvement took 260.0, 26.7 and 25.4 ns respectively (median of three runs of 300,000 deterministic inputs, decision only). All agreed across 256 masks x 9 free capacities under this calibration. Count search stays exact across wave discontinuities for little extra cost. This provisional model can collapse to CPU-first. Measure assignment distributions and compare with CPU-first under connected workloads before attributing benefit to dynamic scheduling. These are calibration results only.
