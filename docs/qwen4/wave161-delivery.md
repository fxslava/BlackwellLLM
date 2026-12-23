# Wave 16.1 GPU-initiated expert delivery

The exact production NVFP4 bank arithmetic is shared by all arms. These are isolated opt-in draft experiments. The default pinned max14 plan still uses its existing Copy Engine path.

## Mechanisms

[Magnitude's routed_stage_host.cu, 7f98448](https://github.com/magnitudedev/magnitude/blob/7f984480c106209c931dda3147b29d2a6db31754/inference/engine/kernels/kernels/cuda/routed_stage_host.cu) classifies a routed row into device hits, staged host records and residual host work. Its streaming CUDA copy combines coalesced 128-bit reads with four independent loads. It also supports direct reads in a separate execution mode. Our implementation uses these ideas with Blackwell's own record layout, CUDA Graph structure and single-owner replica policy. There is no dependency on Magnitude's runtime.

Use `BW161_DELIVERY` with the fixed pinned GPU plan. Keep Wave 16 CPU switches unset and leave forecasting disabled or on baseline.

- `sm` reserves up to eight empty slots before publishing the residency projection. Live pending destinations are excluded. Existing policy chooses any necessary retirements. The Top-8 lookup compacts missing IDs on the device and binds them to these slots. The captured SM kernel moves exactly 1,769,504 bytes per miss from immutable mapped weights via aligned vector loads. There is no per-miss CPU copy submission. Unused reservations reduce usable cache capacity until reused.
- `direct` places mapped pointers in the producer's compact bank alongside VRAM hits. GPU projection reads scales, gate, up and down directly. Resident arithmetic, expert order, BF16 conversion and ordered scatter are unchanged. No misses are admitted to VRAM. A cold start can therefore stay entirely cold.
- `promote` computes the same way, but a second consecutive route to an expert at the same layer also schedules asynchronous Copy Engine promotion. The current computation still reads mapped memory. The common join includes the promotion, and the next step can use the published replica. This deliberately measures the cost of reading a popular record twice.
- `adaptive` reserves three slots and tries direct at one miss, SM at two or three and Copy Engine at four or more. This fixed rule is a hypothesis tested against the individual controls.

Mapped source addresses are resolved at initialization. The producer FIFO publishes a compact descriptor in VRAM and the original mapped visibility event still validates the route. SM delivery runs before resident computation in the integrated graph. The original input fence covers the SM writes and the early arithmetic before missing work or scatter. No graph node arguments are updated. The CPU still validates routes, enforces cache transactions and submits the continuation. On an all-mapped group an otherwise unused upload event covers the common join. Any failure discards provisional outputs and cancellation drains the streams and resets replica state.

The validation case `Q4BankCuda.GpuResidencyMatchesOrderedDecodeAndPropagatesEarlyErrors` poisons missing VRAM rows, compares the complete ordered down and scattered outputs bytewise, injects a bad mapped scale and retries after repair.

## Isolated hardware sweep

Build `scripts/q4_delivery.cu` with the command in its header. Under the GPU lease, pass a binary file of eight consecutive padded model records, a separate 2048-float activation file and 100 repetitions. Redirect stdout to `delivery.csv`. The harness uses the production CUDA translation unit and a permuted eight-way ID publication kernel. The routing decision is fixed to control miss count, with an intentionally warm VRAM working set. Five warmups precede 100 samples for each combination. The final output of each arm is checked bitwise against the VRAM reference, and all staged bytes are compared with the host records. The warm-only arm is omitted when all eight rows are missing. This gives 12,700 measured iterations.

Median microseconds from GPU ID publication through the last down row, excluding final scatter. All concurrent arms isolate the warm and cold scratch spaces. The owner submits ordinary H2D copies after a route event in the first column. The graph CE control has fixed copy addresses known before routing. The adaptive harness picks its graph at the controlled count. In the engine the lookup itself chooses the path.

| Misses | CE owner | CE graph | SM 64 CTAs | SM 8 CTAs | Direct | Adaptive |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 214.48 | 206.61 | 128.64 | 94.85 | 190.69 | 192.78 |
| 2 | 283.26 | 275.34 | 202.77 | 197.10 | 389.23 | 202.67 |
| 3 | 341.50 | 340.75 | 268.42 | 255.60 | 538.06 | 268.48 |
| 4 | 422.29 | 418.77 | 337.33 | 330.11 | 764.26 | 420.74 |
| 5 | 491.55 | 491.22 | 389.12 | 390.54 | 911.66 | 483.22 |
| 6 | 575.73 | 548.48 | 464.75 | 463.94 | 1200.74 | 556.42 |
| 7 | 621.63 | 613.78 | 537.25 | 534.88 | 1306.61 | 626.69 |
| 8 | 749.06 | 687.92 | 602.58 | 607.09 | 1705.84 | 690.77 |

SM staging won at every tested count in this harness. Direct beat both CE controls at one miss and lost from two onward. It never beat the best SM arm. One-miss medians at 8, 32, 64 and 128 CTAs per expert were 94.85, 118.24, 128.64 and 129.46 µs. At 64 CTAs the 1, 2, 4 and 8 independent vector loads per thread produced 113.81, 121.63, 128.64 and 129.44 µs. Streaming loads at depth four took 128.83 µs. At eight misses the default SM arm reached 26.06 effective GB/s, versus 8.31 GB/s for direct including arithmetic. These are payload rates. There were no bus transaction counters in these captures.

There was substantial contention. Seven resident rows alone took 51.68 µs. The same span with one concurrent cold record rose to 77.98 µs with 8 SM CTAs, 111.82 µs with 64 CTAs and 142.82 µs in the direct arm. At one miss the 64-CTA serial variant took 137.49 µs overall compared with 128.64 µs concurrent. Summing coincident time would overstate the benefit. The CPU cost of issuing the copy sequence and join after the owner fence had medians 16.65, 17.80 and 15.50 µs at one, two and three misses.

Timing uses GPU globaltimer probes. The SM and direct first-access measurements sample one designated CTA ahead of the first vector or scale load. Copy-engine markers bracket the dispatch and include scheduling delays. For example, at one miss the owner pre-copy GPU marker ran at 65.49 µs and the SM load probe at 10.62 µs. Marker intersections are elapsed spans, and the integrated CUPTI activity measurements below distinguish actual GPU work. Neither method identifies the first PCIe transaction on the wire.

## Integrated physical measurements

The instrumented 128-token prompt yielded fourteen decode tokens per capture, 560 ordered router-to-scatter intervals each. The parser pairs each GPU activity with its CUDA API correlation ID and checks counts against the projected hit masks. The two arms have slightly different evictions, so comparisons by observed miss count below use independent groups. Times are medians in µs. “Start” measures router completion to the first expert Copy Engine DMA or the start of the SM staging kernel. “Busy” counts the sum of physical activity durations. “Span” runs from router completion through ordered scatter.

| Misses | CE / SM samples | CE start | SM start | CE busy | SM busy | CE span | SM span |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 / 126 | 37.07 | 19.65 | 65.51 | 71.89 | 158.16 | 180.40 |
| 2 | 96 / 93 | 44.80 | 19.78 | 129.86 | 137.12 | 236.48 | 244.96 |
| 3 | 96 / 97 | 50.85 | 20.26 | 196.21 | 204.83 | 318.04 | 313.70 |
| 4 | 62 / 65 | 59.17 | 20.10 | 262.56 | 272.20 | 397.25 | 381.12 |
| 5 | 31 / 32 | 79.81 | 20.80 | 329.57 | 341.44 | 492.33 | 451.76 |
| 6 | 21 / 21 | 76.13 | 20.77 | 397.73 | 405.96 | 565.00 | 514.02 |
| 7 | 17 / 17 | 79.33 | 22.18 | 464.87 | 475.21 | 643.24 | 583.08 |
| 8 | 56 / 56 | 73.97 | 23.23 | 527.45 | 543.64 | 711.18 | 644.70 |

- Use the clean repeated CE capture, `repeat`. The first instrumented baseline coincided with a validation build. Its matched router-to-scatter spans were a median 53.92 µs longer than the clean repeat. That confounder reverses the finding for small miss counts.
- CE submitted 1,704 expert transfers. SM delivered 1,716 misses without any expert H2D memcpy. Median physical payload rates on nonempty rows were 26.97 and 25.87 GB/s respectively. SM had earlier starts despite slower transfer.
- Across 507 nonempty rows in each arm, start p50/p95/p99 was 52.83/104.16/144.39 µs for CE and 20.42/25.02/201.70 µs for SM. The first CE call began a median 17.70 µs after routing. A further median 29.02 µs elapsed from its return to GPU copy start. The equivalent SM graph launch began a median 446.02 µs before routing. This bypasses one host submission dependency under WDDM. Scheduling within a submitted graph and delays on subsequent launches remain. The API intervals alone cannot attribute a gap to a particular driver or OS component.
- At one, two and three misses CE work overlapped resident kernels by 39.25, 25.75 and 14.80 µs at p50. The median interval between the end of those kernels and copy completion was 26.74, 105.25 and 183.47 µs. Integrated SM transfer runs first and has zero overlap with resident work. Its whole busy interval is exposed even though `exposed_after_early_us`, the transfer tail following the resident phase, is zero. At one miss the post-join gap before cold computation was 35.07 µs for CE and 11.97 µs for SM. SM's one-miss p95 span regressed to 478.50 µs versus CE's 291.75 µs.
- Pairing by token, layer, exact hit mask and ordered expert IDs retained 552 of 560 samples. SM finished sooner in 261 matched pairs. At one through eight misses, median paired savings were −22.26, −10.11, +2.96, +17.18, +38.75, +50.85, +58.05 and +63.33 µs. The median crossover was three. Mean savings only became positive at six. Overall paired savings were −1.81 µs at p50 and −13.24 µs on average. This explains why the isolated win does not justify changing the default.
- All 4,480 direct-only ranks stayed cold with zero expert copies. The lookup kernel that also fetches the six mapped scalar factors started a median 0.16 µs after the router. Bulk scale and weight work started after 21.22 µs. The median span reached 1,613.14 µs at 8.98 effective GB/s including arithmetic. Direct lost all 56 matched all-cold pairs.

- Asynchronous promotion moved 581 records over the copy engine in 296 groups and achieved 1,515 hits. Copy Engine intervals overlapped mapped arithmetic for 176.35 of 176.55 ms. This is physical concurrency with shared PCIe traffic. The median router-through-scatter span remained 1,183.36 µs. Promotion lost 95 of 98 exact route-mask pairs against clean CE.
- Adaptive issued 1,117 CE transfers in 192 groups, staged 503 records over SMs and executed 124 directly. The direct one-miss choice cost a median 100.93 µs versus CE on paired rows. Overall the rule lost 315 of 506 pairs, with median savings of −6.59 µs. The data favor CE for small bursts. A more selective large-burst SM policy would need a separate end-to-end test before admission.

## Decode and reproduction

The early plain 128-prompt / 128-generated screen on a single build (SHA-256 prefix `2827240b`) measured 40.79 tokens/s for SM, 12.48 for direct, 24.12 for promotion and 41.85 for adaptive. All four emitted exactly the same 128 IDs as the subsequent baseline. Use the separate matched plain matrix for comparisons against controls. All delivery profiles used one research build (prefix `448144ee`) and agreed with the 14-token reference. Profiling adds substantial overhead.

After the parent captures the private inputs, run the following from the engine root for all p50, p95 and p99 metrics. The profile folder must contain `captures/ns-<arm>/turn.sqlite` and `captures/<arm>.csv`. The microbench CSV SHA-256 is `d9b825c1a5a094530635d6aeaf4241e7d966601c95e03fba5f4c4688cd291a89`. The summary excludes IDs, raw model bytes and prompts.

```powershell
python -B scripts/q4_delivery.py $evidence --captures baseline repeat sm direct promote adaptive --reference repeat
```
