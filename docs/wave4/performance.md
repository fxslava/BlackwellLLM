# Wave 4 performance and tuning for single-session Qwen4

For the integrated runtime see the [performance history](../qwen4/scaling.md) and [current connected benchmark](../qwen4/wave8.md). The controls below predate grouped streamed projections, the router wait and causal PLE slices.

These measurements apply to an RTX 5070 12 GB, Ryzen 5 7500F and roughly 64 GiB RAM on Windows with CUDA 13.2. Draft builds use the established numerical and quality gates. The inherited exact-answer gate still fails two of seven cases. Performance does not authorize public release.

## Choosing a configuration

| Workload | Starting point | What to watch |
|---|---|---|
| Decode-heavy conversation | Existing CPU-first or dynamic scheduling with serial prefill | AVX-512 availability, CPU contention and continuation latency |
| Small GPU prefill | Small mode with up to eight rows | Per-token dispatch overhead and weight reuse |
| Longer GPU prefill | GPU auto, BF16, demand replicas. Fit the prompt in one tile where feasible | Reserve generation within the admitted context. The 384-position runs below are historical controls |
| Reduced steady-state host retention | Exclusive demand | Each occupied victim requires a save. Initial preload must still fit |
| Testing overlap | Explicit late or eager with replicated wide prefill | Spare bandwidth, unused uploads, first decode and the reduced persistent pool |

The ordinary path keeps CPU-first scheduling available independently of wide prefill. [CPU-first](../../src/core/q4_schedule.h) sends nonresident demands to teams and leaves GPU hits on device. Dynamic scheduling minimizes a calibrated score over CPU counts using available teams, GPU hits and free slots. The score weighs median and tail join times. GPU scheduling avoids the worker transport and enables grouping. A wide session keeps its scheduling policy through decode. It does not silently switch to CPU experts.

### Reading a turn

* `prefill_ms` covers the prompt execution interval after formatting. `prefill_tps` divides newly ingested positions by that time. `ttft_ms` includes the first selection. It excludes model load, prompt tokenization and presentation delay.
* `first_decode_ms` times the first decoder step that consumes a selected ID. It excludes the first selection and visible callback. `decode_ms` begins after prefill and includes token selection, callbacks and decoder steps, including EOS. `decode_tps` counts visible tokens only. These quantities have different boundaries.
* For GPU-only grouped prefill, `320 × prompt_tokens / (prefill_hits + prefill_misses)` gives mean assigned rows per expert dispatch. Use actual upload and download bytes, especially when streaming. No prefill hit is needed for grouping to pay off.
* Compare both initial and continued turns. Reset empties slots even when the process, CUDA runtime, weights and file cache are warm. A short continued turn can reuse expert demand within the same conversation. A separate private harness can also retain an expert pool across fresh decoder sessions.

## Actual CLI execution

On 128 formatted prose tokens with eight generated tokens, width 128, demand replicas, GPU experts and 1024 slots, the integrated CLI measured **77.10 ± 2.24 prefill tokens/s** and **1660.37 ± 46.77 ms TTFT**. First decode took 74.02 ± 0.58 ms and visible decode ran at 13.61 ± 0.11 tokens/s. Values are median ± median absolute deviation across three empty-pool rounds. The first cold TTFT was 1782.60 ms. Plan `wide128` grouped 40,960 assignments into 5,469 demands (7.49 rows per dispatch), uploaded 9.68 GB with zero expert D2H and hit 1348 of 2560 decode assignments. These prose IDs differ from the private width sweep.

Using the [benchmark example](cli.md#workload-examples) holds placement fixed. The 123-position prompt with 1024 immutable replica slots reached 24.75 tokens/s at width eight and 107.50 at actual width 123, a 4.34× increase. Medians were taken across one cold turn and two resets. Both CLI sessions returned the same eight IDs each time. Expert uploads fell from 24.69 to 8.28 GB. These timings isolate the change of decoder mode more closely than comparing the default placements of the two modes.

The final unpinned GPU auto plan on 320 code positions reserved eight for generation. It admitted up to 376 rows and processed 320. The three TTFTs were 2217.88 ms cold and 2121.81 / 2111.11 ms after reset. Median prefill was **150.83 ± 0.77 tokens/s** and median first decode 60.68 ms. It uploaded 12.64 GB and wrote back zero expert bytes. A 256 ceiling split this prompt, used 18.90 GB and achieved 105.81 ± 0.49 tokens/s. An explicit 512 ceiling used the same actual 320 rows as final auto and measured 153.31 ± 1.00. All output IDs agreed.

For the same code, late and eager reached 159.82 and 165.45 tokens/s, but each sent 18.12 GB including 5.47 GB unused. First decode took 86.47 and 82.61 ms. Each stream had 893/2560 decode hits versus 1089 for single-tile demand. A structured document at 192 formatted positions with a 256 bound measured 1622.19 ms median TTFT. Real workloads and cache warmth can reverse small differences between transfer policies.

### Fast decode regression screen

The same 64-token counting prompt and a 16-position follow-up were sent to the pre-integration draft CLI and to the integrated CLI. Both generated exactly the same 16 visible IDs per turn. Each process ran three rounds with an empty expert pool at each initial turn and retained state during each follow-up. Both used 1024 slots, protection one, GPU BF16 KV and greedy sampling. Baseline runs had token tracing only. Integrated runs also recorded phase counters. The following tables use medians and median absolute deviations. Zero MAD may reflect rounded CLI rates.

| Serial prefill schedule | Initial decode before, tokens/s | Initial decode after | Follow-up decode before | Follow-up decode after | First decoder step after, initial / follow-up ms |
|---|---:|---:|---:|---:|---:|
| CPU-first | 16.19 ± 0.40 | 20.19 ± 0.00 | 16.31 ± 0.09 | 20.47 ± 0.02 | 49.24 / 49.38 |
| Dynamic | 16.66 ± 0.60 | 19.74 ± 0.11 | 17.10 ± 0.11 | 19.70 ± 0.00 | 51.06 / 49.33 |
| GPU | 11.66 ± 0.28 | 13.84 ± 0.09 | 12.15 ± 0.11 | 14.54 ± 0.07 | 70.89 / 66.45 |

There is no observed decode slowdown in this serial screen. The before and after runs occurred in separate time windows without interleaving. One baseline CPU-first sample fell to 9.61 tokens/s. Within-process dispersion does not capture time-of-day, CPU contention, power state or build effects. Do not attribute the increases to prefill integration. The baseline had no first-step telemetry.

The initial integrated CPU-first decoder assigned all 5120 routed rows to host teams with no expert record transfers. Dynamic dispatched 4122 rows to the CPU, hit 930 of 998 GPU demands and uploaded 120 MB with no saves. GPU-only hit 2945 of 5120 demands and moved 3.85 GB in each direction during decode. These are expert record bytes only. Hybrid execution also transports small activation vectors.

The same task on integrated GPU wide demand replicas with a 256-row ceiling used physical widths 64 then 16. The initial and follow-up TTFT medians were 947.79 and 337.43 ms. First decode took 58.49 and 57.01 ms. Sustained decode reached 16.69 ± 0.01 and 17.40 ± 0.24 tokens/s respectively. GPU hits were 2937 and 3107 of 5120, close to the serial GPU counts of 2945 and 3107. No expert D2H was needed. This comparison changes both width and residency. CPU-first remains the faster decoder on this workload despite higher initial TTFT.

## Private connected evidence

Public chat cannot run these long trajectories. The private connected fixtures execute real prompts through the 40-layer decoder with BF16 GPU KV. They isolate mathematical and placement alternatives without relaxing chat capacity.

* The [physical-width sweep](execution.md) placed a demand-to-streaming crossover between 128 and 256 for one 1024-token code comparison. The input, pool temperature, background host load and continuation mix matter. For 128 prose tokens, full streaming sent 18.12 GB instead of 10.56 GB and lost to replicas. Keep automatic transfer conservative.
* On the preserved 4096 code prompt at physical width 1024, demand replicas reached 212.04 cold / 232.45 retained tokens/s. Late reached 205.46 / 267.83 and eager 213.49 / 281.80. The archived Wave 3 pointer result was 15.42 tokens/s. All three newer schedules used the same executable and 1024 total slots, but eager came from an earlier hardware session. Each pair has only one cold and one retained sample. Do not rank the policies from those differences alone.

### Integrated 4096-token follow-up

Golden `evidence/wave4/audit/paired_4096.csv` repeats all three policies on the integrated decoder executable with the same code IDs, logical chunk and physical width 1024. Two processes per policy ran in forward and reverse order. A retained pass followed each cold pass. Median ± median absolute deviation uses two observations per cell. Every final vocabulary logit matched the archived Wave 3 reference. These are private connected timings and the standalone chat guard remains unchanged.

| Policy | Cold tokens/s | Retained tokens/s | Retained TTFT, seconds | Expert H2D GB | Expert D2H GB |
|---|---:|---:|---:|---:|---:|
| Demand replicas | 240.26 ± 1.34 | 242.30 ± 1.73 | 16.91 ± 0.12 | 60.53 | 0 |
| Late | 273.92 ± 4.45 | 275.36 ± 3.40 | 14.88 ± 0.18 | 72.48 | 0 |
| Eager | 274.71 ± 3.06 | 267.39 ± 12.54 | 15.35 ± 0.72 | 72.48 | 0 |

Cold streaming medians differ by less than their deviations. A separate cold width sweep measured 226.57 tokens/s at width 1024 and 217.46 at width 512 on the 4096 code workload. At 1024 tokens that sweep gave 282.34 and 213.91. Both observations and the earlier screen show why width, pool state and run identity matter. The larger public setting would only reserve unused workspace.

### Matched 1024-token code control

Four jobs used the same private binary and 1024 total slots. Each process began cold and retained pool contents across two more decoder sessions. Records came from Golden `r_repeat`, `b_repeat`, `s_repeat` and `a_repeat`. The latter three transferred identical banks. Timings are milliseconds. Decode includes three forced steps with CPU greedy selection. The private readback convention differs from public first-decode timing.

| Transfer | Cold TTFT | Retained TTFT, both runs | Cold H2D GB | Cold upload join | Cold three-step decode | Decode hits / 960, cold → retained |
|---|---:|---|---:|---:|---:|---|
| Demand replicas | 4174.31 | 4133.87, 4137.01 | 15.94 | — | 189.54 | 470 → 470 |
| Serial bank control | 4707.70 | 4581.30, 4589.24 | 18.12 | 1515.74 | 249.59 | 336 → 545 |
| Late | 3732.82 | 3589.07, 3589.24 | 18.12 | 28.11 | 217.31 | 336 → 545 |
| Eager | 5060.03 | 3572.57, 3580.61 | 18.12 | 10.36 | 209.50 | 336 → 545 |

Late lookahead saved 975 ms cold and about 1 s on both retained runs relative to serial bank release. Exposed joins do not translate one-for-one into elapsed savings. Eager had the lowest cold bank wait yet the highest cold TTFT. The small retained difference between eager and late cannot establish a winner. Preserving prior decode residency improves hit counts on an identical repeated suffix. It can cost first-decode time when entering with an empty persistent pool.

## Profiling the bottleneck

An instrumented build of the actual CLI repeated the 128-prose wide job and produced identical visible IDs. Nsight Systems measured 1621.89 ms inside the prefill range with 846.47 ms GPU idle. The owner was staging weights for 292.82 ms of that idle interval, grouping for 202.34 ms, submitting expert kernels for 193.66 ms and in PLE for 146.40 ms. The 5469 expert uploads sustained 26.87 GB/s during 360.18 ms of DMA, of which only 7.20 ms overlapped kernels. Peak submission depth reached three. The Max-Plus chain included 244.66 ms routed expert GPU work, 155.47 ms expert DMA, 90.36 ms GDN, 17.98 ms QSA and 864.32 ms residual device gaps. These gaps include unmodeled release delays. The fixed-schedule model attributed 65.80 ms of removable time to expert DMA alone. Investigate host staging, launch overhead and PLE waits together. The original CLI timings above exclude instrumentation.

In the 1024-code late trace, prefill took 3667 ms. The reconstructed chain contained 1166 ms routed GPU kernels, 749 ms ordered GDN, 167 ms QSA and 1142 ms device release gaps. GPU inactivity overlapped 414 ms of expert grouping, including 339 ms during synchronization. Investigate launch count and status joins before relaxing any recurrence or selection constraints. The overlap intervals cannot be added to chain contributions.

Eager and late moved the same payload at roughly 27.6 GB/s active H2D. Eager queued earlier but its worker spent 1092 ms inside upload submission APIs versus 110 ms late. Of these, 1066 ms versus 87 ms coincided with synchronous owner calls reading router IDs and scores. The timeline supports a submission collision. It cannot identify a driver lock or establish a bandwidth penalty. Only 85 ms separated profiled prefill intervals, as much of the worker time was concurrent. See Golden `WAVE4_STREAM_PROFILES.md` for the CPU/GPU interval audit.

On a separate 128-token connected replica run, Nsight Compute sampled one launch per selected configuration. The 48 native four-row expert GEMMs had median 63.8% SM throughput and 96.6% active warps relative to the profiler's peak metrics. The nine BF16 panel samples reached 89.7% and 96.9%. The one ordered scan launch reached 10.0% and 12.0%. These are configuration samples with uncontrolled caches and clocks. They do not measure total expert weight-only reads or establish a safe replacement for the ordered scan.

## Reproduce the CLI comparison

Build the existing `blackwell_llm` target with drafts ON and research OFF. Use the paired Golden checkout for measurement tooling. The engine itself does not depend on these scripts. From Golden in PowerShell, set the executable path for the local build and use a fresh label per run. Coordinate with other profiling jobs. The shared mutex covers the entire CLI subprocess.

~~~powershell
$env:BLACKWELL_Q4_MODEL='F:/AI/models/Qwen4-35B-A3B-NVFP4'
$env:Q4_CLI='D:/Projects/w4/main/E/out/integrated/src/apps/Release/blackwell_llm.exe'
$gate=[Threading.Mutex]::new($false,'Local\BWQ4PrecisionGPU')
$held=$false
try {
    try { $held=$gate.WaitOne() }
    catch [Threading.AbandonedMutexException] { $held=$true }
    python -B scripts/q4_wave4_cli.py prose_check --family prose --length 128 --steps 8 --rounds 3 -- --execution gpu --prefill-mode wide --prefill-width 128 --prefill-stats
    if($LASTEXITCODE){throw 'CLI verification failed'}
} finally {
    if($held){$gate.ReleaseMutex()}
    $gate.Dispose()
}
python -B scripts/q4_wave4_cli_report.py
~~~

For decode comparisons replace the invocation inside the mutex with `python -B scripts/q4_wave4_cli.py decode_check -- --execution first --prefill-stats`. Repeat with separate labels and `dynamic` and `gpu`. The decode task starts with 64 formatted tokens, consumes 16 generated tokens, then appends a 16-position follow-up and generates another 16. The script records exact inputs, binary digest, options, process peaks and stdout. The independent report verifies token streams and EOS by prompt and generation length and writes per-turn rows plus median dispersion. Keep cold, reset and continued results separate in interpretation.
