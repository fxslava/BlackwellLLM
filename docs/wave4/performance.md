# Performance and tuning for single-session Qwen4

These measurements apply to an RTX 5070 12 GB, Ryzen 5 7500F and roughly 64 GiB RAM on Windows with CUDA 13.2. Draft builds use the established numerical and quality gates. The inherited exact-answer gate still fails two of seven cases. Performance does not authorize public release.

## Choosing a configuration

| Workload | Starting point | What to watch |
|---|---|---|
| Decode-heavy conversation | Existing CPU-first or dynamic scheduling with serial prefill | AVX-512 availability, CPU contention and continuation latency |
| Small GPU prefill | Small mode with up to eight rows | Per-token dispatch overhead and weight reuse |
| Longer GPU prefill | Wide BF16, demand replicas, maximum width 128 or 256 | Prompt length is bounded by the 384-position session capacity, including generated tokens |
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

## Private connected evidence

Public chat cannot run these long trajectories. The private connected fixtures execute real prompts through the 40-layer decoder with BF16 GPU KV. They isolate mathematical and placement alternatives without relaxing chat capacity.

* The [physical-width sweep](execution.md) placed a demand-to-streaming crossover between 128 and 256 for one 1024-token code comparison. The input, pool temperature, background host load and continuation mix matter. For 128 prose tokens, full streaming sent 18.12 GB instead of 10.56 GB and lost to replicas. Keep automatic transfer conservative.
* On the same control binary, 1024 code tokens at width 1024 with identical transient banks and cold state took **4707.70 ms TTFT** for serial bank upload at demand and **3732.82 ms** with late lookahead. Both sent 18.12 GB. The owner spent 1515.74 ms and 28.11 ms respectively in worker joins. The two retained repeats measured 4581.30 and 4589.24 ms for serial upload versus 3589.07 and 3589.24 ms for late. Exposed joins do not translate one-for-one into elapsed savings.
* On the preserved 4096 code prompt at physical width 1024, demand replicas reached 212.04 cold / 232.45 retained tokens/s. Late reached 205.46 / 267.83 and eager 213.49 / 281.80. The archived Wave 3 pointer result was 15.42 tokens/s. All three newer schedules used the same executable and 1024 total slots, but eager came from an earlier hardware session. Each pair has only one cold and one retained sample. Do not rank the policies from those differences alone.

## Profiling the bottleneck

In the 1024-code late trace, prefill took 3667 ms. The reconstructed chain contained 1166 ms routed GPU kernels, 749 ms ordered GDN, 167 ms QSA and 1142 ms device release gaps. GPU inactivity overlapped 414 ms of expert grouping, including 339 ms during synchronization. Investigate launch count and status joins before relaxing any recurrence or selection constraints. The overlap intervals cannot be added to chain contributions.

Eager and late moved the same payload at roughly 27.6 GB/s active H2D. Eager queued earlier but its worker spent 1092 ms inside upload submission APIs versus 110 ms late. Of these, 1066 ms versus 87 ms coincided with synchronous owner calls reading router IDs and scores. The timeline supports a submission collision. It cannot identify a driver lock or establish a bandwidth penalty. Only 85 ms separated profiled prefill intervals, as much of the worker time was concurrent. See Golden `WAVE4_STREAM_PROFILES.md` for the CPU/GPU interval audit.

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
