# Routed Q4 decoder experiment

Engine 93a93ef and the matching Golden hybrid worktree. Source baselines
84564f0 / 6890ab6, selected CPU code from 8fd24fc, reference methodology
from 62dc296. No prefetch. Model 00b1f612ea8c24739c2fc38d010d92ce54349e22.
Ryzen 5 7500F, RTX 5070, 64 GiB class host. Windows Release, CUDA 13.2.
Only the opt-in Q4Stage.Decoder fixture runs real weights.

## Reproduction

Run from the Golden integration root. Use the README full decoder setup,
offline weights, the rounding DLL and q4-verify built with drafts ON
and this checkout as BLACKWELL_GOLDEN_DIR. Start with a clean environment
and no other GPU clients doing benchmarks. Regenerating the synchronous
capture and GPU reference replaces ignored output files. Stop on any
nonzero exit, missing test or skip. Compare all four shard digests first.

~~~powershell
$exe='D:/Projects/BlackwellLLM-Hybrid/out/build/q4-verify/tests/Release/golden_tests.exe'
$env:OPENBLAS_NUM_THREADS='4'
$env:HF_HUB_OFFLINE='1'
$env:BLACKWELL_Q4_MODEL='F:/AI/models/Qwen4-35B-A3B-NVFP4'
function Invoke-DecoderTrial {
    & $exe '--gtest_filter=Q4Stage.Decoder'
    if ($LASTEXITCODE) { throw 'Decoder failed' }
}
python scripts/check_q4_stage.py --stage Integrity
if ($LASTEXITCODE) { throw 'Integrity' }
Invoke-DecoderTrial
python -u scripts/q4_decoder.py --compare out/q4-decoder --ordered
if ($LASTEXITCODE) { throw 'Ordered replay' }
$env:BLACKWELL_Q4_ASYNC='1'
$env:BLACKWELL_Q4_REPLAY_ONLY='1'
$env:BLACKWELL_Q4_SLOTS='1024'
$env:BLACKWELL_Q4_PROTECTION='1'
$env:BLACKWELL_Q4_BASELINE='1'
Invoke-DecoderTrial
$env:BLACKWELL_Q4_BASELINE='0'
foreach ($mode in 'dynamic','first','fixed') {
    $env:BLACKWELL_Q4_HYBRID=$mode
    Invoke-DecoderTrial
}
$env:BLACKWELL_Q4_CONNECTED='1'
foreach ($mode in 'gpu','dynamic','first','fixed') {
    $env:BLACKWELL_Q4_HYBRID=$mode
    Invoke-DecoderTrial
}
$env:BLACKWELL_Q4_HYBRID='dynamic'
$env:BLACKWELL_Q4_TEAMS='3'
Invoke-DecoderTrial
python scripts/q4_connected.py
~~~

For a separate dynamic profile set BLACKWELL_Q4_TEAMS=4,
BLACKWELL_Q4_CONNECTED=0, BLACKWELL_Q4_BASELINE=1 and keep the hybrid
mode dynamic. Use the README Nsight Systems executable.

~~~powershell
& $ns profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o out/hybrid-dynamic $exe '--gtest_filter=Q4Stage.Decoder'
if ($LASTEXITCODE) { throw 'Profile' }
python scripts/q4_cpm.py --decoder --samples 4 --hybrid out/hybrid-dynamic.sqlite
~~~

For the GPU-only profile use mode gpu, a distinct output stem and omit
--hybrid. BLACKWELL_Q4_TRANSFER_PROBE=1 is a separate baseline diagnostic
only. Keep it off for all reported latency trials. Fixed defaults to four
RAM experts, configurable with BLACKWELL_Q4_LIMIT. BLACKWELL_Q4_THREADS
sets workers per team, default one. Archive CSVs before changing limits or
threads because filenames distinguish modes and team counts only.

## Measurement protocol

The [control](HYBRID_BASELINE.md) reproduced the historical 104.1 ms with
the original four positions, warm residency and 70 GPU hits. That median
does not serve as the denominator for different prompts. The held-out
test uses three new teacher-forced continuations encoded with the pinned
tokenizer, with 16 text, 19 code and 13 multilingual tokens. They were
excluded from policy calibration. Each path warms one row and then starts
each sequence with empty expert slots and a fresh decoder cursor. PLE
uses the same hybrid cache setting. Modes run serially in separate
processes in the listed order. Three repeats give 9 first-position
measurements and 135 subsequent positions per mode. First-position latency
measures one token through logits, excluding model initialization and
sampling. Throughput divides total decode tokens by total decode wall time.
P95 uses nearest rank. Host telemetry runs inside the interval. File writes,
memory queries and comparison replay run outside it.

The separate connected-reference.bin is a GPU-only async control. It never
overwrites the synchronous fixture. Compare all positions of the 67-token
historical corpus and 48 held-out tokens. Capture original expert IDs, scores,
router logits, index choices, routed results, layer outputs, hidden states and
full logits. Numeric gates follow Engine docs/hybrid_verification.md.
The [independent CPU comparison](HYBRID_REFERENCE.md) and the ordered decoder
reference are additional checks on captured and four-position inputs.
Full-corpus comparison uses the GPU implementation as its control.

## Results and decisions

All four hybrid trials matched the GPU control byte for byte in the
separate replay. Each compared 24,380 tensors over 115 positions. There
were no changed routes, indices or logits. The original four-token
synchronous trace passed 1,812 independent ordered checks. Each of the
three four-team modes reproduced that trace in full, split and injected
abort/retry runs. The 196 expert cases passed the predeclared FP64-based
bounds. No thresholds changed.

| Mode | First position P50 ms | Decode P50 ms | P95 ms | Tokens/s | CPU / GPU experts | Upload / recovery GB |
|---|---:|---:|---:|---:|---:|---:|
| Async GPU | 111.243 | 90.926 | 106.844 | 11.001 | 0 / 43,200 | 49.603 / 38.391 |
| CPU-first | 46.731 | 46.551 | 49.385 | 21.291 | 43,200 / 0 | 0 / 0 |
| Fixed cap 4 | 74.950 | 58.418 | 72.670 | 17.022 | 21,306 / 21,894 | 19.350 / 5.590 |
| Dynamic, four teams | 51.975 | 49.892 | 51.850 | 19.999 | 37,104 / 6,096 | 5.059 / 0 |
| Dynamic, three teams | 55.858 | 52.716 | 56.768 | 18.884 | 31,707 / 11,493 | 9.571 / 0 |

Counts and migration volumes exclude first positions and resets. CPU-first
still runs the router, shared expert, attention, result join and head on
GPU. Fresh slots plus no promotion kept all its routed records in RAM.
Three workers leave another core for host service, but their smaller
capacity cost 2.824 ms at median. The four-team dynamic medians were
49.726, 50.057 and 49.795 ms against 90.926, 90.077 and 92.999 ms for GPU.
That is a 45.1% pooled median latency reduction and 51.5% P95 reduction.
CPU-first won all repeats and all prompt groups. Dynamic was 7.2% slower
at median than CPU-first. Prefer CPU-first for these cold-start trials.
There is no evidence for a dynamic default. Neither policy has been
validated for sustained long-context generation or other hosts.

## Connected critical path

For each event the release time is the maximum of its resource clock and
all predecessor completion times. Advance that clock by service duration.
Engine docs/hybrid_architecture.md gives the dependency graph. At runtime,
CPU jobs start after the activation event. GPU demand follows input
publication, and each victim's last use orders recovery and upload.
The host can enqueue CPU return only after both worker completion and
migration publication. The ordered scatter depends on that return and the
GPU status join. The residual, following layers and complete logits remain
in the measured transaction. Nsight sees worker waits as host intervals.
Never sum the overlapping CPU span and GPU issue intervals.

Unprofiled held-out dynamic medians in microseconds per layer were 6.0
for residency, 5.8 for assignment including leases, 5.8 for team dispatch,
586.7 from earliest team start to last finish, 356.5 for GPU demand and
publication, 333.9 waiting for workers after GPU issue, 6.2 return enqueue
and 26.0 for GPU status. Initial CPU quantization consumed 55.1 summed
worker microseconds. The 0.5 residual activation wait excludes the preceding
shared work and pageable rank upload. Four teams occupied 36.8% of available
team wall time across whole tokens, versus 40.2% for CPU-first and 24.4%
for fixed. This is measured job occupancy, not an OS CPU utilization sample.

Dynamic selected seven CPU rows on 4,782 of 5,400 layers, six on 543,
five on 72 and four on three. The CPU branch was visibly pending after
GPU completion at 2,749 joins (50.9%). GPU work was still pending after
worker collection at zero. Fixed showed 578 and 325 respectively. These
are observed stall counts. Queries can miss a branch finishing first
between probes and precede the final H2D. They do not measure exact
hardware finish order. For seven CPU jobs, median span was 605.3 us with a
GPU upload (2,859 layers) and 522.6 us with a hit (1,923). The 82.7 us
difference includes host staging, contention and workload mix. It cannot
isolate DMA bandwidth causally. CPU-first completed eight in 466.9 us.
The calibrated count model predicted too little cost for concurrent
migration. Leaving one of eight rows on GPU usually kept a second CPU
wave and added staging. CPU completion and host coordination now constrain
the join. No policy was refit on the held-out results.

The four-position profiled dynamic warm median was 52.084 ms including
13.765 ms device activity (26.4%) and 38.319 ms idle, down from 65.008 ms
idle for the profiled control. Median kernel union 13.238 ms, copy union
0.372 ms, kernel/copy overlap zero versus 0.494 ms for the control.
There were 279 CPU and 41 GPU jobs at median. Warm profiled repeats had
no weight swaps. Device activity is the union of traced work, not SM
occupancy. In the last warm sample the additive observed critical path
in ms was host 23.121, device scheduling gaps 11.359, kernels 11.461,
sync tail 3.503, launch 2.315, copies 0.305 and clears 0.020.
Only that individual path is additive.

Median of three warm decode per-token layer percentiles, microseconds,
from q4_cpm.py. Layer completion uses 39 successive residual join intervals.
Router host time includes unfinished work ahead of the readback.

| Measured interval | P50 | P95 |
|---|---:|---:|
| Layer to layer | 1194.00 | 1491.37 |
| Router projection and top-k | 5.664 | 6.051 |
| Host route API | 276.236 | 344.444 |
| From top-k completion through host return | 26.605 | 56.426 |
| Route DMA | 0.544 | 0.704 |
| Shared activation DMA | 0.544 | 0.704 |
| Batched result DMA | 2.784 | 2.918 |
| Eight scatters | 7.040 | 7.139 |
| Shared finish | 0.736 | 0.864 |
| GPU continuation join | 0.960 | 1.026 |

Host API duration, probe event times and actual DMA duration cover
different intervals. Routing readback and dispatch impose real latency,
but their exposed tails are small relative to worker waits. The dominant
change came from avoiding weight traffic. Profiling evidence is separate
from the held-out performance comparison.

Peak observed process working set across trials was 18,447,642,624 B,
peak commit 26,325,590,016 B, minimum sampled free CUDA memory
3,938,451,456 B. A concurrent NVML poll at approximately 50 ms intervals
observed up to 10,257,891,328 B used device-wide including desktop.
This is a sampled peak. Runtime pinned payload rose from 28,443,360 to
28,517,088 B. No extra VRAM result allocation was needed.

[Results and local CSV digests](artifacts/q4-hybrid-results.txt) include
each mode's counts, repeated trials, validation outcomes and profile
summaries. Large binary controls, CSVs, logs and Nsight databases remain
local under out/. Public generation remains NO-GO.
