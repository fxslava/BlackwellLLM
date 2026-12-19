# Connected Q4 control

Engine 84564f0 and Golden 6890ab6, clean isolated Release q4-verify,
RTX 5070, CUDA 13.2, SM120, hardware order. README full decoder fixture,
revision 00b1f612ea8c24739c2fc38d010d92ce54349e22, all 4 shard hashes and
124267 tensors verified. Fresh synchronous capture passed split and abort
replay. Set BLACKWELL_Q4_ASYNC, REPLAY_ONLY, BASELINE, PROTECTION to 1
(same BLACKWELL_Q4_ prefix), SLOTS to 1024, hybrid PLE, C=64. Each repeat
resets decoder state and retains residency. Full logits matched after timing.
See ignored out/hybrid-{integrity,sync,async,profile,cpm,probe}.log.

Unprofiled first prefill 190.931 ms and decode 98.011 ms. Warm prefill
median 64.136 ms. Warm decode 104.245, 104.107, 102.686 ms, median
104.107 ms (9.606 tokens/s), 70 hits, 250 misses, 442376000 B each way
per decode. Three points cannot establish tails. Init 14.501 s,
28,443,360 pinned B reported, peak WS 18,446,065,664 B.

Nsight Systems 2026.2.1, README flags and q4_cpm.py --decoder --samples 4
out/hybrid-async.sqlite. Warm median wall 119.153 ms, GPU idle 65.008 ms,
kernel union 19.880 ms, copy union 33.802 ms, compute/copy overlap
0.494 ms. Profiled times include tracing overhead.

| Warm decode across 120 layers, us | P50 | P95 |
|---|---:|---:|
| Host layer and FFN NVTX spans | 3035 / 2892 | 3699 / 3515 |
| Gate projection plus topk GPU | 5.67 | 5.98 |
| Gate submission to host scores ready | 281 | 454 |
| IDs copy API start to scores API end | 272 | 442 |
| Within that interval, until topk GPU completion | 223 | 373 |
| Topk completion to host scores ready | 49 | 76 |
| Two 32 B D2H copies, GPU duration sum | 1.12 | 1.57 |
| Route rank H2D GPU | 0.26 | 1.29 |
| FFN launch API duration sum | 523 | 682 |
| Upload and eviction GPU copy sums | 448 / 400 | 607 / 534 |
| Expert GEMMs GPU sum | 132 | 139 |
| Event sync and stream sync API sums | 142 / 88 | 214 / 153 |
| Scatter sum and finish GPU | 6.91 / 0.74 | 7.08 / 0.86 |
| FFN end to layer end host submission | 5.12 | 9.26 |

Match owner-thread runtime calls by correlationId to CUPTI jobs. Assign by
runtime start within q4-L* and q4-ffn. Gate is the kernel before router_topk.
Host ranges measure submission through joins, not final GPU completion.
Readback consumed 11.75 ms/token on average but 9.61 ms awaited queued
work through topk. The remaining 2.14 ms includes synchronization and
submission. FFN kernel launch calls occupy 21.27 ms/token on average.
Neither entire wait nor entire submission time is independently removable.

Separate diagnostic after adding TransferProbe, same settings plus
BLACKWELL_Q4_TRANSFER_PROBE=1. Filter out/q4-transfer.csv to repeat >0
and position 3. P50/P95 CUDA event intervals in us for actual mlp_input
8 KiB pinned D2H 30.93/43.72 and sequential 1, 4, 8 row pinned H2D
32.77/43.00, 4.56/5.37, 4.67/5.06. Corresponding host times
301.9/462.3, 50.5/76.8, 25.2/29.5, 22.6/28.8. Each copy explicitly
joined. H2D repeats input bytes to model output sizes only. The first
wait includes previous default-stream work. Event intervals include
submission gaps. Order effects preclude a size ranking. Never use probe
wall times for speedup. All logits matched.

Each operation finishes at duration plus maximum of producer finishes
and its resource predecessor. Per layer, attention and HC read feed both
router and activation. Scores and IDs returned to host precede classification.
The GPU branch needs shared projections plus resident compute or an upload
ordered after any victim's last use and recovery. The CPU branch needs
both pinned activation completion and leased RAM records before preparation
and worker execution. Batched result H2D follows the last worker. Join
GPU status and CPU results before ordered weighted scatter, finish, HC
residual and next layer. Final mixer, head and stream drain precede state
publication. Only the selected critical predecessors add. CPU branch,
classification and residency-check timing require the integrated path.
