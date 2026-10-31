# Where Qwen3.5-9B's inference time goes

Per-phase attribution of prefill and decode for `F:/AI/models/Qwen3.5-9B-AWQ-4bit` on this
engine, and a ranked set of optimization candidates. **Candidates P1, P4, P3, P6 and P7's
split-K have landed** (2026-10-31); P2, P5 and the rest of P7 are open and ranked in §6,
each with its limiter measured rather than guessed.

**Headline.** Two independent defects, both in how this format's weights reach the
Tensor Cores. First, 97.6% of prefill and 93.2% of decode was one kernel:
`sym_int4_gemv_kernel` (`src/kernels/sym_int4_linear.cu`). It assigned **one thread per
output row**, so a projection launched 1024–12288 threads on a 48-SM GPU and each thread
serialized 512–1536 dependent word loads. Every other weight format in the repo (bf16, AWQ,
E8W5) uses one *warp* per row. Changing that mapping — one `.cu` file, no format change, no
new dependency — measured **6.4x on prefill and 5.5x on decode end to end**, and is ~10x
*more* numerically accurate than what it replaced. Nothing else on the list is within an
order of magnitude of it. Second, with that fixed, prefill was still re-reading every
weight byte once per token: a batched Tensor-Core GEMM that dequantizes each weight tile
once per 64-token chunk took prefill a further **3.9x**, to 4.92 ms/token. That moved the
bottleneck onto the Gated DeltaNet recurrence, where a third fix — hoisting two Gram
matrices the kernel was recomputing once per value channel into shared memory — took
prefill to **3.96 ms/token**, bitwise unchanged. Third, with the arithmetic that fast, 37.8%
of what was left was not arithmetic at all: the two chunked-prefill loops issued 10 and 8
launches **per token per layer** (six kernels plus four device-to-device copies in the linear
one), and collapsing those into one launch per stage per layer took prefill to
**2.71 ms/token**, also bitwise. Fourth, that left the INT4 projections back at 85.9% of
prefill, and profiling them found the limiter was not the staging path either entry had
predicted but **the grid**: at the 64-token prefill tile the batched GEMM launched
`out_features/64` blocks, so the 4096-wide projections filled 27% of a 48-SM GPU's block
slots and ran at 54% of the throughput the 12288-wide ones reached. Slicing the K loop
across `grid.z` (split-K, with a deterministic fp32 cross-split reduction) took the narrow
shapes 1.8x and prefill to **1.91 ms/token**.

| Qwen3.5-9B, ctx 2048, RTX 5070 | start | +P1 | +P4 | +P3 | +P6 | +P7a | total |
|---|---|---|---|---|---|---|---|
| prefill | 123.6 ms/token | 19.2 | 4.92 | 3.96 | 2.71 | **1.91 ms/token** | **64.8x** |
| decode | 128.6 ms/token | 23.3 | 21.6 | ~22 | ~22 | **~22 ms/token** | **~5.9x** |
| decode vs. its 9.5 ms roofline | 13.5x off | 2.5x off | 2.3x off | 2.3x off | 2.3x off | **2.3x off** | |

P4, P3, P6 and P7's split-K are prefill-only (decode runs at `num_tokens == 1`, below the
batched-GEMM crossover, on the per-token recurrence rather than the chunked kernel, and
through the single-token `step_*` paths rather than the chunk ones); the small decode
movement across those columns is run-to-run drift, not an effect of any of them. For
split-K that was also measured directly in the paired session: decode 24.5 -> 24.1
ms/token, and `MultiStepDecodeParity`'s min cosine and 16/16 argmax are unchanged to six
digits.

**On comparing across columns.** Each landed candidate's own x-factor is a PAIRED
measurement — same tree, same session, same thermal state. The columns are not, and this
machine drifts: the post-P3 tree re-measured at **4.39 ms/token** when P6 was taken, against
3.96 the day P3 landed, an 11% spread with no code change. So P6's step is **1.62x measured
paired** (4.39 → 2.71), P7's split-K is **1.29x measured paired** (2.46 → 1.91, both
measured in one session with the kernel swapped under an otherwise identical tree), and the
64.8x cumulative figure chains five such pairs across three sessions. Judge a candidate by
its paired number, not by subtracting two columns — subtracting the +P6 and +P7a columns
would have claimed 1.42x for split-K instead of the 1.29x it actually measured.

The linear-attention (Gated DeltaNet) layers, which the investigation was pointed at first
because they are 24 of the 32, are **2.0% of prefill**. They only become interesting after
the GEMV is fixed, at which point they are 11.7%.

---

## 1. Measurement setup

| | |
|---|---|
| GPU | RTX 5070, 48 SMs, 12 GB, theoretical peak DRAM 672 GB/s |
| Measured streaming-read ceiling | **613–625 GB/s** (91–93% of theoretical), 1 GB `int4` read loop |
| Build | `x64-Release` (`cmake --build --preset x64-release`). Debug builds CUDA `-G -Od`; no timing below comes from one |
| Checkpoint | 32 layers = 24 linear-attention + 8 gated full-attention, hidden 4096, vocab 248320, `QuantStrategy::COMPRESSED_TENSORS_INT4` (group_size 32, symmetric, no zero-point) |
| Command | `blackwell_llm --serve --ctx 2048 --kv-mode paged --prefill fast`, 198-token prompt, 4 decoded tokens |

Two instruments produced every number below; both are left in the tree (§7).

1. **`BLACKWELL_PROFILE=1`** — CUDA-event phase attribution inside the engine
   (`src/core/phase_profiler.h`). Flat, non-overlapping regions on the default stream;
   nothing synchronizes until the report, so the host stays asynchronous. Off by default and
   compiled to a cached bool test when off.
2. **`research/perf/bench_int4_gemv.cu`** — standalone GEMV micro-benchmark at this
   checkpoint's exact projection shapes, plus candidate thread mappings.

Nsight Compute 2026.1.1 and Nsight Systems 2026.2.1 are both installed. `ncu` numbers below
were taken against `integration_tests.exe` and the micro-benchmark. **`nsys` could not be
used on `blackwell_llm --serve`**: nsys does not forward a redirected stdin to the profiled
child, so the engine prints `<<<READY>>>` and blocks forever (CPU time frozen at 2.1 s,
empty capture). Driving the engine from a parent process that owns the pipe would work; it
was not needed once the event profiler was in place.

### Mapping check: is `--kv-mode continuous` even the prefill path?

No — worth recording, because it is an easy wrong measurement. With `--kv-mode continuous`,
`m_token_capacity == 1` and `prefill_status` takes the `run_token` branch for *every* prompt
token: the profile comes back labelled with `dec` phases and 6336 = 32x198 launches. Prefill
then costs the same as decode minus the lm_head (118.3 vs 122.1 ms/token). The chunked path
(`run_chunk_hybrid`, tile 64) needs `--kv-mode paged`, which is what
`benchmarks/run_longbench_harness.py` uses and what everything below reports.

---

## 2. The roofline this model should sit at

Bytes a batch=1 forward pass **must** read, from the checkpoint's actual tensor shapes:

| | per layer | count | total |
|---|---|---|---|
| linear-attention layer (`in_proj_qkv` 8192x4096, `in_proj_z` 4096x4096, `out_proj` 4096x4096, MLP 3x) | 123.3 MB | 24 | 2.96 GB |
| gated full-attention layer (`q_proj` 8192x4096, `k/v_proj` 1024x4096, `o_proj` 4096x4096, MLP 3x) | 118.0 MB | 8 | 0.94 GB |
| `lm_head.weight` (bf16, **not** quantized: 248320x4096) | — | 1 | 2.03 GB |

- **Decode**: 3.90 + 2.03 = **5.93 GB/token** → at 625 GB/s, **9.5 ms/token** floor.
- **Prefill** (lm_head runs once for the whole prompt): **3.90 GB/token** if the weights are
  re-read per token → **6.2 ms/token** floor; a batched GEMM that reads them once per
  64-token tile would make the weight term ~0.1 ms/token instead.

Measured baseline decode of 128.6 ms/token is therefore **13.5x off its own roofline**. That
is the gap this document explains.

### Why the GLM-4 comparison pointed the right way for the wrong reason

`run_longbench_harness.py` carries a measured cost model for GLM-4-9B E8W5 on this same
engine and GPU: `prefill_ms(N) = 15.61*N + 6.26e-4*N^2`. Qwen3.5 at ~120 ms/token is ~7.7x
worse per prefill token, and the hypothesis on record was that `COMPRESSED_TENSORS_INT4` is
the only format with no batched Tensor-Core GEMM.

The dispatcher confirms the *fact* — `LinearDispatcher::forward`
(`src/core/ops_dispatcher.cpp`) routes `COMPRESSED_TENSORS_INT4` and `E8W5_LATTICE` to
`sweep_rows` regardless of `num_tokens`, while `NONE`/`WEIGHT_ONLY_PACKED`/`ROWWISE_FP8` get
`launch_batched_*`. But it cannot be the *mechanism*, because **E8W5 also sweeps**, and
E8W5's 15.61 ms/token is only 1.7x off its own 9.0 ms roofline. Both formats re-read every
weight per token; one of them does it near peak bandwidth and the other does not. The
difference is entirely inside the GEMV kernel, and it is the thread mapping.

---

## 3. Measured attribution — prefill (chunked, tile 64)

198-token prompt, 24160.5 ms accounted over 1184 regions = **122.0 ms/token**
(engine-reported `prefill_ms` 24476.5, so the regions cover 98.7% of wall).

| phase | what it is | total ms | ms/token | share |
|---|---|---|---|---|
| `pf mlp.swiglu_down` | int4 `down_proj` (4096x12288) + SwiGLU | 8568.8 | 43.28 | 35.5% |
| `pf mlp.gate_up` | int4 `gate_proj` + `up_proj` (12288x4096 each) | 5752.8 | 29.05 | 23.8% |
| `pf la.in_proj_qkv_z` | int4 `in_proj_qkv` + `in_proj_z` | 4287.0 | 21.65 | 17.7% |
| `pf fa.qkv_proj` | int4 `q_proj` + `k_proj` + `v_proj` | 2127.8 | 10.75 | 8.8% |
| `pf la.out_proj` | int4 `out_proj` | 2124.9 | 10.73 | 8.8% |
| `pf fa.o_proj` | int4 `o_proj` | 708.0 | 3.58 | 2.9% |
| **INT4 projections, subtotal** | | **23569.3** | **119.04** | **97.6%** |
| `pf la.delta_rule` | `gated_delta_chunked_prefill_kernel` | 266.6 | 1.35 | 1.1% |
| `pf la.token_loop` | per-token conv1d ring + split/normalize + a/b GEMVs | 213.1 | 1.08 | 0.9% |
| `pf fa.token_loop` | per-token q/k norm + RoPE + KV append + attention | 105.4 | 0.53 | 0.4% |
| all RMSNorms + param casts | 5 phases | 6.1 | 0.03 | 0.02% |

**The entire Gated DeltaNet recurrence across 24 layers costs 1.35 ms/token — 1.1%.** The
attention kernels cost 0.4%. The secondary and tertiary leads are real inefficiencies
(§6) but they were rounding error against the GEMV.

### The same prefill after P1 landed

3721.4 ms accounted over the same 198-token prompt = **18.8 ms/token**. Same regions, same
launch counts; only the GEMV mapping changed. This is the table the §6 ranking is against.

| phase | total ms | ms/token | share |
|---|---|---|---|
| `pf mlp.gate_up` | 1477.9 | 7.46 | 36.9% |
| `pf mlp.swiglu_down` | 836.3 | 4.22 | 20.9% |
| `pf la.in_proj_qkv_z` | 564.7 | 2.85 | 14.1% |
| `pf la.delta_rule` | 281.6 | 1.42 | **7.0%** |
| `pf la.out_proj` | 263.6 | 1.33 | 6.6% |
| `pf la.token_loop` | 212.9 | 1.08 | **5.3%** |
| `pf fa.qkv_proj` | 179.1 | 0.90 | 4.5% |
| `pf fa.token_loop` | 109.1 | 0.55 | **2.7%** |
| `pf fa.o_proj` | 74.1 | 0.37 | 1.9% |
| INT4 projections, subtotal | 3395.7 | 17.13 | 84.8% |

The int4 projections were still 84.8% of prefill at this point — each weight no longer read
64x per tile *slowly*, but still 64x per tile. That is what P4 then removed. The absolute
cost of the SSM and attention work did not move (1.42 vs 1.35, 1.08 vs 1.08, 0.55 vs 0.53
ms/token — the small differences are run-to-run); only their share did.

### The same prefill after P4 landed

966.1 ms accounted over the same 198-token prompt = **4.88 ms/token** (engine-reported
`prefill_ms` 973.8 mean of 3 runs = 4.92 ms/token). Same regions, same launch counts.

| phase | total ms | ms/token | share |
|---|---|---|---|
| `pf la.delta_rule` | 247.4 | 1.25 | **25.6%** |
| `pf la.token_loop` | 193.6 | 0.98 | **20.0%** |
| `pf mlp.gate_up` | 144.9 | 0.73 | 15.0% |
| `pf mlp.swiglu_down` | 125.0 | 0.63 | 12.9% |
| `pf fa.token_loop` | 102.0 | 0.52 | **10.6%** |
| `pf la.in_proj_qkv_z` | 74.0 | 0.37 | 7.7% |
| `pf la.out_proj` | 32.0 | 0.16 | 3.3% |
| `pf fa.qkv_proj` | 31.2 | 0.16 | 3.2% |
| `pf fa.o_proj` | 10.4 | 0.05 | 1.1% |
| INT4 projections, subtotal | 292.5 | 1.48 | 30.3% |
| norms + param casts | 4.6 | 0.02 | 0.5% |

**The attribution has inverted.** The INT4 projections are down from 97.6% to 30.3%, and the
Gated DeltaNet recurrence — 1.1% of prefill when this investigation started, and the thing
it was originally pointed at — is now the single largest phase at 25.6%. The two per-token
sweep loops together are another 30.6%. Those are P3 and P6, and they are now where prefill
time actually is. Note that none of these three got slower: `la.delta_rule` is 1.25 ms/token
against 1.35 at the start. Only the denominator changed.

### The same prefill after P3 landed

775.8 ms accounted over the same 198-token prompt = **3.92 ms/token** (engine-reported
`prefill_ms` 783.5 mean of 3 runs = 3.96 ms/token). This is the table the open candidates in
§6 are ranked against.

| phase | total ms | ms/token | share |
|---|---|---|---|
| `pf la.token_loop` | 191.6 | 0.97 | **24.7%** |
| `pf mlp.gate_up` | 149.6 | 0.76 | 19.3% |
| `pf mlp.swiglu_down` | 127.0 | 0.64 | 16.4% |
| `pf fa.token_loop` | 101.7 | 0.51 | **13.1%** |
| `pf la.in_proj_qkv_z` | 75.4 | 0.38 | 9.7% |
| `pf la.delta_rule` | 50.3 | 0.25 | 6.5% |
| `pf fa.qkv_proj` | 32.1 | 0.16 | 4.1% |
| `pf la.out_proj` | 32.0 | 0.16 | 4.1% |
| `pf fa.o_proj` | 10.7 | 0.05 | 1.4% |
| INT4 projections, subtotal | 426.8 | 2.16 | 55.0% |
| the two per-token sweep loops (P6) | 293.3 | 1.48 | **37.8%** |
| norms + param casts | 5.3 | 0.03 | 0.7% |

`la.delta_rule` is down from 1.25 to 0.25 ms/token — 25.6% of prefill to 6.5%. **P6, the
per-token sweep loops inside the two chunk functions, is now the top open candidate at
37.8%**, and it is launch overhead rather than arithmetic: 96 launches of `pf la.token_loop`
average 2.0 ms each while issuing ~12 kernels and 4 device-to-device copies per token on
data as small as 32 floats.

### The same prefill after P6 landed

536.3 ms accounted over the same 198-token prompt = **2.71 ms/token** (engine-reported
`prefill_ms` 536.0, mean of 4 unprofiled runs = 2.71 ms/token; the same tree one commit
earlier read 4.39, see the drift note in the headline). The region *names* changed here,
because the two sweep loops became four batched stages — `pf la.token_loop` split into
`la.in_proj_ab` + `la.conv_split`, and `pf fa.token_loop` into `fa.qg_norm_rope` +
`fa.attend`. Launch counts per region are now per LAYER, not per layer per token.

| phase | total ms | ms/token | share |
|---|---|---|---|
| `pf mlp.gate_up` | 159.4 | 0.81 | 29.7% |
| `pf mlp.swiglu_down` | 146.8 | 0.74 | 27.4% |
| `pf la.in_proj_qkv_z` | 75.5 | 0.38 | 14.1% |
| `pf la.delta_rule` | 54.0 | 0.27 | **10.1%** |
| `pf la.out_proj` | 35.3 | 0.18 | 6.6% |
| `pf fa.qkv_proj` | 32.0 | 0.16 | 6.0% |
| `pf fa.o_proj` | 11.3 | 0.06 | 2.1% |
| `pf fa.attend` (append + causal attention + gate) | 9.6 | 0.05 | 1.8% |
| `pf la.in_proj_ab` (a/b GEMVs + sigmoid + log-decay) | 2.9 | 0.01 | 0.5% |
| `pf la.conv_split` (chunk conv1d + split/normalize) | 2.4 | 0.01 | 0.5% |
| `pf fa.qg_norm_rope` (query\|gate split + q/k norm + RoPE) | 1.1 | 0.01 | 0.2% |
| **INT4 projections, subtotal** | **460.4** | **2.33** | **85.9%** |
| the four ex-P6 regions | 16.0 | 0.08 | **3.0%** |
| norms + param casts | 5.8 | 0.03 | 1.1% |

**The attribution has inverted back.** The two sweep loops were 37.8% and are now 3.0% —
304.8 ms to 16.0 ms, an **18x** drop on the regions themselves. The INT4 projections are
**85.9%** of prefill again, which is where this investigation started, except that they are
now 2.33 ms/token rather than 119.0. Nothing else is above 10.1%.

This is also the measurement that settles what P6 was: 47,520 launches in 198.8 ms is
4.2 us each, and after batching the same work is 576 launches in 5.3 ms. The launch count
fell 82x and the time 37x, so the arithmetic under `la.token_loop` was ~5 ms hiding behind
~193 ms of launch overhead. `fa.token_loop` is the one place where the win was not purely
launch count: `full_attention_decode_kernel` ran 16 blocks on 48 SMs per token, and a
(head, token) grid multiplies its block count by N, so part of its 9.9x is occupancy.

### The same prefill after P7's split-K landed

377.8 ms accounted over the same 198-token prompt = **1.91 ms/token** (engine-reported
`prefill_ms` 415.1). Paired against the same tree with only `sym_int4_linear.cu` /
`ops_dispatcher` reverted: 487.6 ms accounted = 2.46 ms/token, `prefill_ms` 524.7 — so
**1.29x**, and note that the 2.46 is not the 2.71 the post-P6 table recorded (drift again;
the headline's note applies).

| phase | total ms | ms/token | share | vs. pre-split-K (mean us/launch) |
|---|---|---|---|---|
| `pf mlp.gate_up` | 140.2 | 0.71 | **37.1%** | 1132.7 → 1095.6 — *not split, by design* |
| `pf mlp.swiglu_down` | 72.3 | 0.37 | 19.1% | 1003.7 → 564.6 — **1.78x** |
| `pf la.in_proj_qkv_z` | 54.2 | 0.27 | 14.4% | 765.4 → 565.1 — **1.35x** |
| `pf la.delta_rule` | 49.6 | 0.25 | **13.1%** | 516.3 → 517.1 — untouched |
| `pf la.out_proj` | 19.1 | 0.10 | 5.1% | 330.3 → 199.4 — **1.66x** |
| `pf fa.qkv_proj` | 18.4 | 0.09 | 4.9% | 971.5 → 575.6 — **1.69x** |
| `pf fa.attend` | 6.3 | 0.03 | 1.7% | 197.2 → 196.2 — untouched |
| `pf fa.o_proj` | 6.3 | 0.03 | 1.7% | 326.7 → 196.0 — **1.67x** |
| `pf la.in_proj_ab` | 2.8 | 0.01 | 0.8% | untouched |
| `pf la.conv_split` | 2.3 | 0.01 | 0.6% | untouched |
| **INT4 projections, subtotal** | **310.5** | **1.57** | **82.2%** | |
| the four ex-P6 regions | 12.4 | 0.06 | 3.3% | |
| norms + param casts | 5.2 | 0.03 | 1.4% | |

**What moved and what did not.** Every projection whose grid was below saturation gained
1.35–1.78x; `mlp.gate_up` deliberately gained nothing, because its grid of 192 blocks
already filled the device and the rule leaves it on the bitwise single-split path. The two
non-projection phases are flat to within 0.2%, which is the control: split-K touched one
kernel and nothing else moved.

**`la.delta_rule` is now the largest non-projection phase at 13.1%**, up from 10.1% — not
because it got slower (517.1 vs 516.3 us) but because prefill around it shrank. The INT4
projections are 82.2%, down from 85.9%, and `mlp.gate_up` alone is now 37.1% of prefill: the
single widest phase, the one shape split-K does not help, and the one already against the
Tensor-pipe wall. §6 re-ranks on that.

## 4. Measured attribution — decode

Steady-state token, 128.6 ms accounted over 329 regions (engine-reported `decode_ms/4` =
129.1 ms, so 99.6% of wall covered).

| phase | total ms | share | notes |
|---|---|---|---|
| `dec mlp.swiglu_down` | 43.2 | 33.6% | int4 |
| `dec mlp.gate_up` | 29.2 | 22.7% | int4 |
| `dec la.in_proj_qkv_z` | 22.3 | 17.3% | int4 |
| `dec fa.qkv_proj` | 11.0 | 8.5% | int4 |
| `dec la.out_proj` | 10.4 | 8.1% | int4 |
| `dec fa.o_proj` | 3.8 | 3.0% | int4 |
| **INT4 projections, subtotal** | **119.9** | **93.2%** | |
| `lm_head + final norm` | 4.6 | 3.6% | bf16 GEMV, 2.03 GB |
| `dec fa.attn` | 1.4 | 1.1% | 8 layers, ctx ~200 |
| `dec la.scan` + `conv1d` + `split_norm` + `gated_norm` + `in_proj_ab` | 1.8 | 1.4% | the whole recurrence |
| 4 RMSNorm phases | 1.0 | 0.8% | |

Cross-check from the micro-benchmark, independent of the profiler: summing the measured
per-shape GEMV times over the stack's real launch counts (24 linear-attn layers x 6
projections + 8 full-attn layers x 7) predicts **114.2 ms/token** for the int4 projections,
against the **119.9 ms** the profiler measures for the same set. Two unrelated instruments,
agreeing to 4.8%.

Note `lm_head` runs at 2.03 GB / 4.6 ms = **442 GB/s**, and 2.03 GB / 3.2 ms = **636 GB/s**
in the faster runs — i.e. the *bf16* GEMV is already at the measured streaming ceiling (636
against a 625 GB/s probe; the probe and the GEMV differ in access pattern, so treat those as
equal). Same engine, same batch=1 GEMV problem, 15x the bandwidth of the int4 kernel. That is
the cleanest available evidence that the int4 kernel's problem is its own, not the engine's.

---

## 5. The kernel, and what the profiler says about it

```cuda
// src/kernels/sym_int4_linear.cu
const int o = blockIdx.x * blockDim.x + threadIdx.x;   // ONE THREAD per output row
for (int p = 0; p < words_per_row; ++p) {              // 512..1536 serial iterations
    const uint32_t w = wrow[p];                        // dependent 4-byte scalar load
    for (int t = 0; t < 8; ++t) {
        const float scale = __bfloat162float(srow[in_idx / group_size]);  // reloaded per element
        acc += x[in_idx] * (float)nib * scale;         // one serial accumulator
    }
}
```

Three independent defects: `out_features` is the only source of parallelism; the per-thread
walk is a dependent chain with nothing else in flight; and the group scale is re-fetched and
re-divided for all 8 elements of every word.

**Micro-benchmark, Qwen3.5 shapes** (`research/perf/bench_int4_gemv.cu`, bandwidth as
%theoretical-peak; v1 = one warp per row, lanes stride the row, `__shfl_down` reduction):

| projection | v0 (ships) | v1 (warp/row) | speedup |
|---|---|---|---|
| `in_proj_qkv` 8192x4096 | 432.0 us — **6.5%** | 68.0 us — 41.4% | **6.4x** |
| `in_proj_z` / `out_proj` / `o_proj` 4096x4096 | 431.5 us — **3.3%** | 35.6 us — 39.6% | **12.1x** |
| `k/v_proj` 1024x4096 | 431.4 us — **0.8%** | 12.8 us — 27.7% | **33.8x** |
| `gate/up_proj` 12288x4096 | 432.2 us — **9.8%** | 97.4 us — 43.4% | **4.4x** |
| `down_proj` 4096x12288 | 1301.5 us — **3.2%** | 101.0 us — 41.8% | **12.9x** |

The giveaway is the v0 column: **431 us whether `out_features` is 1024 or 12288**, and
exactly 3x that (1301 us) when `in_features` triples. v0's runtime is a function of
`in_features` alone. `out_features` is its only parallelism and it is not being used.

**`ncu` on the two mappings** (`in_proj_qkv` shape):

| metric | v0 thread/row | v1 warp/row |
|---|---|---|
| grid | (32,1,1)x(256,1,1) = 8192 threads | (1024,1,1)x(256,1,1) |
| `sm__warps_active` (% of peak) | **16.62%** | **88.21%** |
| `gpu__dram_throughput` (% of peak) | 7.00% | 36.60% |
| `sm__throughput` (% of peak) | 13.10% | 29.09% |
| `sm__inst_executed` per cycle active | 0.79 | 1.20 |
| duration | 494.5 us | 78.7 us |

v0 leaves 83% of the machine's warp slots empty. v1 fills them.

### Accuracy: the warp mapping is *better*, not merely different

Relative RMS error against an FP64 reference over identical dequantized weights, random data
(`research/perf/accuracy_int4_gemv.cu`):

| shape | v0 thread/row (ships) | v1 warp, strided lanes | v4 warp, contiguous lanes |
|---|---|---|---|
| 4096x4096 | 1.136e-06 | **1.115e-07** | 1.089e-07 |
| 12288x4096 | 1.085e-06 | **1.093e-07** | 1.075e-07 |
| 4096x12288 | 1.913e-06 | **1.495e-07** | 1.476e-07 |

**~10x more accurate**, because a 32-way tree reduction is pairwise summation where the
shipping kernel is a 4096–12288-term sequential sum. Contiguous lane spans buy nothing over
strided ones (1.08e-7 vs 1.11e-7), so there is no accuracy reason to give up v1's coalescing.

### End-to-end A/B

Same binary, same prompt. "before" is the thread-per-row kernel, measured through the same
instruments in the same session.

| | before | after | |
|---|---|---|---|
| `prefill_ms` / 198 tokens | 123.6 ms/token | **19.2 ms/token** | **6.4x** |
| prefill, phase-accounted | 122.0 | 18.8 | |
| decode, phase-accounted steady state | 128.6 ms/token | **23.3 ms/token** | **5.5x** |
| decode, engine-reported | 129.1 | 24.0 | |
| generated text | ` while the engine measures` | ` while the engine measures` | identical |
| decode vs. 9.5 ms roofline | 13.5x off | **2.5x off** | |

Decode is the mean of 16 consecutive phase tables (range 21.6–25.6 ms). A 4-token run reads
~30 ms/token because the token right after a 4-second prefill is clocked down — measure
decode over at least ~16 tokens on this machine.

### Parity, and the one test that had to change

- `ctest --preset validation-release` — **528/528 pass**.
- `Qwen35Hybrid.*` — **9/9 pass**. `MultiStepDecodeParity` min cosine 0.999905 (before:
  0.999924), argmax 16/16 against the HF dumps; `LinearLayer0Parity` mixer cosine 1.0;
  `VirtualRewindMatchesFreshDecode` cosine 1.0. The marginally lower cosine against an
  fp32-PyTorch reference is what a kernel that moved 10x closer to exact should do.
- `Qwen35Hybrid.BatchedPrefillMatchesSequential` — **its assertion was wrong and is now
  fixed.** It asserted exact argmax equality between the chunked and sequential *engine*
  paths. Those are two different algorithms over the same math, so they differ by fp32
  rounding; the test's own comment already conceded that "near-tied top-2 logits can flip
  argmax on rounding". On this prompt the numbers are decisive: the reference path's **top-2
  margin is 0.0053** while the **inter-path `max|dlogit|` is 0.0791** — the margin is 15x
  *smaller* than the rounding that separates the paths, so which token wins was never
  determined by the engine. An exact-argmax assertion there fails on any change that
  perturbs the logits at all, including one that moves both paths closer to the truth.

  Replaced by three assertions that keep the protective power and drop the coin-flip:
  cosine > 0.999 (unchanged — a real chunk-kernel bug collapses it); `max|dlogit|` < 1% of
  the logit range (measured 0.46% of a 17.26 range; a real bug is order-unity); and each
  path's top-1 inside the other's top-5. The test now prints the margin and the normalized
  delta so a future failure is diagnosable rather than mysterious.

---

## 6. Ranked candidates

Expected wins are stated against the baseline unless noted. "Measured" means a number in
this document; "reasoned" means it follows from one. P1, P4, P3, P6 and P7's split-K have
landed; **the open candidates now rank P7b (the staging bank conflicts, reaching 82.2% of
prefill), P3's leftover occupancy (13.1%), P7c, P2 (decode), P5** — the shares in each entry
below are against the **post-P7a** profile in §3, which is again a different table: split-K
removed the last parallelism deficit, so every INT4 projection now sits at 12.3–12.5
TFLOP/s against a Tensor pipe that is 74–76% busy.

**The one-line answer to "what next".** Prefill: **`la.delta_rule`**, now the largest
non-projection phase at 13.1% with 16.67% warp residency and two known serial parts. The INT4
projections come *second* now, and not through their staging: a nine-variant sweep on
2026-11-01 measured every cheap staging and occupancy lever on them and the best is 1.04x
(P7 item 2 — take it, it is six lines and bitwise, but it is not a lead). That kernel is
**latency-bound, not throughput-bound**: 72% of its cycles have no eligible warp with 3.5 of
12 warp slots filled, and halving its L1 traffic moved nothing. Software-pipelined staging,
the one lever that attacked latency rather than throughput, was then **tried and loses
13-29%**: every way of building it spends the registers or shared memory that hold the kernel
to 5 blocks/SM. So that kernel is measured out at the kernel level, and the only item left on
it is **INT8 tensor ops in quantized space** — a precision decision, because the dequantized
weight is currently exact in TF32, and the only direction that buys occupancy instead of
selling it. Decode: the GEMV's remaining gap to bandwidth
(P2), unchanged, and take the `ncu --set full` pass first. P5 is still last at this context
length and still would not be at 32k.

### P1 — Warp-per-row mapping for the INT4 GEMV · **LANDED 2026-10-31** · measured 6.4x prefill / 5.5x decode

One warp per output row, lanes striding the row in `int32` words, one `__shfl_down`
reduction. The scale lookup folds to one per word when `group_size % 8 == 0`; the generic
case keeps per-element indexing **inside the same warp mapping**, so an unusual
`group_size` costs a few extra lookups and never the parallelism — there is no
thread-per-row path left in the file. One `.cu` file, no format change, no config knob, no
new dependency.

Still open on this candidate: a **LongBench quality A/B** through
`benchmarks/run_longbench_harness.py` was not run (see §8). Note that the harness's
`PREFILL_COST` model now *over*-budgets this checkpoint by ~6x instead of under-budgeting it
by ~4x, so `--timeout-scale` needs revisiting — and the measured cost model for Qwen3.5
should be added to the harness the way GLM-4's was.

### P2 — Close the rest of the INT4 GEMV's gap to bandwidth · reasoned 1.5–2.4x on top of P1 · **decode-only since P4** · cost: 2–4 days, uncertain

Scope note: this is the GEMV, so since P4 it affects **decode only** — prefill at
`num_tokens == 64` routes to the batched GEMM, whose own limiter is P7 (whose split-K has
landed; see there). It is still the top decode candidate (the INT4 projections are 93.2% of decode's shape of work; see §4), and
nothing below has been re-measured since P1.

The kernel now sits at **36.6% of peak DRAM** with 88% warp residency and 29% SM
throughput — neither memory nor issue saturated, so ~2.4x remains to the 625 GB/s ceiling the
bf16 GEMV already reaches. Four variants were tried and **all plateau at 36–43%**:

| variant | result |
|---|---|
| v2: 16-byte `int4` loads (one load = one 32-element group = one scale) + `x` staged in shared | 36.5–41.1%, *slower* than v1 |
| v3: v2 + 4 independent FP32 accumulators | 37.3–41.6%, slower |
| v5: v1 + 4-deep `__ldg` batching (4 requests in flight per lane) | **identical** to v1 |

So the limiter is not per-lane load latency, not the FMA dependency chain, and not `x`-fetch
bandwidth. Remaining suspects: L2 bandwidth on the `x` re-read (every warp reads all of `x`;
8 scalar 4-byte reads per 4-byte weight word = 8x the DRAM traffic through L2), or
instruction issue on the nibble unpack (shift/and/sub/`I2F` per element).

- To confirm: one `ncu --set full` (or `MemoryWorkloadAnalysis` + `SchedulerStats`) pass on
  v1. That single profile decides between "cheaper dequant" (`prmt`/`lop3` nibble expansion,
  or `__dp4a` in quantized space the way `awq_gemv_kernel` already accumulates) and "fix the
  `x` path". **Do this before writing any more variants** — four were written blind and none
  helped.

### P3 — De-duplicate the Gram matrices in the chunked delta-rule kernel · **LANDED 2026-10-31** · measured 4.9x on the kernel, 1.24x on prefill

`gated_delta_chunked_prefill_kernel` (`src/kernels/ssm_kernels.cu`) computed three
quantities that are functions of `(t, s)` alone inside loops indexed by `(t, s, d)` or
`(i, d, s)` over the Dv=128 value channels, so each was recomputed 128 times:

| recomputed per value channel | was | now |
|---|---|---|
| `q_t·k_s` in the outputs stage (and its 2·Dk global loads) | ~35.1M MAC/head/chunk | a `C x C` shared tile, 266k |
| `exp(ℓ_t − ℓ_s)` in the outputs stage | 266k `__expf` | folded into that tile |
| `exp(ℓ_{C-1} − ℓ_s)` in the state carry | 1.05M `__expf` | 64, in a `s_dC[C]` array |

The fix is structural symmetry with the code immediately above it: the `(I + Ã)` tile was
already built exactly this way, so `s_QK` is a second `C x C` tile built in the *same* loop,
which also means each `k_s` row is read once and serves both Gram products. `exp(ℓ_t)` is
hoisted to `s_b[C]` as well. Shared memory goes to 33 KB/block, which is free here: the
launch is one block per value head (32), so a block never shares an SM regardless.

**Bitwise identical**, which is the right bar for removing pure redundancy rather than a
tolerance: 5,287,936 output floats over L ∈ {1, 7, 64, 65, 130, 256} compare byte for byte
against the pre-change kernel (`research/perf/bench_delta_rule.cu` builds the same harness
against two copies of `ssm_kernels.cu` for exactly this).
`BatchedPrefillMatchesSequential` independently reports the same `max|dlogit|` to 7 digits
(0.0875101) before and after.

Measured: the kernel 4.00 → **0.77 ms** per launch (`ncu`), `pf la.delta_rule` 247.4 → 50.3
ms, prefill 4.92 → **3.96 ms/token**. The limiter moved as predicted —
`sm__throughput` 31.74% → **18.47%** (the LSU pressure from the redundant global loads is
gone) with FMA at 4.79% and DRAM at 2.14%, and **warp residency unchanged at 16.67%**. So
what is left in this kernel is occupancy, not work: 32 blocks on 48 SMs leaves a third of
the GPU idle, and the single-threaded `s_ld` cumulative sum plus the forward substitution's
per-`t` barrier are the serial parts. Splitting heads across more blocks is the next step
here.

Post-split-K this is the **largest non-projection phase of prefill at 13.1%** (49.6 ms,
0.25 ms/token), up from 10.1% not because it moved — 517.1 us per launch against 516.3
before — but because prefill around it shrank 1.29x. It is second only to P7's remaining
staging items, and still the only phase besides the INT4 projections above 3%. Its known
headroom (occupancy, two serial parts) is unchanged and now worth a day.

### P4 — Batched Tensor-Core INT4 GEMM for prefill · **LANDED 2026-10-31** · measured 3.9x further on prefill

`launch_batched_sym_int4_gemm` in `src/kernels/sym_int4_linear.cu`, routed by
`LinearDispatcher::forward` at/above `RuntimeConfig::batched_gemm_threshold` (default 16),
so decode at `num_tokens == 1` still takes the untouched GEMV. Prefill
19.2 → **4.92 ms/token**; the kernel alone is **7.9x** over the (already 6.4x faster) GEMV
sweep on the Qwen3.5 shapes, 2.8x–11.6x depending on projection width.

Blocking, and why: BLOCK_M = 64 covers a whole prefill tile, so each weight byte is
dequantized **once per chunk** instead of once per token — that is the entire win.
BLOCK_N = 64 then sets how often the activation tile is re-read: A traffic is
(N/BLOCK_N)·M·K, so a 12288x4096 projection re-reads its 1 MB activation tile 192 times
(~192 MB, L2-resident) against 28 MB of weight from DRAM. The two are within ~2x, which is
the balance point; a narrower BLOCK_N would make the activation re-reads dominate.

Unlike AWQ this format packs **N-major** (`weight_packed[M][K/8]`: one int32 is 8 consecutive
*inputs* of one output row), so the B tile is staged by walking each output row's words along
K. AWQ's K-major mapping, where one word carries 8 *outputs*, has no analogue — this is the
one structural difference from `awq_gemm_batched_kernel`; the wmma half is the same. Section
1.2 of `docs/E8W5_BLACKWELLLLM_INTEGRATION.md` records the same split for the GEMV shapes.

**Precision.** The dequantized weight is *exact* in TF32: a nibble is an integer in [-8,7]
(≤4 mantissa bits) times a BF16 scale (8 bits), needing at most 11, and TF32 holds 11. The
activation is not — FP32→TF32 costs ~2^-12 per element, measured 2.1e-04 relative Frobenius
against FP64 where the GEMV itself is 1.1e-07. A hi/lo activation split
(`kSplitActivations`, one line) was built and measured: it cuts the error to 3.7e-05 but
costs 1.6x throughput, and the end-to-end gate barely notices either way —
`BatchedPrefillMatchesSequential`'s inter-path `max|dlogit|` goes from 0.458% to 0.507% of
the logit range. So the default is off, and the switch is left in place with both numbers
recorded next to it.

Open on this candidate: the kernel runs at ~15% of TF32 peak and ~6% of DRAM peak, so it is
bound by its staging path, not the Tensor Cores. That became **P7** — where the profile
showed the first reading to be misleading (the Tensor *pipe* is 74.5% busy while delivering
only 15% of nominal peak, so the instruction is the limit, not the staging) and the actual
first limiter to be the grid. P7's split-K has since landed; its remaining items still own
82.2% of prefill.

### P5 — Flash-decode the 256-wide gated attention · reasoned; **now 5.6% of decode at ctx 2048**, was 1.1% before P1 · cost: 3–5 days

`full_attention_decode_kernel` (`src/kernels/full_attention.cu`) is one block per query head
— 16 blocks on 48 SMs — with a block-wide reduction and **three `__syncthreads()` per
context token**, serial over the whole context. `ncu` confirms it: **15.3% warp residency,
1.16% SM throughput, 2.34% DRAM**, 3.2 us at ctx ~200. `paged_flash_attention.cu` is the real
flash kernel but caps at head_dim 128; `turboquant_attention.cu` already does warp-per-token
scores plus a two-phase context split at exactly this 256-wide geometry and should port.

Deliberately ranked low: at 1.2–1.4 ms/token it is ~5% of decode now that P1 has landed. Its cost grows
linearly in context, so it matters at ctx 32k and not at ctx 2k — **the ranking above is for
ctx ~2048 and would change at long context.** Measuring it at ctx 16k/32k before committing
is the obvious next step and was not done here.

### P6 — Collapse the per-token launch storms in chunked prefill · **LANDED 2026-10-31** · measured 18x on the two loops, 1.62x on prefill

The two chunk functions issued 10 and 8 launches **per token** — 15,360 and 4,096 per
64-token chunk across their 24 and 8 layers — on data as small as 32 floats. Over the
198-token prompt that is 47,520 launches for `la.token_loop` alone, 198.8 ms, **4.2 us
each**, which is the Windows WDDM launch cost and not arithmetic. Together the two loops were
37.8% of prefill.

Both are now one launch per stage per layer, 6 and 7 respectively. What was actually serial
turned out to be much less than the comments claimed:

| stage | verdict | how it batches |
|---|---|---|
| `in_proj_a` / `in_proj_b` ([32, 4096] bf16) | position-independent | one token-batched GEMV each; 128 launches → 2 |
| `sigmoid_inplace`, `gated_delta_logdecay` | already elementwise | called with `n = N*H` |
| the 4 `cudaMemcpyAsync` D2D scatters | **gone** | a batched GEMV's natural output layout IS token-major `[N, H]`, and the batched split writes the chunk q/k/v directly |
| `causal_conv1d_update` | genuinely state-carrying | but a depthwise causal conv of width Kw over the token axis, so output t is a closed form over inputs t-(Kw-1)..t (pre-chunk ones from the ring) and the ring is rewritten **once** |
| `ssm_split_norm_broadcast` | position-independent | batched, token-major output |
| `qg_split`, q/k RMSNorm, `gate_sigmoid_mul` | position-independent | the norms were already row-batched: pass `N*H` rows |
| `rope_partial_inplace` | depends on its OWN position only | a (head, token) grid rotating row t for `start_pos + t` |
| `kv_append` | distinct slot per (head, token) | one launch, no aliasing |
| `full_attention_decode` | **not serial at all** | once the whole chunk's K/V is in, token t attending over 0..`start_pos`+t IS the causal mask — not a dependency on token t-1 having attended |

**The genuinely order-dependent residue is two recurrences, and both are carried INSIDE a
kernel rather than across launches:** the conv1d ring (within and across chunks) and the
GatedDeltaNet state S (the chunked delta rule already did this). The only stage still swept
per token is the **compressed-KV** append — its ring write into an exact window plus a
per-row codec would alias if batched — and that is a decode-side feature
(`docs/TURBOQUANT_KV.md`), not a prefill path.

**Numerics: bitwise everywhere, and checked rather than asserted.** Every batched kernel is
compared BYTE FOR BYTE against a sweep of the single-token launcher it replaced, inside
CTest, over ragged token counts (1, 2, 3, 7, 63, 64, 65, 130), both conv kernel-width
extremes, a ragged channel count, three attention start positions, and the KV head count as
well as the query head count for RoPE. The accumulation order is preserved by construction:
the batched GEMV is the SAME warp-per-row FP32 kernel with a token axis on `grid.y`, not the
TF32 `launch_bf16_gemm_batched` (TF32 truncates the activation, and `a`/`beta` feed the
recurrence). At engine level `BatchedPrefillMatchesSequential` reports `max|dlogit|`
identical to seven digits (0.0875101, cosine 0.999993) before and after each commit, and the
generated text is byte-identical.

Measured, paired on the same tree and session. The "before" column is a **re-measurement**
of the post-P3 tree taken alongside the "after", not the numbers in the post-P3 table of §3
(191.6 / 101.7 / 293.3) — see the drift note in the headline for why that distinction is
load-bearing:

| | before | after | |
|---|---|---|---|
| `pf la.token_loop` | 198.8 ms | `la.in_proj_ab` 2.9 + `la.conv_split` 2.4 = **5.3 ms** | 37x |
| `pf fa.token_loop` | 106.0 ms | `fa.qg_norm_rope` 1.1 + `fa.attend` 9.6 = **10.7 ms** | 9.9x |
| the two loops together | 304.8 ms | **16.0 ms** | **18x** |
| prefill, engine-reported | 869.1 ms / 198 tok = 4.39 ms/token | 536.0 ms = **2.71 ms/token** | **1.62x** |
| decode | 26.6 ms/token | 24.8 ms/token | unchanged (drift) |

Decode is untouched by construction — it runs the single-token `step_*` paths, and every
batched kernel here is the same body with `grid.y == 1`, every offset zero. Confirmed per
phase: `dec fa.attn` 1.275 → 1.231 ms, `dec fa.qk_norm_rope` 0.131 → 0.138, `dec la.conv1d`
0.275 → 0.206 — all inside this machine's drift, which moved the whole post-P3 prefill
baseline 11% in the same window.

**How much was launch count and how much was anything else.** For the linear-attention loop,
essentially all of it: launches fell 82x, time 32x, and the 5.3 ms residue IS the arithmetic
(the per-token work was 32–4096 floats). For the full-attention loop, not all:
`full_attention_decode_kernel` was 16 blocks on 48 SMs per token, so a (head, token) grid
multiplies its block count by N and part of the 9.9x is occupancy, not launch overhead. That
also means `fa.attend` has the most run-to-run variance of any region here (6.3–11.5 ms over
three runs) — it is now the load-imbalanced kernel, blocks at larger t doing more work.

Also closed the CTest gap all nine touched kernels had. `causal_conv1d_update`'s only test
was in `tests/standalone/` (which CTest does not run); `split_norm_broadcast`, `qg_split`
and `full_attention_decode` had none anywhere; `kv_append` and `rope_partial` were only
exercised incidentally by `test_kv_evict` / `test_rope_interleaved`, with nothing checking
either against a reference. Each new kernel is now checked against BOTH the single-token
launcher (exactly) and an FP64 reference (to tolerance) — the second bar matters because
"equals the sweep" alone would be self-referential when the sweep was never checked. One of
those tests earned its keep on the first run: it caught an in-place aliasing contract
written into the conv kernel's header that is **false** (input t feeds outputs t..t+Kw-1, so
pointing `d_out` at `d_x` corrupts the sliding window). The contract now says the opposite
and a test pins it.

### P7 — The batched INT4 GEMM: not enough blocks, then bank conflicts · **item 1 (split-K) LANDED 2026-10-31, measured 1.29x on prefill; items 2–4 open and now reach 82.2% of prefill**

With P6 in, prefill has no launch-bound phase left and the INT4 projections are 85.9% of it
again — at 2.33 ms/token instead of the 119.0 this investigation started from. The kernel is
`sym_int4_gemm_batched_kernel` (`src/kernels/sym_int4_linear.cu`), the one P4 added.
`mlp.gate_up` (159.4 ms, 29.7%) and `mlp.swiglu_down` (146.8 ms, 27.4%) carry it, with
`la.in_proj_qkv_z` a third at 14.1%.

**The profile was taken before writing anything, and it ruled out both suspects this entry
originally named.** Raw reports: `research/perf/ncu_p7_gate_12288x4096.txt` and
`ncu_p7_down_4096x12288.txt`; driver: `research/perf/prof_batched_int4.cu`.

#### What the shapes alone already say

One launch per shape at the prefill tile T = 64, unprofiled, mean of 30:

| shape | grid | waves/SM | time | weight GB/s | GFLOP/s |
|---|---|---|---|---|---|
| `mlp.gate/up_proj` 12288x4096 | 192 | 0.80 | 533 us | 53.1 | **12,080** |
| `fa.q_proj` / `la.in_proj_qkv` 8192x4096 | 128 | 0.53 | 432 us | 43.7 | **9,938** |
| `la.out_proj` / `fa.o_proj` 4096x4096 | 64 | 0.27 | 328 us | 28.7 | **6,539** |
| `mlp.down_proj` 4096x12288 | 64 | 0.27 | 988 us | 28.6 | **6,518** |

**Throughput is a function of the grid size and nothing else.** The last two rows differ by
3x in K and by 3x in total work, and deliver the *same* GFLOP/s to three digits, because
they launch the same 64 blocks. The grid is `(M/BLOCK_M_out, T/64)` = `(M/64, T/64)`, and at
the prefill tile `grid.y == 1` — so **the entire GEMM's parallelism is `M/64` blocks.** With
128 threads per block and a 5-blocks-per-SM occupancy limit, 48 SMs offer 240 block slots:
`down_proj` fills 27% of them, `gate_proj` 80%, and nothing ever reaches a second wave to
hide the tail. There is no split-K.

`ncu` confirms it where it hurts most — `down_proj` (4096x12288), the 27.4% phase:

| | `gate_proj` 12288x4096 | `down_proj` 4096x12288 |
|---|---|---|
| grid / waves per SM | 192 / 0.80 | **64 / 0.27** |
| theoretical occupancy | 41.67% | 41.67% |
| **achieved occupancy** | 30.32% | **11.13%** |
| active warps per scheduler (of 12) | 3.62 | **1.33** |
| Compute (SM) throughput | 73.36% | **31.80%** |
| L1/TEX throughput | 67.52% | 30.30% |
| DRAM throughput | 7.85% | 4.20% |
| L2 hit rate | 86.07% | 83.62% |

#### Then: 76% of all shared-memory traffic is bank conflicts

Identical on both shapes (it is structural, not shape-dependent): **34,676,736 of 45,735,936
shared wavefronts are excessive — 75.8%**, which is `ncu`'s top-ranked recommendation on both
(est. 74.4% / 75.6%). Attributed by SASS mnemonic:

| | share of excessive | actual wavefronts | ideal | N-way |
|---|---|---|---|---|
| WMMA fragment loads (`LD.E`, 80 inst) | **86.2%** | 37.75M | 7.86M | **8.0** |
| `Bs` staging stores (`STS`, 12 inst) | 13.6% | 7.86M | 3.15M | 4.0 |
| `Cs` epilogue (`ST.E.64`) | 0.2% | 0.10M | 0.02M | 8.0 |

The cause is one line of arithmetic repeated twice. **Both staging arrays have a leading
dimension that is an exact multiple of 32 floats** — `As_hi` is `ld = kBK = 32`, `Bs` is
`ld = kBN = 64` — and 32 floats is exactly the 128-byte shared-memory bank width, so every
row of every fragment starts in bank 0. `load_matrix_sync` then reads 8 or 16 rows that all
alias the same bank: 8-way. The `Bs` store is the same mistake seen from the other side —
a thread scatters 8 dequantized values *down a column* with stride `kBN`, and the four lanes
that share an output column `n` (because `n = i / 4`) hit one bank: 4-way.

#### Why this is worth less than it looks, and where the real ceiling is

On `gate_proj` the **Tensor pipe is already 74.5% utilized** (`sm__pipe_tensor_cycles_active`
74.49%, 6,291,456 tensor instructions — four hardware ops per `wmma::mma_sync`). So removing
*all* shared-memory inflation on that shape buys at most **1/0.745 = 1.34x**: the Tensor pipe
is the next wall, immediately. The "~15% of TF32 peak" figure in P4 is therefore misleading
as a headroom estimate — the pipe is near saturation while *delivering* 12.1 TFLOP/s, which
means the limit is the instruction, not the staging: `wmma` 16x16x8 TF32 with FP32 accumulate
yields ~1024 FLOP per hardware op and TF32 is rate-limited on this consumer part. Going past
1.34x on the wide shapes is a **precision decision** (BF16 inputs, or INT8 tensor ops in
quantized space the way `awq_gemv_kernel` already accumulates), not a staging one — and the
weights are *exact* in TF32 by construction (see P4's PRECISION note), so that trade has to
be argued on numerics.

On the narrow shapes the Tensor pipe is only 31.8% busy, so there the ceiling is ~3.1x and
the fix is parallelism, not staging.

#### Ranked work, with the profile behind each item

1. **Split-K · LANDED 2026-10-31 · measured 1.29x on prefill, 1.14–2.84x per shape.**
   See the subsection below.
2. **Pad the two staging leading dimensions** (`kBK` 32 → 36, `kBN` 64 → 68).
   **MEASURED 2026-11-01: worth 1.04x, not the 1.34x reasoned for it** — see "What the
   staging levers are actually worth" below, which is also where the reasoning went wrong.
   Still worth taking: it is six lines, bitwise, free in occupancy, applies to 82.2% of
   prefill, and it makes the kernel markedly *less* run-to-run variable. Just not a lead.
   The bank conflicts are real and the padding does remove them (4.8-way → 1.8-way,
   excessive shared wavefronts 75.8% → 50%, L1/TEX throughput 69.6% → 38.5%); what is not
   real is the idea that they were costing time.
3. **Coalesce the `packed` reads.** 1,966,080 excessive sectors, 21% of 9,535,488 (est.
   19.6% / 10.7%). Four consecutive lanes read four consecutive words of ONE output row and
   then jump a whole row, so each quad touches its own sector. This *is* the N-major B-tile
   suspect this entry originally named — it is real, and it is third. Also unchanged by
   split-K (same sector counts).
4. **Ruled out: the A-tile re-read count.** DRAM throughput is 7.85% / 4.20% and the L2 hit
   rate 86.07% / 83.62% at 13.1% of L2 throughput. The 192 MB of L2 activation re-reads that
   `BLOCK_N = 64` implies are not costing anything measurable. P4's balance argument was
   right; leave `BLOCK_N` alone. Split-K does not change it either: DRAM went 4.20% → 8.72%
   and the L2 hit rate 83.62% → 86.85% on `down_proj`, both still nowhere near a limit.

#### What the staging levers are actually worth · **MEASURED 2026-11-01**

With split-K in, every INT4 projection sits at 11.9–12.5 TFLOP/s and the question became
what breaks that ceiling. Nine kernel variants were built against **scratch copies** of
`src/kernels/sym_int4_linear.cu` (so the repo file was never touched and a parallel session
could keep editing it) and driven through `research/perf/prof_batched_int4.cu` by putting the
copy's include directory ahead of `-I src` — the same override trick `build_ssm.bat` uses for
the SSM kernels. Best of two interleaved repeats, T = 64, mean of 30, microseconds:

| variant | 12288x4096 | 8192x4096 | 4096x4096 | 4096x12288 | 1024x4096 | verdict |
|---|---|---|---|---|---|---|
| baseline (post-split-K) | 513.2 | 345.5 | 179.7 | 516.0 | 101.7 | — |
| **pad both staging lds** (32→36, 64→68) | **491.7** | **324.8** | **173.3** | **496.4** | 95.1 | **1.04x everywhere; take it** |
| …plus padding the epilogue C tile | 500.2 | 342.0 | 174.9 | 504.5 | 95.6 | nothing further (it was 0.2% of the conflicts) |
| `kBN` 64 → 32 | 585.8 | 427.7 | 204.0 | 603.9 | **73.0** | 0.85x wide, **1.39x** on 1024 |
| `kBN` 64 → 128 | — | — | — | — | — | illegal access: breaks the C-aliasing invariant |
| `kBK` 32 → 64 | 742.5 | 486.3 | 257.8 | 790.9 | 109.4 | 0.65–0.70x: shared halves blocks/SM |
| 8 warps/block (256 threads, 2 frags each) | 592.1 | 362.6 | 186.4 | 532.3 | 101.3 | 0.87–0.97x |
| 8 warps + `__launch_bounds__(…, 4)` | 501.8 | 332.5 | 174.9 | 520.0 | **79.7** | ~neutral wide, **1.28x** on 1024 |
| pad + `__launch_bounds__(128, 8)` | 615.8 | 417.0 | 206.2 | 674.1 | 173.7 | 0.75–0.59x |

**The decisive measurement is that padding worked and bought almost nothing.** `ncu` on the
12288x4096 shape, before and after:

| | baseline | padded |
|---|---|---|
| shared-load bank conflicts | 4.8-way | **1.8-way** |
| excessive shared wavefronts | 34,676,736 (75.8%) | **11,083,776 (50%)** |
| L1/TEX cache throughput | 69.55% | **38.53%** |
| Compute (SM) throughput | 75.95% | 76.30% |
| duration under `ncu` | 615.6 us | 618.4 us |
| `No Eligible` | 72.17% | 72.64% |
| active warps per scheduler (of 12) | 3.65 | 3.46 |

Half the L1 pressure came off and the kernel did not get faster. So `ncu`'s "Est. Speedup
74.4%" rule was wrong — those rules price a resource as if it were the limiter — and so was
the 1.34x this document reasoned from "the Tensor pipe is 74.5% busy, so everything else can
be worth at most 1/0.745". **Both mistakes are the same mistake: treating a throughput number
as a latency budget.** The kernel is latency-bound. 72% of cycles have no eligible warp, with
3.5 of 12 warp slots filled, and that figure does not move when you remove work.

**And the occupancy that would fix it cannot be bought.** Registers (94–96/thread) *and*
shared memory (16.4 KB) both bind at exactly 5 blocks/SM, so theoretical occupancy is 41.67%
and achieved 30%. Every attempt to raise it lost: `__launch_bounds__(128, 8)` costs 25–41%
(the compiler cuts registers past the point the kernel can afford), and splitting the tile
across 8 warps costs 3–13% because each warp then does half the MMA while the staging
contention doubles. The two levers only pay on the smallest shape, 1024x4096, where the tile
is too coarse for the work — `kBN` 32 is 1.39x there and 8 warps 1.28x — which is a
**shape-dependent tile**, not an occupancy fix, and would be picked the way split-K already
picks its factor.

The prefill token tile is a fourth lever and an engine-level one (`m_token_capacity`, not this
kernel). Per-token GEMM cost, us/token:

| | T=64 | T=128 | T=256 |
|---|---|---|---|
| baseline 12288x4096 | 8.50 | 7.76 | 8.32 |
| padded 12288x4096 | 7.72 | 7.38 | **7.11** |
| padded 4096x12288 | 7.80 | 7.43 | 8.74 |

T = 128 is ~4–5% better per token than T = 64 and T = 256 is shape-dependent, so padded plus
T = 128 is ~1.15x over today on the MLP shapes. Worth an experiment, but it widens every
chunk buffer in `Impl` and changes the delta-rule and attention chunk work too, so it is not
a GEMM decision and nothing here settles it.

#### Software-pipelined staging · **TRIED 2026-11-01, loses 13–29%**

The sweep above left exactly one lever standing — overlap the staging of step `k0+1` with the
MMA of step `k0` instead of alternating behind a `__syncthreads()` — because it is the only
one that attacks latency rather than some pipe's throughput, and the kernel is latency-bound.
It was built three ways and all three lose. Best of two interleaved repeats, us:

| variant | 12288x4096 | 4096x4096 | 4096x12288 | regs/thread | static shared | theoretical occupancy | FP64 rel error |
|---|---|---|---|---|---|---|---|
| padded (the sweep's winner) | **518.3** | **199.3** | **525.0** | 96 | 17.92 KB | **41.67%** | 2.08e-04 |
| A straight from global, no pipeline | 531.5 | 210.8 | 570.1 | — | ~9.5 KB | — | 4.28e-04 |
| full pipeline (global A + double-buffered B + 1 barrier + prefetch registers) | 642.1 | 233.7 | 616.2 | **128** | **24.58 KB** | **33.33%** | 4.28e-04 |
| double-buffered B only, no prefetch registers | 628.4 | 209.6 | 627.4 | — | 24 KB | — | *incorrect as written* |

**Why it loses, and it is the same reason three times: every way of pipelining spends the
exact resource that sets occupancy, and occupancy is already the binding constraint.** The
full pipeline takes registers from 96 to 128 (the prefetch slots: 2 words plus 2x8 scales per
thread) and shared from 17.92 to 24.58 KB (the second B buffer), which drops theoretical
occupancy from 41.67% to **33.33%** — 5 resident blocks to 4. On a kernel whose problem *is*
too few resident warps, buying fewer stalls per warp with fewer warps is self-defeating.

**The enabler backfired too.** Dropping the A staging tile was supposed to pay for the second
B buffer (`load_matrix_sync` can read global directly, and warp `w` needs exactly its own 16
rows, so there is no duplicated traffic). But it does not remove the traffic, it moves it from
shared to L1: **L1/TEX throughput goes 39.15% → 69.56%**, straight back to where the unpadded
baseline sat, because 16 rows at a 16 KB stride is a worse access pattern from global than
from shared. On its own, without any pipelining, it is already neutral-to-negative.

**And it costs accuracy, which corrected a belief about the kernel.** Loading fp32 from global
into a `precision::tf32` fragment **truncates**; `wmma::__float_to_tf32` rounds. The FP64
relative error doubles exactly, 2.08e-04 → 4.28e-04. So the pre-round on the way into shared
is a genuine no-op for **B** — a nibble times a bf16 scale is exact in TF32, as P4's PRECISION
note says — but it is *not* a no-op for **A**, where it is worth a factor of two. Staging the
activation through shared is therefore a numerics choice as well as a performance one, which
the kernel's comment did not say and now should.

The register-free double-buffer (fourth row) is listed for completeness and is **incorrect as
written**: staging step `k0+1` clobbers the single A tile the current MMA is still reading, so
A would have to be double-buffered too — 32 KB, 3 blocks/SM. It was not finished because the
shared-memory arithmetic settles it before correctness does, and because it is already slower
than the padded kernel at 24 KB.

**So the batched GEMM is measured out at the kernel level.** Nine variants plus three
pipelines: one wins, by 1.04x. Everything that could plausibly help costs registers or shared
memory, and this kernel converts either into lost warps faster than it converts them into
saved cycles. Do not spend another day on its staging layout or its tile shape.

**The one structural direction left** is the instruction and the data path, and it is
attractive for a reason the sweep makes precise: 12.4 TFLOP/s at ~76% pipe utilization means
~16 TFLOP/s is all `wmma` 16x16x8 TF32 with FP32 accumulate gives on this consumer part, and
**INT8 tensor ops in quantized space** (the way `awq_gemv_kernel` already accumulates) would
attack the binding constraint from the right side rather than spending it — an int8 staged
tile is a quarter the shared memory of an fp32 one, so it buys occupancy instead of selling
it. That is a numerics decision, since the dequantized INT4 weight is currently *exact* in
TF32 by construction, and it has to be argued against the golden dumps. It is also the only
remaining item on this kernel that is not already measured and rejected.

#### P7 item 1 — Split-K · **LANDED 2026-10-31** · measured 1.29x on prefill

`grid.z` now carries `splits` disjoint K slices; each writes its own `[T, M]` fp32 plane of a
caller-owned partials buffer and a second kernel sums the planes. Paired micro-benchmark,
same binary, T = 64, mean of 30 (`research/perf/prof_batched_int4.exe <M> <K> 64 30 32 {1,0}`,
where the last argument is 1 for the single-split path and 0 for the launcher's rule):

| shape | base grid | splits | single-split | split-K | | GFLOP/s |
|---|---|---|---|---|---|---|
| `mlp.gate/up_proj` 12288x4096 | 192 | **1** | 518.1 us | 519.2 us | — | 12,434 → 12,408 |
| `fa.q_proj` / `la.in_proj_qkv` 8192x4096 | 128 | 3 | 396.2 us | 346.2 us | **1.14x** | 10,840 → 12,407 |
| `la.out_proj` / `fa.o_proj` 4096x4096 | 64 | 3 | 319.6 us | 179.9 us | **1.78x** | 6,719 → 11,940 |
| `mlp.down_proj` 4096x12288 | 64 | 3 | 959.1 us | 516.9 us | **1.86x** | 6,718 → 12,463 |
| `fa.k/v_proj` 1024x4096 | 16 | 8 | 288.3 us | 101.4 us | **2.84x** | 1,862 → 5,293 |
| (2048x4096, for the trend) | 32 | 6 | 294.7 us | 113.5 us | **2.60x** | 3,644 → 9,464 |

**Everything lands at 12.3–12.5 TFLOP/s, which was the 192-block shape's number all along.**
That was the target this item was given, and it is also its ceiling: `ncu` on the split
`down_proj` now reports *Tensor is the highest-utilized pipeline (76.3%)*, where the
unsplit one read 31.8% SM throughput and `gate_proj` already read 74.5%. The narrow shapes
have converged onto the wide ones' limiter, which is the instruction, not the grid. The two
smallest shapes do not reach it — 1024x4096 tops out at 5,293 GFLOP/s even at 8 splits,
because 537 MFLOP cannot amortize 128 blocks' worth of epilogue — but they are 4.9% of
prefill and they still gained the most.

`ncu --set full` on `down_proj` (4096x12288), the shape this item was aimed at, before and
after — the whole occupancy deficit is gone:

| | single-split | split-K (3) |
|---|---|---|
| grid / waves per SM | 64 / 0.27 | **192 / 0.80** |
| theoretical occupancy | 41.67% | 41.67% |
| **achieved occupancy** | 11.13% | **30.95%** |
| achieved active warps per SM (of 48) | 5.33 | **14.85** |
| Compute (SM) throughput | 31.80% | **76.29%** |
| L1/TEX throughput | 30.30% | 70.15% |
| DRAM throughput | 4.20% | 8.72% |
| L2 hit rate | 83.62% | 86.85% |
| excessive shared wavefronts | 75.8% | 75.8% — *untouched, see item 2* |

Those are `gate_proj`'s numbers (30.32% occupancy, 73.36% SM throughput, 3.62 warps per
scheduler) reproduced on a shape that was at a third of them.

**The split count is chosen by the launcher, never per call site** (extension pattern #2),
from a cost model calibrated on the sweep rather than a constant:

    cost(s) = ceil(s * base_grid / sm_count) * k_per_split(s)

— how many blocks pile onto the most-loaded SM, times how much K each one owns — minimized
over the candidates, **ties going to the smallest `s`**. Three things that model has to get
right and does. (a) `mlp.gate_up` at base grid 192 is a tie between 1 and 2 splits, and
measurement agrees it should not split: 2 splits is 0.8% *slower*, inside this machine's
drift, and the tie-break keeps the bitwise path for the phase that is 37.1% of prefill.
(b) 2 splits at base grid 128 puts 256 blocks into a 240-slot wave and measured **422 us
against 400 for no split at all** — throughput is not monotone in grid size, and a naive
"grow the grid to one wave" rule picks exactly that case. (c) nothing beyond ~4 blocks/SM
helps, so the grid is capped at 8 blocks/SM, which is also what bounds the scratch.

**Determinism, deliberately, over `atomicAdd`.** The cross-split reduction is a second
kernel summing the planes in ascending split order, one thread per output element. An
atomic epilogue would have been shorter and needed no buffer, but it is neither bitwise
stable nor run-to-run reproducible, and this engine's gates compare logits.
`SplitKIsRunToRunDeterministic` pins it with `memcmp` across repeated launches.

**Not bitwise, and slightly MORE accurate** — the same shape of result P1 had. Slicing the K
reduction reassociates an fp32 sum, so `BatchedPrefillMatchesSequential` had to move; it
moved the right way, because 3 slices summed and then added is shallow pairwise summation
where the single-split kernel ran one long accumulation:

| | before | after |
|---|---|---|
| cosine | 0.999993 | **0.999995** |
| `max|dlogit|` | 0.0875101 | **0.0831532** |
| as a share of the 17.2637 logit range | 0.506902% | **0.481664%** |

For scale: P4's TF32 activation truncation moved that figure 0.458% → 0.507% and was
accepted. This moved it back to 0.482%. `MultiStepDecodeParity` is unchanged (min cosine
0.999905, argmax 16/16) because decode never reaches this kernel.

**Scratch, and where it lives.** `[splits, T, M]` fp32, owned by `LinearDispatcher`
alongside the FP8 per-token scale buffer it already owned — quantization-path state no
caller should know about. Sized **once at construction from the device, not per
projection**: the rule caps `splits * base_grid` at the grid cap, and the tiling caps
`T * M` at `base_grid * kBM * kBN`, so `kMaxGridBlocksPerSm * sm_count * kBM * kBN` floats
(**6 MB** on a 48-SM part) bounds every shape this checkpoint can ask for, whatever M, K and
T are. That bound is exactly tight enough that the buffer never clamps the rule.

**Gates.** validation-release **570/570** (563 + 7 new in
`tests/validation/test_sym_int4_linear.cpp`), benchmark-release 34/34,
integration-release 61/61, `Qwen35Hybrid.*` 9/9.

### Not pursued

- **`lm_head` in bf16 (2.03 GB/token, now 15.8% of decode, was 3.6% before P1).** It already
  runs at the measured streaming ceiling, so the only win is reading fewer bytes —
  quantizing it, or a top-k/sampled softmax. That is a quality decision, not a performance
  bug, and out of scope here.
- **KV-cache layout / paging.** `fa.attn` reads ~134 MB/token at ctx 2048 and costs 1.1%.
  Nothing to chase at this context length.

---

## 7. Instruments and artifacts

| path | what |
|---|---|
| `src/kernels/sym_int4_linear.cu` / `.cuh` | **P1 + P4 + P7a.** One warp per output row for the GEMV (templated on whether `group_size` is word-aligned; no thread-per-row path remains), plus `sym_int4_gemm_batched_kernel`, the TF32 batched GEMM with the `kSplitActivations` precision switch — and now the split-K axis on `grid.z`, `sym_int4_splitk_reduce_kernel` (fixed-order, no atomics), `choose_splits` (the one cost-model rule, with the measured table behind it in the comment) and `sym_int4_gemm_splitk_workspace_floats()`. One kernel body: `gridDim.z == 1` is passed `k_per_split == K`, so the single-split path is the pre-split-K launch verbatim. |
| `src/core/ops_dispatcher.cpp` / `.h` | `COMPRESSED_TENSORS_INT4` routes to the batched GEMM at/above `batched_gemm_threshold`; E8W5 is now the only format that still sweeps. **P7a:** owns `d_splitk_partials` (a `DeviceBuffer<float>`, Roadmap #3), allocated in the ctor for int4 checkpoints only and sized from the device once, and passes it on every batched int4 call with `force_splits = 0`. |
| `src/kernels/ssm_kernels.cu` | **P3 + P6.** `s_QK` and `s_dC`/`s_b`: the Gram tile and decay vectors the kernel used to recompute per value channel. Plus `causal_conv1d_chunk_kernel` (the whole chunk's depthwise conv in one launch, ring carried in and out once) and the token axis on `split_norm_broadcast_kernel` / `gated_delta_logdecay_kernel`. |
| `src/kernels/full_attention.cu` / `.cuh` | **P6.** Token axis on `grid.y` for `qg_split`, `rope_partial`, `kv_append` and `full_attention_decode`, with the head stride taken from `gridDim.x` so `grid.y == 1` is the untouched decode launcher. One body each — no second copy to drift. The batched attention's HARD CONTRACT (the chunk's K/V must already be appended) is in the header. |
| `src/kernels/bf16_linear.cu` / `.cuh` | **P6.** `launch_bf16_gemv_batched`: the same warp-per-row FP32 GEMV with a token axis, deliberately NOT the TF32 `launch_bf16_gemm_batched`, so `in_proj_a`/`in_proj_b` stay bitwise per row. The header says why. |
| `src/core/engine.cpp` | **P6.** `step_linear_attention_chunk` and `step_full_attention_chunk` have no per-token loop left (bar the compressed-KV append); the comments at each state what is actually order-dependent and what was only assumed to be. |
| `tests/validation/test_ssm_chunk_assembly.cpp` | **new, 13 tests.** The linear-attention chunk assembly: chunk conv1d, batched split/normalize, batched bf16 GEMV, batched log-decay, width-agnostic sigmoid. Each against the single-token launcher BYTE FOR BYTE and against an FP64 reference, over ragged token counts, both conv widths and a ragged channel count. |
| `tests/validation/test_full_attention_chunk.cpp` | **new, 9 tests.** The gated full-attention chunk: `qg_split` (including the query\|gate layout itself), batched partial RoPE (including the pass-through tail beyond `rotary_dim`, and the KV head count), batched `kv_append` (including that carried history outside the window survives), and the batched attention against both the sweep and FP64, plus a GQA-mapping test that zeroes one KV group's V plane. |
| `tests/validation/test_gated_delta_chunk.cpp` | **new, 5 tests.** This kernel had no CTest coverage either (`tests/standalone/test_gated_delta_chunk.cu` carries its own private COPY of it, so it cannot catch a production regression). Drives the real launcher against an FP64 sequential single-token recurrence: C=1 collapse, partial chunk, exact chunk, state carry across boundaries, and both decay extremes. |
| `tests/validation/test_sym_int4_linear.cpp` | **15 tests** (8 for P4, **+7 for P7a**). This format had no CTest coverage at all before (its only test was in `tests/standalone/`, which CTest does not run): GEMV and batched GEMM vs an FP64 reference on the real shapes, every group size including one that splits an int32 word, ragged token/output/reduction edges, `BatchedAgreesWithGemvRowByRow`, and the residual-accumulate contract. The split-K seven: the real shapes at forced splits 1/2/3 against both FP64 and the single-split path; ragged slices (a `K` the split count does not divide, a `K` that is not a multiple of `kBK`, and a scale group wider than a slice); `SplitKSingleSplitIsBitwiseIdentical` (`memcmp`, three ways of asking for one split); `SplitKIsRunToRunDeterministic` (`memcmp` across repeats — the contract that forbids `atomicAdd`); the rule's two jobs, predicted from the public workspace bound rather than a hardcoded SM count; the residual accumulate applied exactly once; and a deliberately undersized workspace, which must cost throughput and never correctness. |
| `tests/integration/test_qwen3_5_hybrid_integration.cpp` | `BatchedPrefillMatchesSequential`: exact-argmax assertion replaced by cosine + normalized `max|dlogit|` + reciprocal top-5 membership, and it now prints the top-2 margin. |
| `src/core/phase_profiler.h` | Header-only CUDA-event phase profiler, `BLACKWELL_PROFILE=1`. Contracts in the header: flat non-overlapping regions, no sync until report, single-threaded, zero cost when off. |
| `src/core/engine.cpp` | `PROF_SCOPE` regions in `step_linear_attention`, `step_full_attention`, the three `step_mlp_*`, `step_final_ops`, `step_linear_attention_chunk`, `step_full_attention_chunk` and `run_chunk_hybrid`'s MLP; one `report()` call each in `prefill_status` and `forward_status`. |
| `research/perf/bench_int4_gemv.cu` | GEMV micro-benchmark, 5 thread mappings, Qwen3.5 shapes, + a streaming-read ceiling probe. |
| `research/perf/accuracy_int4_gemv.cu` | Relative RMS error vs an FP64 reference on random data. |
| `research/perf/build.bat`, `build_release.bat` | `vcvars64` + CUDA-include wrappers (standalone nvcc / Release preset). |
| `research/perf/make_serve_input.py` | Writes a `--serve` stdin script, so the engine can be driven with no Python in the profiled process tree. |
| `research/perf/bench_delta_rule.cu` + `build_ssm.bat` | Delta-rule kernel vs an FP64 sequential reference, and the bitwise A/B rig: `build_ssm.bat <bench> <path-to-old-ssm_kernels.cu>` builds a second binary against any other copy of the file, and each run dumps its outputs so the two can be compared byte for byte. |
| `research/perf/bench_batched_int4.cu` | Batched GEMM vs the GEMV sweep and an FP64 reference. `#include`s the production kernel, so there is no second copy of it. Built with `build_inc.bat` (adds `-I src`). |
| `research/perf/prof_batched_int4.cu` | **P7 + P7a.** One shape of the batched GEMM, nothing else — no reference, no sweep — so `ncu --set full` (40 replay passes per launch) is practical and sees exactly one kernel name. `prof_batched_int4.exe <out> <in> [T] [iters] [group] [splits]`; prints us, weight GB/s and GFLOP/s. Both shape tables in P7 come from this. `splits` runs over the same workspace the engine passes: **0 (default) is the launcher's rule**, 1 forces the single-split path the pre-split-K reports were taken with, > 1 forces a count. Add `-lineinfo` to the build line for `ncu`'s source attribution. The 2026-11-01 staging sweep drove nine kernel variants through it without touching the repo file, by putting a scratch copy of `sym_int4_linear.cu`'s directory ahead of `-I src` — the same override `build_ssm.bat` does for the SSM kernels, and what let the sweep run while a parallel session edited that file. |
| `research/perf/sweep_splitk_int4.cu` | **P7a, new.** Forces every split factor on each of the four real prefill shapes and scores each against the single-split result, which is how `choose_splits`'s cost model was calibrated instead of guessed — including the two cases a naive "grow the grid to one wave" rule gets wrong. Allocates 16x the production bound on purpose, so a forced factor is measured rather than clamped by the buffer. |
| `research/perf/ncu_p7_gate_12288x4096.txt`, `ncu_p7_down_4096x12288.txt` | **P7.** Raw `ncu --set full` reports for the two MLP shapes on the single-split kernel, which is where every number in P7's profile comes from — the 75.8% excessive shared wavefronts, the 11.13% vs 30.32% achieved occupancy, and the 74.5% Tensor-pipe utilization that caps what fixing the first two is worth. |
| `research/perf/ncu_p7_splitk_down_4096x12288.txt` | **P7a, new.** The same `down_proj` shape after split-K: grid 64 → 192, achieved occupancy 11.13% → 30.95%, SM throughput 31.80% → 76.29%, *Tensor is the highest-utilized pipeline (76.3%)* — and the shared-memory bank conflicts byte-for-byte unchanged, which is why item 2 is still open and still worth 1.34x. |
| `research/perf/profile_*.txt` | Raw captured profiles. `profile_legacy_paged.txt` is the pre-P1 baseline every "before" number comes from; `profile_landed_16.txt` is post-P1; `profile_p4_16.txt` is post-P4; `profile_p3_16.txt` is post-P3; `profile_p6_16.txt` is post-P6; `profile_p7a_16.txt` is post-split-K, with `profile_p7a_before_16.txt` its paired pre-split-K re-measurement from the same session (2.46 ms/token, not the 2.71 the post-P6 table records). Note that `profile_p3_16.txt` was taken the day P3 landed and reads 3.96 ms/token, while the same tree re-measured 4.39 when P6 was taken — P6's x-factor uses the paired re-measurement, not this file. |

Reproduce the phase attribution:

```bash
python -I research/perf/make_serve_input.py research/perf/serve_256x16.txt 256 16
```

```bash
BLACKWELL_PROFILE=1 out/build/x64-Release/src/apps/Release/blackwell_llm.exe --model F:/AI/models/Qwen3.5-9B-AWQ-4bit --ctx 2048 --serve --kv-mode paged --prefill fast < research/perf/serve_256x16.txt
```

Reproduce the kernel A/B without the engine:

```bash
cd research/perf && cmd /c "build.bat bench_int4_gemv" && ./bench_int4_gemv.exe
```

---

## 8. Not measured

- **LongBench quality A/B for P1.** The golden-dump parity gates were run (now 563/563
  validation, 34/34 benchmark, 61/61 integration, 9/9 `Qwen35Hybrid`, argmax 16/16 against
  HF) and the generated text is byte-identical, so no quality change is expected — but it is
  unverified. Doing it also means fixing `run_longbench_harness.py`'s `PREFILL_COST`, which
  was GLM-4's and now *over*-budgets this checkpoint by ~45x (prefill is 2.71 ms/token
  against the model's assumed 123.6); a measured Qwen3.5 model belongs there. P3, P4 and P6
  are each bitwise, so this is really only open for P1.
- **`nsys` timeline / launch-gap view.** nsys does not forward a redirected stdin to the
  profiled child, so `blackwell_llm --serve` blocks on `<<<READY>>>` — it presents as a slow
  profile, not a hang (target CPU time frozen, empty `.qdstrm`). Drive the engine from a
  parent process that owns the pipe. `ncu --kernel-name <regex>` against
  `integration_tests.exe` needs no stdin and is how the delta-rule and attention kernel
  numbers here were taken. It would have been the right tool for P6, and P6 landed without
  it: the `pf *.token_loop` regions already carried launch counts and mean durations, which
  made the 4.2 us-per-launch arithmetic (§3) decide the question on its own. Still the right
  tool for anything about launch *gaps* rather than launch *counts*.
- **Long context.** Everything here is ctx 2048 with a 198-token prompt. P5 (attention) and
  the KV-cache question are both context-length-dependent and are ranked low *at this
  context*; P5's ranking specifically would change at ctx 16k–32k, where
  `full_attention_decode_kernel`'s serial-over-context loop dominates.
- **P2's actual limiter.** Four variants narrowed it by elimination; identifying it needs the
  `ncu --set full` pass named in P2. Do not write a fifth variant before that profile.
- ~~**The batched GEMM's own ceiling, i.e. all of P7.**~~ **Measured 2026-10-31** — see P7.
  It was neither of the two staging paths this document guessed at: the first limiter is
  that the grid is `M/64` blocks at the prefill tile (0.27–0.80 waves per SM, 11–30% achieved
  occupancy, and throughput that is a function of grid size alone), the second is that 75.8%
  of all shared-memory wavefronts are bank conflicts because both staging leading dimensions
  are exact multiples of the 32-float bank width. The A-tile re-read count is ruled out
  (DRAM 4–8%, L2 hit 84–86%). Taking the profile first was the right call for the second
  time in this document.
- **What the Tensor pipe can actually deliver on this part.** P7 found the pipe ~76% busy
  while delivering 12.4 TFLOP/s through `wmma` 16x16x8 TF32 with FP32 accumulate, so ~16
  TFLOP/s is all that instruction will give here, and split-K put every shape against that
  wall. Whether BF16 inputs or INT8 tensor ops in quantized space lift it, and what either
  costs against the golden dumps, is NOT measured — and it is a numerics decision, since the
  dequantized INT4 weight is currently *exact* in TF32 by construction. **Note the trap this
  document fell into twice:** 76% pipe utilization was read as "everything else is worth at
  most 1/0.76", and that is wrong. It is a throughput figure, not a latency budget — the
  2026-11-01 sweep removed half the kernel's L1 traffic and the duration did not move at all.
- ~~**Software-pipelined staging for the batched GEMM.**~~ **TRIED 2026-11-01 and it loses
  13–29%** — see P7's "Software-pipelined staging" subsection. Three builds, all slower, all
  for the same reason: pipelining spends registers or shared memory, and those are exactly
  what hold this kernel to 5 blocks/SM. The full pipeline goes 96 → 128 registers and
  17.92 → 24.58 KB shared, which is theoretical occupancy 41.67% → 33.33%. Dropping the A
  staging tile to pay for it moves traffic from shared to L1 (L1/TEX 39% → 70%) and doubles
  the activation's tf32 error, because a global fragment load truncates where
  `__float_to_tf32` rounds.
- **INT8 tensor ops in quantized space for the batched GEMM.** The only item left on that
  kernel that is not measured and rejected, and the only one that attacks its binding
  constraint from the right side: an int8 staged tile is a quarter the shared memory of an
  fp32 one, so it *buys* occupancy rather than selling it. `awq_gemv_kernel` already
  accumulates this way. A numerics decision — the dequantized INT4 weight is currently exact
  in TF32 — so it needs arguing against the golden dumps. Not attempted.
- **A shape-dependent tile for the small projections.** `fa.k/v_proj` (1024x4096) is 1.39x
  faster with `kBN` 32 and 1.28x with 8 warps per block, while both lose on every wide shape.
  That wants the tile picked from the shape the way split-K already picks its factor, which
  means a second template instantiation. Measured, not done; it is 6% of prefill.
- **The delta-rule kernel's remaining occupancy.** After P3 it sits at 16.67% warp residency
  with nothing saturated (SM 18.5%, DRAM 2.1%, FMA 4.8%), because the launch is one block
  per value head — 32 blocks on 48 SMs. Fixing that means splitting heads across blocks and
  attacking the two serial parts (the single-threaded `s_ld` cumsum and the forward
  substitution's per-`t` barrier); not attempted. Post-split-K it IS the largest
  non-projection phase of prefill (13.1%, up from 10.1% because prefill shrank around it)
  and second only to P7's remaining staging items, so the "not where prefill time is" caveat
  no longer applies.
- **`pf fa.attend`'s load imbalance.** The batched attention's blocks at larger `t` scan a
  longer context, and that region has the widest run-to-run spread of any in §3 (6.3–11.5 ms
  over three runs) for that reason. At 1.8% of prefill it is not worth chasing, but it is
  also why that row should be read as a mean and not as a single number. Note the kernel is
  shared with P5 — fixing P5's serial-over-context loop fixes this too.
- **Unrelated snag worth fixing:** `cmake/Dependencies.cmake` fetches miniaudio with
  `GIT_TAG master` + `GIT_SHALLOW TRUE`. Upstream `master` has moved, so any CMake
  re-configure now fails in miniaudio's git-update step ("could not apply 9634bed") until
  `-DFETCHCONTENT_FULLY_DISCONNECTED=ON` is set on the build tree. Every other dependency
  here is pinned to a tag or SHA, as CLAUDE.md says they are; this one is not. Pinning it to
  `0.11.25` (what is checked out) would fix it, and is deliberately NOT done here because it
  is a shared dependency unrelated to this work.
