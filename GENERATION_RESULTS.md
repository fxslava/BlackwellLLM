# Qwen4 generation results · public NO-GO

Measured on Ryzen 5 7500F, RTX 5070 12 GB, 64 GiB class RAM,
Windows Release, MSVC 14.43, CUDA 13.2.
Engine fb8c54cd852d30e93ed9f07fa0f2ad9a5e66bcb5 and
Golden 2b09e53335cb5e968ed0df5e98a6e613fc4728f6.
Focused diagnostics and aggregate failure checks in Golden
13c793d08b33145bcb26d1ff0f4befe5d667b4b1.
Model 00b1f612ea8c24739c2fc38d010d92ce54349e22.
See [reproduction](GENERATION.md). These are local short tests. No
established benchmark, public frontend or native BF16 run is claimed.

## Behavioral results

One greedy request per task per policy, explicit reasoning off. All seven
answered in valid UTF-8 and ended with 248046. The frozen score requires
an exact trimmed answer and EOS. No empirical claim about general IQ or
preference quality follows from these seven cases.

| Task | Required | GPU | CPU-first | Dynamic |
|---|---|---|---|---|
| Instruction | BLUE | BLUE | BLUE | BLUE |
| Recall after an assistant turn | cobalt | cobalt | Cobalt | Cobalt |
| Python output | 3 | 3 | 3 | 3 |
| Arithmetic | 42 | 42 | 42 | 42 |
| JSON | `{"ok":true}` | `{"ok":true}` | `{"ok":true}` | `{"ok":true}` |
| Chinese | 中国 | 中国 | 中国 | 中国 |
| Passage | Mira | Mira | Mira | Mira |
| Exact score | 7/7 | 7/7 | 6/7 | 6/7 |

The miss is capitalization. The two hybrid paths selected [34,656,3045]
instead of [82601,3045]. No premature EOS in the length trials. The four
counting continuations and the repeated 64-token case all matched across
backends. They contain 3, 17, 49, 49 and 17 repeated token triples
respectively as numbers share digits and delimiters. There was no repeated
triple in the seven short answers. Each policy repeated p64 exactly. All
observed complete byte streams decoded as UTF-8. Streaming IDs were checked
against returned IDs. A frontend UTF-8 chunk assembler was not verified.

## Teacher forcing

All seven fixed answers plus EOS, 21 target rows × 248320 logits per mode,
natural logs. Exact top-eight means the entire ordered ranking. KL is
mean KL(GPU || policy). Visible token agreement uses aligned positions
and counts length differences against the longer result.

| Mode | Target top-1 | Exact top-8 vs GPU | Mean NLL | KL | Max logit delta | Free runs exact vs GPU | Visible IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPU | 21 | 21 | 0.0466044 | 0 | 0 | 12/12 | 430/430 |
| CPU-first | 20 | 14 | 0.0630911 | 0.0112588 | 7.77447 | 11/12 | 428/431 |
| Dynamic | 20 | 14 | 0.0630447 | 0.0112540 | 7.77447 | 11/12 | 428/431 |

The first chat's three traces were identical (SHA-256
8d16d58d592ba06f7a2792c885cf63e16a8217ca2fecaa38c5c555f926b7f11a).
Independent uninterrupted NumPy compared on that case only. BLUE and EOS
were top-1 on both targets, top-eight exact on neither. NLL 0.0107207
NumPy vs 0.0152592 ordered, KL 0.00512086 and maximum logit delta 7.62226.
First sampled numeric violation t6/L6 output, relative L2 0.000509875,
max absolute 0.000151749. At t6/L8 rank eight changed 203 to 46.
At t7/L35 index groups changed order. Same-input ordered and portable
four-position controls each passed 1812 checks. Those are different
arithmetic contracts. The promoted NumPy reference is independent of
device execution, but does not model every upstream BF16 cast.

## Recovery and numerical blockers

The CPU-first fixture failed at the final cross-policy comparison after
writing its free and teacher-forced data. GPU and dynamic fixtures passed.
The original serial runner stopped on the first failure. GPU and dynamic
were run separately with the same options. The updated runner collects
all three and still fails. Evaluation exited nonzero. See ignored
out/rel-sig-{first,gpu,dynamic}.log, out/rel-generation-eval.log and
out/generation-summary.json.

- The focused lifecycle rerun exercised overflow by one without any work,
  cancellation on prompt row 65 and during decode, injected bad_alloc at
  the final layer, reset, stop suppression and seeded sampling. Recovery
  vs a clean request using the same scheduling history was byte-exact
  for the complete next logit row and the sampled tokens. A forced
  exception is not real CUDA OOM or device loss.
- Keeping the same IDs but prefilling the entire history on GPU changed
  the routed output at t2/L6. Seed 123 then gave [48,11,1879] instead
  of [2523,2224,3604]. Replaying the captured input with the independent
  ordered arithmetic isolates expert 143. Gate and up projections were
  identical. At product index 76 block 4, CPU -0.24679133 vs ordered
  -0.24679130 changed the E4M3 scale from 3.5 to 3.75 on CPU. 2046
  down elements changed. See out/rel-life-first.log and
  out/rel-expert-witness.log. This is a concrete divergence mechanism.
  The exact crossing for the separate capitalization miss is unproven.
- The independent FP64 expert diagnostic has a separate failure at
  t3/L0/E111 block 28. Element 450 changed the packed value from 0x92 to
  0x91. Relative L2 was 0.0129708 for down, 0.00181056 for both joins.
  All 784 identical-input quantizer comparisons passed. Four comparisons
  failed overall. See out/rel-sig-crossing.log. No thresholds changed.

## Connected performance

Fresh process per mode, one trial each on an already accessed model,
no disk-cache flush. Cold here means first request after loading.
Warm cases retain model and PLE, reset decoder and expert slots.
TTFT starts with prepared IDs. Decode rates use elapsed time between
first and last visible callbacks, with 127 intervals for 128 outputs.
The short warm p64 rerun used the same loaded process. Timings are
descriptive given observed host variance. No automatic policy change.

| Mode | Init s | Cold 28-token prefill tok/s | Cold TTFT ms | p64 repeat prefill tok/s | p64 repeat TTFT ms | p64 repeat decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| GPU | 14.51 | 14.57 | 1922 | 14.70 | 4353 | 14.67 |
| CPU-first | 15.17 | 16.14 | 1735 | 17.87 | 3582 | 17.69 |
| Dynamic | 14.38 | 19.31 | 1450 | 20.87 | 3067 | 20.77 |

| Prompt + output | Mode | Prefill tok/s | TTFT ms | Decode tok/s | P50 ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| 16 + 32 | GPU | 15.34 | 1043 | 19.09 | 50.40 | 59.99 |
| 16 + 32 | CPU-first | 17.72 | 903 | 17.64 | 56.17 | 59.87 |
| 16 + 32 | Dynamic | 20.83 | 768 | 20.85 | 47.90 | 49.56 |
| 64 + 64 | GPU | 14.70 | 4353 | 14.63 | 66.22 | 78.82 |
| 64 + 64 | CPU-first | 17.61 | 3634 | 17.53 | 56.45 | 58.75 |
| 64 + 64 | Dynamic | 20.75 | 3084 | 19.91 | 48.77 | 56.39 |
| 128 + 128 | GPU | 15.91 | 8044 | 14.68 | 67.52 | 77.18 |
| 128 + 128 | CPU-first | 17.90 | 7150 | 17.34 | 57.37 | 59.52 |
| 128 + 128 | Dynamic | 19.53 | 6554 | 20.15 | 48.82 | 53.51 |
| 256 + 128 | GPU | 16.83 | 15214 | 13.80 | 71.85 | 82.94 |
| 256 + 128 | CPU-first | 17.58 | 14559 | 16.99 | 58.35 | 63.30 |
| 256 + 128 | Dynamic | 20.62 | 12414 | 20.08 | 49.63 | 52.02 |

The 384-position requests each reconciled 122880 routed demands.
Worker occupancy divides aggregate team work by four times wall time.
Input wait and return submission are mean host µs per layer, not isolated
device DMA. No new Nsight device-gap attribution was performed.

| Mode | CPU / GPU | GPU hits / misses | Hit rate | Upload / recovery GB | Team wall | Input wait / return µs |
|---|---|---|---:|---|---:|---|
| GPU | 0 / 122880 | 86734 / 36146 | 70.58% | 63.960 / 62.149 | n/a | n/a |
| CPU-first | 122880 / 0 | 0 / 0 | n/a | 0 / 0 | 42.88% | 0.637 / 8.363 |
| Dynamic | 92485 / 30395 | 29521 / 874 | 97.12% | 1.547 / 0 | 32.27% | 0.539 / 6.348 |

Free CUDA minimum 3925868544 bytes at request boundaries. GPU samples
include preload, diagnostics and the desktop. Zero samples are a coarse
idle indicator. Process counters exclude later diagnostic work.

| Mode | Peak WS / commit GB | Pinned B | Sampled peak device MiB | Mean GPU % | Zero samples |
|---|---|---:|---:|---:|---:|
| GPU | 18.485 / 26.365 | 28443360 | 9948 | 50.46 | 73 / 1109 |
| CPU-first | 18.484 / 26.337 | 28517088 | 9450 | 23.40 | 113 / 1011 |
| Dynamic | 18.484 / 26.388 | 28517088 | 9492 | 29.56 | 113 / 840 |
