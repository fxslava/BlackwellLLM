# Qwen4 precision rerun · public NO-GO

Local Engine `c95685ed316c960b91adc25db334a7a1d67a67f8` and Golden
`bbba50db5d62415767407ce833956a74b7d87a70` on codex/qwen-moe.
Original pair f1386472f7615994b59c9da66d6964bffdb8698d /
53d52bafb8816a3e2fb20442dffde8430834ff1f. The ordered replay update is
429a75acaf59c64be11e6cde70513b202881260a. Model
`00b1f612ea8c24739c2fc38d010d92ce54349e22`, all four digests and 124267
tensors verified. RTX 5070 12 GB, Ryzen 5 7500F, Windows Release.
[Reproduction](GENERATION.md) includes the isolated native dependencies.
See also the [previous result](GENERATION_RESULTS.md). All times are from
local runs, with one sequence, no long-context or benchmark claim.

## What changed

The earlier t2/L6/E143 failure reproduced on element 76. The CPU and GPU
arithmetic replay differed by one FP32 step. Scale 3.75 vs 3.5 changed
2046 down elements. With shared FP32 SwiGLU rounding and widened gate/up
the focused rerun passed on the saved input. On the old capture only the
old GPU routed result still failed the FP64 check at t3/L0. Regenerating
the GPU capture is essential. The new comparison passed 196 projections
per stage, 784 quantizer checks, 192 weighted rows and 24 CPU and GPU
joins each. Gate, up and product were exact. Worst relative L2 was
1.18850e-7 for down and 1.24252e-7 for each join. The independent FP64
bounds did not change. Ordered and portable four-position checks each
passed 1812 comparisons. These controls cover different arithmetic.

Cross-policy recovery passed after cancellation during prefill and decode,
injected allocation failure and retry. The full next-logit row and seeded
tokens matched a clean continuation and all-GPU prefill. Overflow by one,
reset, stop suppression and reuse passed. No device loss or real OOM claim.

The GPU-only control wrote 24380 checkpoints over 115 positions.
CPU-first and dynamic each matched every checkpoint byte for byte,
including route scores, IDs, hidden states and logits. Timed held-out
teacher-forced decode (135 intervals) measured GPU 14.51, CPU-first
16.31 and dynamic 14.80 tokens/s. Use the separate sustained trials
below for free generation.

## Generation and independent checks

All three decoder fixtures passed. All policies matched on 438/438 visible
IDs, 12/12 free runs including EOS, the p64 repeat, 21/21 teacher-forced
ordered top-eight lists and every teacher logit (KL and max delta zero).
First-chat trace SHA256
`8e37befa3475fb7de22f6a1c40c4a9f822618610aba326e8c89eac97ee519e30`.
All streams decoded as UTF-8. Both independent evaluations returned
nonzero. Fixture success alone does not qualify the model.

| Exact answer required | Greedy output from all three modes | Result |
|---|---|---|
| BLUE | BLUE | Pass |
| cobalt | Cobalt | Fail |
| 3 | 3 | Pass |
| 42 | 42 | Pass |
| `{"ok":true}` | I need to address this request carefully. The instruction asks me | Fail, 12-token limit without EOS |
| 中国 | 中国 | Pass |
| Mira | Mira | Pass |

The score fell to 5/7 from GPU 7/7 and hybrid 6/7. This is a regression.
Keep the answer keys, trimming, EOS requirement and limit unchanged.
The first JSON prediction differs between Engine (40) and cached native
(4754). Both select 34 on the first dialogue target instead of 82601.
Teacher forcing after that point uses the expected prefix, so these rows
do not establish a native free-generation score.

| Cached teacher comparison, 21 rows | Target hits | Mean NLL | Top-1 vs native | Ordered top-eight vs native | Mean KL(native ∥ path) | Max logit delta |
|---|---:|---:|---:|---:|---:|---:|
| Transformers BF16 + native NVFP4 probe | 20 | 0.145594 | 21 | 21 | 0 | 0 |
| Each Engine mode | 19 | 0.199115 | 20 | 0 | 0.121085 | 10.618759 |

All 21 Engine rows failed the frozen numeric check. The first token's
attention hyper-connection RMSNorm already differs between BF16 and
the ordered reference (relative L2 0.00169517, max 0.05306435). The
first captured Engine router differs at t0/L0 (relative L2 0.00190241,
max 0.02781487), before routed SwiGLU. The first index order change
is t10/L31. This is the installed upstream model with explicit PLE and
expert adapters, Golden activation packing and native SM120 scaled_mm.
No inference about exact vLLM kernel parity follows.

**One trace cannot satisfy both references.** For the same first chat
and token, router[145] at layer 0 is −6.4375 in cached BF16 and
−6.465312004 in promoted NumPy. Their difference 0.027812004 exceeds
twice the 0.00002 limit. The final two expert IDs are [86,56] vs
[202,86]. The first BLUE target also ranks IDs 40 and 760 in opposite
orders. These restrictions are mutually exclusive even for a perfect
implementation of one backend. Keep the references and failures separate.

The independent promoted NumPy 29-position chat still predicts BLUE and
EOS. Both Engine predictions agree, neither ordered top-eight agrees.
Mean NLL 0.010721 reference vs 0.064981 Engine, KL 0.048425 and max
logit difference 7.007064. The first recorded violation is t19/L1 output
(relative L2 0.00257487, max 0.00125960), the first route order change
is t19/L3 (215 and 253) and the first index change t19/L19.

A layer-local replay (out/native-boundary.log) reproduced both L1 outputs,
router logits, scores and IDs exactly. For t19 the two MLP inputs differed
by at most 5.96046e-7. The route IDs still agreed. For all eight experts
the gate and up input packed byte at zero-based block 19, byte 6 of 8,
was 0x1e ordered vs 0x2e NumPy. The high nibble is element 317.
Routed relative L2 reached 0.026584. This crossing precedes the expert
projection and SwiGLU. The inputs already differ. This is separate from
the repaired CPU vs GPU same-input crossing. The causal link to the
separate JSON miss has not been established.

To reproduce, use the 29 first-chat tokens in q4_decoder.IDS. Extract
L0 output from generation-gpu.trace in q4_generation.read_trace order
and reshape to [29,4,2048]. Use rel-independent.npz key 0output for
the NumPy side. Feed each into Reference.layer(1, x), using Ordered()
only for GPU replay. Verify exact reproduction against each capture
before comparing mlp_input[19]. For each selected ID use read_expert
and quantize the 16-wide blocks of the respective inputs with the
calibrated gate and up input scales. Compare the packed code arrays
at [19,6].

## Performance and memory

The 16 + 32, 64 + 64, 128 + 128 and 256 + 128 trials all completed.
One process per mode with warm weights, reset slots and an extra p64
repeat. The large trial reached the existing 384-position admission limit.
These single observations are slower than the previous 13.80, 16.99 and
20.08 decode tokens/s respectively. No scheduler recalibration was made.

| Policy | Init s | 256 prefill tok/s | TTFT ms | 128 decode tok/s | P50/P95 ms | Repeat p64 decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| GPU | 14.77 | 15.32 | 16707 | 13.07 | 75.22 / 85.45 | 13.98 |
| CPU-first | 15.11 | 12.35 | 20728 | 12.10 | 82.15 / 86.85 | 15.36 |
| Dynamic | 14.55 | 13.99 | 18294 | 14.79 | 67.44 / 76.65 | 16.19 |

For 256 + 128, CPU completions / GPU hits / GPU misses were
0 / 86574 / 36306, 122880 / 0 / 0 and 92362 / 29640 / 878.
Uploads / downloads in bytes were 64243612224 / 62431640128, 0 / 0 and
1553624512 / 0. Maximum observed process peak working set 18484785152 B,
commit 26387955712 B and minimum post-trial free device 3925868544 B.
Tracked pinned bytes were 28443360 GPU and 28517088 hybrid.

## Refusals and artifacts

Default Release CLI on the real root failed at CreateBlackwellTokenizer
because the supported root tokenizer files are absent. Direct COM
CreateBlackwellEngine with the index path, capacity 384, all layers and
continuous mode refused qwen4_moe_text with 0x80004005 and a null
engine. Bridge and GUI generation remain unverified. No public registration,
ABI change, push or release. Long context is deferred.

Ignored Golden outputs include native-before.log, native-crossing-original.log,
native-fp64.log, native-ordered.log, native-portable-ref.log, rel-sig-*.log,
generation-summary.json, native-cached.log, native-summary.json,
native-conn-*.log, native-cli.log and native-com.log. Keep captures local.
