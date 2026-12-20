# Long-generation results

| Quantity | Maximum demonstrated here | Evidence |
|---|---:|---|
| Logical context | 1,048,576 positions | Checkpoint limit, production admission and high-position kernel tests |
| Executed context | 66,572 positions | One six-turn controlled session with 66,566 input and six output tokens |
| Uninterrupted real generation | 4,096 output tokens | Greedy decode after 54 prompt tokens, terminated by the requested test limit |

The [long launcher](../../scripts/wave5/long.cmd) requests up to 1,048,575 new positions. The actual allowance is limited by the prompt, chat template, history, unused context and model EOS. Neither run found a hard generation failure. The upper sustainable length on this machine is still unknown. No architectural extension or RoPE change was applied.

## Uninterrupted generation

[The sustained run](../../../Golden/evidence/wave5/runs/long.json) used the integrated Release, a short 54-token prompt including chat formatting, greedy sampling, width 128, reference attention and synchronous dynamic RAM backing. The prompt requested consecutive integers through 20,000. The model emitted 1 through 841 without a skip, followed by a comma. All 4,096 live token IDs matched the committed transcript. No teacher forcing, forced EOS suppression, cancellation, continuation, reset or prompt reinsertion occurred. The configured output ceiling ended the run at 4,150 positions. This is one sustained observation. It establishes a lower bound and says little about general answer quality.

Prefill took 935.141 ms, TTFT was 935.446 ms and decode took 254.209 s at 16.11 tok/s. Median / P95 inter-token latency was 60.201 / 71.747 ms. The [512-token intervals](../../../Golden/evidence/wave5/runs/sustained.json) use callback spacing and omit time to the first token. The first interval therefore has 511 deltas. The CLI decode timer also includes processing the final generated token.

| Visible tokens | Position at end | Tokens/s | Median ms | P95 ms |
|---|---:|---:|---:|---:|
| 1–512 | 566 | 15.08 | 66.26 | 79.09 |
| 513–1,024 | 1,078 | 15.64 | 62.77 | 77.88 |
| 1,025–1,536 | 1,590 | 16.75 | 57.85 | 67.83 |
| 1,537–2,048 | 2,102 | 16.52 | 58.76 | 68.97 |
| 2,049–2,560 | 2,614 | 16.37 | 59.40 | 69.20 |
| 2,561–3,072 | 3,126 | 16.46 | 59.23 | 67.98 |
| 3,073–3,584 | 3,638 | 16.28 | 59.72 | 69.24 |
| 3,585–4,096 | 4,150 | 15.93 | 61.36 | 71.53 |

The GPU plan started at 9,662,364,084 of 9,663,676,416 bytes. Over 24 pool changes, expert slots fell from 757 to 704 while clean KV replicas grew from 128 to 2,688. Expert bytes ended at 1,245,730,816 and KV device bytes at 114,637,332. No failed resizes or overflow queries were reported. KV demand hit 4,785,289 of 4,795,512 requests. The remaining 10,223 faults took 163.32 ms of measured service. KV H2D / D2H was 421,413,504 / 425,351,508 bytes. Expert decode hit rate was 67.48% with 754,265,236,032 upload bytes or about 184 MB per generated token. That dominates transfer volume. The 4.50 s expert terminal wait counter excludes overlapped work and does not isolate all PCIe stalls.

The process reached 18,576,019,456 bytes of working set and 48,912,064,512 bytes of private commit. The whole board peaked at 10,991,063,040 bytes against an initial 1,928,605,696. Pinned reservation was 59,842,020 bytes. The entire logical backing is committed at construction. Only touched pages need physical RAM. Board samples include other clients and are distinct from managed allocations. See [accounting](MEMORY_RESIDENCY_ARCHITECTURE.md) and [capacity plans](../../../Golden/evidence/wave5/runs/plans.json).

An [earlier run](../../../Golden/evidence/wave5/runs/long2.log) used capacity 65,536 and generated 1,024 tokens to position 1,078 at 13.79 tok/s. It used a different binary and plan. These two observations do not constitute a paired performance comparison.

## Controlled context growth

[The fill run](../../../Golden/evidence/wave5/runs/fill.json) made six normal API calls with repeated digit prompts. Each turn generated one visible token. This stresses incremental prefill, state preservation and addressability. Single decode timings are descriptive and cannot establish sustained speed. Template overhead causes the recorded positions to exceed the round targets. The last call started at 65,546, so an entire new 1,024-wide tile and the following tail processed positions above the 16-bit range.

| Position | Prompt | Prefill tok/s | Decode ms | Expert slots | KV hits | KV device bytes | Managed GPU bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,098 | 4,097 | 291.03 | 83.564 | 1,024 | 96.26% | 113,719,828 | 9,133,300,500 |
| 8,196 | 4,097 | 281.69 | 84.452 | 1,024 | 99.00% | 197,605,908 | 9,217,186,580 |
| 16,390 | 8,193 | 287.86 | 80.414 | 1,024 | 99.47% | 365,378,068 | 9,384,958,740 |
| 32,776 | 16,385 | 293.86 | 76.203 | 976 | 99.69% | 700,922,388 | 9,635,566,868 |
| 65,546 | 32,769 | 297.71 | 76.122 | 608 | 99.77% | 1,372,011,028 | 9,655,478,036 |
| 66,572 | 1,025 | 256.13 | 80.593 | 592 | 99.72% | 1,392,982,548 | 9,648,137,492 |

The capacity was 131,072. Fixed GPU charges totaled 7,207,608,576 bytes plus 1,769,504 per expert slot and the KV device column. Host admission remained 23,196,955,392 bytes including 2,697,266,532 bytes of KV backing and metadata. Pinned reservation was 60,759,524 bytes. The [milestone report](../../../Golden/evidence/wave5/runs/milestones.json) includes logical BF16 payload as it grew. Peak process RSS was 19,833,094,144 bytes, private commit 30,049,226,752 bytes and board use 11,021,340,672 bytes. There were 88 pool changes, no failed resizes, no overflow queries and no history reset. Transcript checks cover positions, token counts, budget conservation and stopping. No independent full-model numerical reference was run at 66,572.

The first observed constraint was competition under the GPU cap. At 32,776 the controller had displaced 48 experts. By 66,572 it had displaced 432. Prefill expert hit rate fell from 22.49% in the fourth turn to 17.37% in the fifth and 6.90% in the shorter final turn. Different positions, prompt lengths and routing also affect these numbers. The final turn uploaded 10.66 GB of expert records during prefill. The large session did not exhaust host memory or reach the positional limit. Whether PCIe, compute, the indexer or host bandwidth would bind first later requires further profiling.

[Reproduction](WAVE5_REPRO.md) includes the private-stream driver and offline checks. The archived progress CSV and memory samples support interruption analysis. They do not serialize model state for restart.
