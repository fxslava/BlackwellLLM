# Expert and KV budget tradeoff

## Short matched comparison

Each run used a 52-token prompt including chat formatting, 12 greedy tokens, 4,096 total capacity, width 128, 768 replicated experts and demand transfers. The RAM rows used eight initial page slots and the dynamic controller. The first turn warmed the process and two subsequent turns followed /reset. Entries are medians of the two repeats, including medians of each turn's latency quantiles. Each latency distribution has just 11 intervals. The board sample includes all WDDM clients. Host peak is process working set. Model loading is excluded from TTFT. This is a screening matrix and cannot establish a speed ranking.

| Configuration | Prefill tok/s | Decode tok/s | TTFT ms | ITL p50 / p95 ms | Board peak GB | Host peak GB | Exact visible IDs |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline GPU | 58.22 | 16.16 | 893.77 | unavailable | 9.62 | 18.42 | control |
| Unified GPU | 56.88 | 16.07 | 914.75 | 62.29 / 66.83 | 9.57 | 18.42 | yes |
| RAM sync | 59.15 | 16.43 | 879.43 | 60.79 / 65.90 | 9.47 | 18.46 | yes |
| RAM async | 54.66 | 15.18 | 953.79 | 64.95 / 71.81 | 9.48 | 18.46 | yes |
| RAM tensor sync | 59.84 | 16.05 | 869.29 | 62.63 / 67.25 | 9.55 | 18.46 | no |
| Combined | 58.76 | 15.80 | 885.23 | 63.32 / 69.75 | 9.52 | 18.46 | no |

[Per-run JSON and raw logs](../../../Golden/evidence/wave5/runs/) include exact command lines, hashes, prompt files, memory samples, inter-token latency, token IDs, model plans and counters. [Matrix summary](../../../Golden/evidence/wave5/runs/matrix.json) uses decimal timing units and bytes. Baseline is the preserved Stage A application. Unified is the new ledger with original resident GPU pages. RAM profiles use the same wide reference unless marked tensor. None required CPU expert execution. CPU-first and dynamic CPU/GPU schedules remain separate serial paths.

All six reserved 1,358,979,072 bytes of expert records. Resident KV used 84,217,860 device bytes. Wide RAM used 25,774,612 device bytes including its ring and overflow scratch. No redistribution occurred before the 64-position boundary in this short run. Prefill hit rate was zero on the cleared expert cache. Reference decode hit rate was 51.69%. The tensor rows changed routes and decode hits fell to 48.41%.

| Configuration | Expert H2D bytes | KV H2D / D2H bytes | KV hits / requests | Demand faults | Total demand service ms |
|---|---:|---:|---:|---:|---:|
| Baseline | 10,126,871,392 | unavailable | resident | 0 | 0 |
| Unified | 10,126,871,392 | 8,320 / 52 | resident | 0 | 0 |
| RAM sync | 10,126,871,392 | 11,804,800 / 6,561,332 | 0 / 360 | 360 | 4.577 |
| RAM async | 10,126,871,392 | 11,804,800 / 6,561,332 | 330 / 360 | 30 | 0.434 |
| RAM tensor sync | 10,342,750,880 | 11,804,800 / 6,561,332 | 0 / 360 | 360 | 4.566 |
| Combined | 10,342,750,880 | 11,804,800 / 6,561,332 | 330 / 360 | 30 | 0.395 |

Expert D2H was zero because immutable host replicas remained available. KV traffic includes descriptors, index selection readback and status. Counters exclude PLE, logits, initialization and unrelated clients. Async anticipated 330 of 360 requests and moved the same payload. Predictions count as hits at demand time. No profiler measured overlap in these trials. Accounting shorter demand waits as wall-time savings would double count work. Keep synchronous loading as the default until larger matched trials establish a repeatable improvement.

## Actual redistribution

The [prose run](../../../Golden/evidence/wave5/runs/prose.log) used an 8,300 MiB GPU cap with async transfers and width 1,024. It progressed from 919 expert slots and 128 pages to 864 experts and 2,688 pages. This released 97,322,720 expert bytes while adding 83,886,080 KV bytes. Eight pool changes completed without allocation failures. First turn TTFT was 20,456 ms for 4,249 tokens, then decode was 12.21 tok/s. Expert uploads were 35.65 GB for prefill and 4.15 GB for decode. KV payload H2D was 208.8 MB. The subsequent turn used 327,680 bytes of KV payload H2D and 7.19 GB of expert uploads. Expert traffic remained dominant.

A 512-wide code run started with eight page slots. The second transaction required more sealed pages per layer than it could cache and used 5,120 query gathers. H2D payload reached 5.41 GB. See [trace analysis](QSA_PAGE_REUSE.md). The measured pressure heuristic can react only after faults. Start with enough pages to cover a prior tile in one layer. The long launcher reserves 128 slots. No claim is made that this is globally optimal.

One-slot synchronous and asynchronous controls, a resident control and the [independent comparison](../../../Golden/evidence/wave5/forced-audit.json) reproduced identical visible IDs, lengths, cancellation at position 76 and reset. Both one-slot runs used 630 reference overflow queries. Predictions were absent in that configuration. These tests establish functional behavior under pressure. The matched test below covers moderate context. The CPU crossover and longer matched splits remain unmeasured.

## Matched pool competition

The [competition experiment](../../../Golden/evidence/wave5/runs/competition.json) held the GPU cap at 8,300 MiB, total capacity at 8,192, prefill width at 512, and the 1,577-token prompt and 16 generated tokens fixed. The same final binary used synchronous RAM and reference attention. All nine turns had identical token IDs, positions and prompt bytes. Each process warmed once and repeated twice following reset. Entries are medians after warmup. Expert hit rate covers decode. KV hit rate and fault service cover the full turn.

| Policy | Final experts / pages | Expert hits | KV hits | KV faults | Service ms | TTFT ms | Decode tok/s | ITL p50 / P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed expert-heavy | 960 / 128 | 45.55% | 27.53% | 17,690 | 91.99 | 7,329.63 | 14.43 | 69.21 / 72.88 |
| Fixed larger KV | 944 / 1,024 | 45.14% | 95.94% | 990 | 6.84 | 7,295.25 | 15.27 | 65.03 / 69.11 |
| Dynamic from 960 / 128 | 944 / 1,024 | 45.14% | 95.94% | 990 | 6.92 | 7,336.73 | 15.14 | 65.74 / 70.56 |

Releasing 16 expert slots freed 28,312,064 bytes. The extra 896 pages cost 29,360,128 bytes, using another 1,048,064 bytes of slack. The dynamic policy cut KV H2D from 580,128,640 to 32,903,040 bytes while increasing expert H2D by 106,170,240 bytes per turn. KV D2H stayed at 163,130,120 bytes and expert D2H stayed zero. The measured dynamic split improved decode by 4.9% relative to the expert-heavy control. It gave up a small amount of TTFT and trailed the better static split in this short screen. These two repeats do not establish that the policy is optimal or faster in general.
