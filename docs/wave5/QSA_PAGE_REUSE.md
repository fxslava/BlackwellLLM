# QSA page reuse

> Historical Wave 5 snapshot. Original paths and commands describe that run. Use the [canonical workflow](../workspace/DEVELOPMENT_WORKFLOW.md) and [archive map](../workspace/EXPERIMENT_ARCHIVE.md) for current builds and archived inputs.

## Scope

The checkpoint uses one selected list per layer and query across 16 query heads and two KV heads. A 16-row original BF16 K/V page contains 32,768 bytes across both KV groups. The four indexer heads score groups of four keys together. Multiplying unique requested pages by query heads would overstate traffic. The indexer consumes compressed key metadata and the raw tail before payload fetch. A synchronous readback of its selection joins that producer. Overlap must come from other independent work, a prior prediction, or the next tile after its demand becomes available.

The paired Golden revision 8849821 includes the [machine-readable replay](../../../Golden/evidence/wave5/reuse-code4096.json). It reads two historical Wave 3 native BF16 code captures covering 4096 positions in layers 3 and 11. The source loader verifies XML completion, mask geometry, group and tail validity, ordering of capture timestamps and job identity. The JSON includes mask digests. Replay assumes the original eight-row decoder transactions within a 512-row scheduler window and omits the eight unobserved layers. It provides logical estimates only. No timing, PCIe measurements or end-to-end speedup follow from these counts.

## Grouping opportunity

Adjacent selection Jaccard below uses the final W queries. Occupancy is the fraction of page/query combinations that reference a page from the union. Every suffix touched all 256 pages in each observed layer.

| W | Jaccard L3 / L11 | Occupancy L3 / L11 | Requests before grouping L3 / L11 |
|---:|---:|---:|---:|
|128|.850 / .802|.779 / .764|25,542 / 25,042|
|256|.849 / .805|.768 / .750|50,324 / 49,179|
|512|.858 / .812|.766 / .741|100,380 / 97,081|
|1024|.874 / .835|.739 / .718|193,621 / 188,201|

These are suffix hypotheses from the same capture. Actual causal masks must still apply to every query. A union can amortize restoring sealed pages across a transaction even when dense Tensor Core execution would waste substantial work. The original [Wave 3 grouped kernel study](../../../Golden/WAVE3_REUSE.md) measured losses. Across all queries the p99 page reuse gap was four query positions in both layers. Full-page demand before grouping was 1.229× and 1.208× the selected BF16 row payload respectively.

## Offline cache comparison

The model requests each distinct sealed page once per layer transaction, assumes partial and newly appended pages stay in a separate working set and starts cold. It retains up to N previously used pages globally across both layers. Each batch queries the cache before admission. Over-capacity inputs can bypass retention after consumption. There is no modeled cost for the live consumer workspace. Hits use equal-sized bytes. The two predictors use LRU and a separate idealized queue of eight pages per next layer, filled from previously completed transactions. Prefetched pages count as H2D traffic and can reduce uncovered misses only when useful. Neither predictor can consult the pending query. The oracle evicts farthest-next-use pages with bypass and runs exclusively offline.

| Policy | Hits at 256 slots | Uncovered misses | Prefetched | Useful | Modeled H2D bytes |
|---|---:|---:|---:|---:|---:|
| Demand without retention | 0 | 129246 | 0 | 0 | 4235132928 |
| LRU | 66613 | 62633 | 0 | 0 | 2052358144 |
| LFU | 96832 | 32414 | 0 | 0 | 1062141952 |
| Frequency divided by age plus one | 86901 | 42345 | 0 | 0 | 1387560960 |
| LRU and last four QSA transactions by frequency | 66613 | 58645 | 4004 | 3988 | 2052882432 |
| LRU and previous transaction by descending ID | 66613 | 58656 | 4004 | 3977 | 2053242880 |
| Oracle | 97792 | 31454 | 0 | 0 | 1030684672 |

LFU benefited from the early dense prefix and repeated access to old pages. At 512 slots all retaining policies reached the same 510 cold misses. The historical comparison cannot establish performance at larger contexts, on decode or under expert transfer contention. Retain the existing deployment policy pending matched hardware timings.

## Reproduction from paired Golden

~~~powershell
python -B scripts/test_q4_wave5_reuse.py
python -B scripts/q4_wave5_reuse.py $env:BW_ARCHIVE/historical/BW-Golden-QSA-Prefill/out/wave3/real.json --wave3 --slots 128 256 384 512 --out out/code.json
python -B scripts/q4_wave5_reuse.py out/trace.csv --slots 128 512 2048 --out out/replay.json
~~~

For new traces use one uninterrupted session per file. CSV columns are layer, start (zero-based query position), pages (space-separated distinct logical page IDs), chunk (transaction start) and phase (prefill or decode). Keep rows in execution order. Tests cover identity, causality failures, conservation of hits and misses and exhaustive short-trace comparison against an independent optimum.

## Wave 5 two-turn prose trace

[Golden 2504ed8](../../../Golden/evidence/wave5/reuse-prose.json) cross-checks all 42,880 trace rows against the actual console transcript. Each ordinal layer 0–9 corresponds to model layer 3, 7, …, 39. The repeated train report used 4,249 prompt positions, then 12 reply tokens, a 15-position follow-up and 12 further reply tokens. The session ran with 8192 logical positions, wide 1024, reference BF16, dynamic residency, 128 initial KV slots and asynchronous transfers. This was one instrumented observation. Trace writing and selection readback are included.

| Turn | Sealed page requests / hits / faults | Predicted / useful | Recorded fault service | KV H2D / D2H bytes | Payload H2D bytes |
|---|---|---|---:|---|---:|
| Initial | 97,681 / 95,021 / 2,660 | 3,712 / 3,712 | 25.0634 ms | 210,766,816 / 436,735,388 | 208,797,696 |
| Follow-up | 31,004 / 30,994 / 10 | 0 / 0 | 0.4076 ms | 885,120 / 2,870,492 | 327,680 |

The measured counts include predicted hits. Fault service aggregates the host-side demand path, excluding prefetch waits at the read fence. It cannot establish hidden transfer time. No overflow fallback fired. The first turn transferred exactly (2660 + 3712) × 32768 payload bytes. Eight pool changes grew KV device allocation from 29,710,868 to 113,596,948 bytes and reduced expert allocation from 1,626,174,176 to 1,528,851,456 bytes. No growth failed.

Each full prefill transaction has multiple attention slices of at most 64 queries. Reconstructing sealed-page unions per slice reproduces both observed request counts. Perfect deduplication across an entire transaction would reduce first-turn requests to 34,961. Most savings would remove lookups on hits. The second turn already fits one slice per layer transaction.

| First prefill suffix | Mean adjacent page Jaccard | Mean occupancy | Touches / distinct layer-pages |
|---:|---:|---:|---:|
|128|.9163|.9267|315,534 / 2,660|
|256|.9213|.9155|623,422 / 2,660|
|512|.9300|.8932|1,216,530 / 2,660|
|1024|.9447|.8455|2,302,949 / 2,660|

Mean adjacent page Jaccard across the ten layers was .8980 then .8911 on the two decode runs. Full-page requests before caching consumed 1.866× and 1.852× the selected row bytes. Active page traffic depends on the evolving pool size. In the separate transaction-level offline replay with 2048 retained slots, only 9 of 56,907 decode requests hit LRU, against 41,804 for LFU, 18,983 for hybrid and 49,152 for the oracle. The replay uses fixed retention and idealized bypass. The real system grew to 2688 slots. This large sensitivity to capacity warrants a matched hardware comparison before changing eviction policy.

~~~powershell
python -B scripts/q4_wave5_reuse.py evidence/wave5/prose.csv.gz --slots 128 1024 2048 2688 --log evidence/wave5/runs/prose.log --out out/prose.json
~~~

## Wave 5 code and forced overflow

[Golden 1faf47d](../../../Golden/evidence/wave5/reuse-code.json) covers all ten layers on repeated integer-addition code. This session used a 512-row prefill width, an 8300 MiB VRAM budget and eight initial slots with dynamic asynchronous RAM backing. The two prompts consumed 2010 and 16 positions, with two 12-token replies. At position 2050 the last two rows are a raw indexer tail. No completed group has yet been excluded. Use the longer prose trace and historical code masks for sparse locality.

| Turn | Sealed requests / hits / faults | Predicted / useful | Recorded fault service | KV H2D / D2H bytes | Payload H2D bytes |
|---|---|---|---:|---|---:|
| Initial | 30,420 / 26,920 / 3,500 | 440 / 440 | 1000.6175 ms | 5,414,509,440 / 207,172,624 | 5,413,928,960 |
| Follow-up | 16,520 / 16,500 / 20 | 0 / 0 | 0.5667 ms | 921,920 / 2,952,532 | 655,360 |

With only eight slots, the second prefill transaction needed all 32 sealed pages of its preceding 512 tokens in every layer. The bounded overflow path gathered the 512 prior rows for each of 512 queries across ten layers. That explains 5,120 tiled queries and 5,368,709,120 bytes, plus 1,380 ordinary 32 KiB transfers. Actual payload was 41.93× a hypothetical single page load per recorded fault and prediction. A separate working set of at least 32 slots would have covered that slice's demand. The measured controller grew to 1,288 slots and 944 experts by the end of the first turn. This evidence supports reserving enough slots for the preceding chunk before prefill growth, subject to the shared budget. Previous-query overlap alone cannot overcome insufficient capacity.

Mean adjacent page Jaccard was .99928 and .99930 for the two replies. Mean prefill occupancy on 128, 256, 512 and 1024 suffix queries was .9692, .9375, .8740 and .7470. Position growth explains the drop. The physical-slice reconstruction matched every request count and the independent transcript audit checked positions, stop conditions and budgets.

~~~powershell
python -B scripts/q4_wave5_reuse.py evidence/wave5/code.csv.gz --log evidence/wave5/runs/code.log --slots 8 128 1024 2048 --out out/code-recheck.json
python -B scripts/q4_wave5_reuse.py evidence/wave5/prose.csv.gz --log evidence/wave5/runs/prose.log --slots 128 1024 2048 2688 --out out/prose-recheck.json
~~~

Both traces are archived as gzip. Source hashes cover decompressed bytes. The paired log option also accepts gzip.
