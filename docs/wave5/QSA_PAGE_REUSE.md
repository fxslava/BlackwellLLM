# QSA page reuse

## Scope

The checkpoint uses one selected list per layer and query across 16 query heads and two KV heads. A 16-row original BF16 K/V page contains 32,768 bytes across both KV groups. The four indexer heads score groups of four keys together. Multiplying unique requested pages by query heads would overstate traffic. The indexer consumes compressed key metadata and the raw tail before payload fetch. A synchronous readback of its selection joins that producer. Overlap must come from other independent work, a prior prediction, or the next tile after its demand becomes available.

The paired Golden revision 8849821 includes the [machine-readable replay](../../../G/evidence/wave5/reuse-code4096.json). It reads two historical Wave 3 native BF16 code captures covering 4096 positions in layers 3 and 11. The source loader verifies XML completion, mask geometry, group and tail validity, ordering of capture timestamps and job identity. The JSON includes mask digests. Replay assumes the original eight-row decoder transactions within a 512-row scheduler window and omits the eight unobserved layers. It provides logical estimates only. No timing, PCIe measurements or end-to-end speedup follow from these counts.

## Grouping opportunity

Adjacent selection Jaccard below uses the final W queries. Occupancy is the fraction of page/query combinations that reference a page from the union. Every suffix touched all 256 pages in each observed layer.

| W | Jaccard L3 / L11 | Occupancy L3 / L11 | Requests before grouping L3 / L11 |
|---:|---:|---:|---:|
|128|.850 / .802|.779 / .764|25,542 / 25,042|
|256|.849 / .805|.768 / .750|50,324 / 49,179|
|512|.858 / .812|.766 / .741|100,380 / 97,081|
|1024|.874 / .835|.739 / .718|193,621 / 188,201|

These are suffix hypotheses from the same capture. Actual causal masks must still apply to every query. A union can amortize restoring sealed pages across a transaction even when dense Tensor Core execution would waste substantial work. The original [Wave 3 grouped kernel study](../../../G/WAVE3_REUSE.md) measured losses. Across all queries the p99 page reuse gap was four query positions in both layers. Full-page demand before grouping was 1.229× and 1.208× the selected BF16 row payload respectively.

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
python -B scripts/q4_wave5_reuse.py D:/Projects/BW-Golden-QSA-Prefill/out/wave3/real.json --wave3 --slots 128 256 384 512 --out out/code.json
python -B scripts/q4_wave5_reuse.py out/trace.csv --slots 128 512 2048 --out out/replay.json
~~~

For new traces use one uninterrupted session per file. CSV columns are layer, start (zero-based query position), pages (space-separated distinct logical page IDs), chunk (transaction start) and phase (prefill or decode). Keep rows in execution order. Tests cover identity, causality failures, conservation of hits and misses and exhaustive short-trace comparison against an independent optimum.
