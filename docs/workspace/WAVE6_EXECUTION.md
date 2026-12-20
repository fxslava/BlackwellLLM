# Wave 6 Qwen4 RAM execution

These changes apply to the existing draft InferenceSession and CLI. Keep the Release build flags and ownership rules in [the workflow](DEVELOPMENT_WORKFLOW.md). The [Wave 5 store](../wave5/KV_PAGE_OFFLOAD.md) remains the basis for admission, cancellation, generation handling and commit. Model arithmetic, default options and expert placement are unchanged.

## Session controls

Select GPU wide prefill, original RAM-backed KV and ordered arithmetic with the following options. Supply the model and context separately. The physical page count excludes the append ring and overflow workspace.

~~~text
--execution gpu --prefill-mode wide --prefill-width 1024 --attention-backend reference
--kv ram --kv-slots 2048 --kv-transfer sync --residency fixed --slots 768
--prefill-stats --trace-tokens
~~~

The example reserves 64 MiB in clean KV pages. Choose a context of at least 3,265 positions for this slot count. Use --residency dynamic for the existing elastic policy with replicated demand experts. The driver reports the admitted and effective pools separately. Context limit includes the chat template, reply, EOS and history.

## Reader leases and transfer order

~~~text
same-layer history -> optional predicted replica DMA -> prediction ready
current projections -> pooled keys -> score -> stable IDs -----+
previous consumer -> ID readback fence <-----------------------+
                        |
                  exact page union
                        |
        hits protected before miss assignment
             /                 |                  \
 normal slab runs     shared overflow pages     single rank span
             \                 |                  /
          attention on original per-query support
                        |
         sealed page DMA -> commit fence -> host generation
~~~

Normal restoration packs 32 KiB originals into the existing bounded pinned lane and merges physically consecutive destinations within one device slab. A run ends on a gap, slab boundary, lane wrap or end of batch. The last prediction run is submitted before the ready event. A producer cannot select a destination twice in the same union. A lane wrap waits for its previous DMA. The explicit async mode joins final demand DMA with a stream event. The next selection readback fences all prior consumers, descriptors and pinned sources before reuse. An intervening prediction synchronizes the outstanding upload ticket before repacking. Cancellation drains both streams and drops unsubmitted runs. A failed drain poisons the store.

The 4,200,448-byte rank workspace can hold 128 complete pages without another allocation. If a slice exceeds the clean pool and at least eight queries require at most 128 missing pages in total, a single transient upload covers those missing pages. The descriptor table references resident hits, live append rows and transient pages together. The normal slice scratch supports ordered pointer dispatch on this path. All other oversized slices retain the one-row ordered gather. Decode keeps the rank fallback. Both overflow paths count in tiled_queries, including explicit tensor plans, and neither promotes transient contents into the cache. Dirty page persistence now splits contiguous D2H runs only at ring wrap and layer boundaries.

kv_ns measures owner time including any blocking lane drains. In async mode it ends at the queued wait for normal and shared restores. It excludes later device waits. Single-row rank uploads still synchronize. Do not compare this counter as exposed latency or infer overlap from predicted hits. The existing dynamic controller consumes this service proxy, so measure dynamic plans independently.

## Host backing

Admission still charges the full unquantized context. The store reserves a vector of host allocation handles. Before publishing an active transaction it allocates enough pageable blocks to cover every newly sealed page. A block covers 128 page numbers in all ten layers, or 40 MiB, clipped at capacity. Allocation failure leaves the prior transaction inactive, its bytes intact and any successful allocations retained for retry. A partial tail needs no host original. The high-water mark persists across cancellation and reset. Reset clears generations so no old bytes are reachable. Destruction frees the blocks after both streams drain.

SpillStore::committed_bytes() counts backing payload on allocated blocks. The CLI kv_host field remains the full host plan, including metadata. Neither figure measures process RSS or Windows private commit. Continue sampling both on long runs. In particular, lazy allocation does not guarantee future physical RAM or commit availability.

## Exact selection and tracing

For slices beginning at position 4,096 or later the connected indexer finds the 512th score using four descending byte histograms. Scores are finite nonnegative sums of rectified dot products. The kernel compacts higher scores and the first required threshold ties in group order, then performs one stable 512-key sort. All rows must have 512 completed groups. Earlier slices retain the legacy dispatch. FP32 grouped keys occupy 1,280 MiB across all layers at maximum capacity. The shared 64-row score slab is at most 64 MiB. No larger score matrix or altered RoPE is needed.

Set BW_QSA_GROUP_TRACE to a fresh binary file for optional RAM diagnostics. Each row has 517 little-endian int32 fields. The first four are QSA ordinal, absolute position, transaction start and phase (0 prefill, 1 decode). The remaining 513 are group IDs in score order, then any incomplete tail, padded with -1. This records first-row IDs divided by four. The trace is provisional through commit, includes discarded work after cancellation and cannot restore model state. Allow 20,680 bytes per executed position for ten layers. Unset the variable for timing without traces. Existing BW_QSA_TRACE page CSV remains available.

Validate with Q4Spill*, Q4CpuElastic and Q4CudaElastic plus the paired Golden checkpoint tests. Keep the [frozen arithmetic contract](NUMERICAL_ACCEPTANCE.md). The prototype timings, corpus and admission limits are in the paired Golden Wave 6 reports.

## Private research fixtures

Only BLACKWELL_QSA_RESEARCH builds honor BW_Q4_INDEX_FIXTURE and BW_Q4_ATTN_FIXTURE. Use fresh private file paths for an aligned width-1,024 prefill of 8,192 positions, with 64-row QSA slices. The hooks check offsets and reject unexpected layouts. Unset both variables outside capture. Reusing an output or feeding short slices is an error. Profiling builds expose QSA.profile8k for the final 1,024 positions in layer 39. The standalone experimental headers do not participate in decoder dispatch.

The indexer file stores 1,024 × 4 × 128 prepared query floats at absolute positions 7,168 through 8,191, followed by 2,048 × 128 pooled key floats. The attention file stores 128 consecutive blocks. Every block contains 64 × 512 K and then 64 × 512 V floats before append. The last sixteen blocks each add 64 × 4,096 Q floats, the same count of gate floats and 64 × 2,051 int32 selected IDs. All files are little-endian. Store the original BF16 K and V in replay, retaining absolute IDs and the causal tail. The files are checkpoint-derived private data. They are unsuitable for state recovery or publication.
