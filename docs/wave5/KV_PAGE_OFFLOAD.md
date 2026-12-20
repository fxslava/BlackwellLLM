# Lossless Qwen4 KV offload

## Selecting the implementation

Use `--execution gpu --prefill-mode wide --kv ram --kv-slots 128 --kv-transfer sync --residency fixed` for the demand control. Change `sync` to `async` for previous-selection prediction. The dynamic profile requires replicated experts. Use `--kv gpu` as the resident control and omit RAM-only options. Legacy serial RAM mode retains its original pinned store. This document covers the wide BF16 path. Neither Python nor Golden data is part of inference.

## Data ownership and publication

Qwen4 has ten full attention layers. Each logical page holds 16 rows of 1,024 BF16 elements in K0, K1, V0, V1 order. One layer consumes 2,048 payload bytes per position and 32,768 bytes per full page. All ten layers consume 20,480 bytes per position. The GPU indexer retains its FP32 pooled keys and the decoder shadows its three raw tail rows separately. It can select support before a payload restoration. The four index heads select a single list shared across 16 query heads and two KV groups.

* The session is the sole writer. A page is identified by its full-attention layer and logical page number. A zero generation means the host original has never been published. A monotonic generation survives session reset. Every GPU lookup checks both generation and owner identity.
* For append, the writer maps logical pages modulo a per-layer device ring. Even 1,024 new rows starting at offset 15 span at most 65 pages. Appends never overwrite a committed partial prefix. Partial pages stay in this ring. They can span turns and occupy no reclaimable slots.
* On seal, every newly completed page is written once to a pinned slot. A CUDA completion event covers both these writes and the invalid-consumer status. Only a successful commit copies the completed bytes into pageable backing and gives each a generation. The current implementation eagerly writes sealed pages even if their first reuse is imminent.
* A clean replica may disappear without a writeback. The intrusive LRU touches all hits before assigning misses, which protects the union for the current slice when it fits. The page table is borrowed until the next consumer fence. Predicted replacements wait on a last-reader event. Later demands are deduplicated against the predicted mappings, and a stream join precedes use.
* Cancellation drains both streams, clears disposable mappings and predictions, and preserves committed backing and the tail prefix. It poisons the store on a failed drain. Reset invalidates all generations without growing the arenas. Continuation and rollback operate at the decoder's existing transaction boundaries.
* Changes in slot count require an idle writer. Growth adds whole blocks of 128 slots, releasing newly allocated blocks on failure. Shrink invalidates all clean mappings before freeing blocks. The first block contains 1–128 slots and preserves the initial slot count modulo 128. It cannot be reclaimed by the controller. A cold cache after shrink can cause new H2D transfers.

## Sparse scheduling and exact overflow

The GPU indexer produces at most 2,051 IDs per query. The owner copies them into one bounded pinned buffer, filters causal IDs and builds the union of requested pages across at most 64 queries. This host join is a latency cost. Dirty pages use their append-ring addresses. Ordinary hits use their existing GPU replicas. Misses restore the original 32 KiB through a pinned upload lane. In async mode only the previous observed selection of the same layer may be predicted before its QKV projections. This uses a nonblocking CUDA stream, a producer fence and a consumer wait. The pinned lane drains after at most 128 pages. It provides backpressure, so a large prediction may stall the host. A useful prediction need not have overlapped computation.

When the selected sealed union exceeds the replica count, the owner first tries [shared overflow](../workspace/WAVE6_EXECUTION.md) for eight or more queries and at most 128 missing pages. If this fails the size test, the owner processes one query at a time. It sorts and deduplicates selected token IDs, copies missing BF16 rows by physical rank into a fixed gather area and transfers the span from the first to last missing rank. Hits and ring addresses remain valid. Missing pages bypass the LRU. The pointed kernel reads the gather area only at missing ranks. It performs one global normalization and keeps the original modulo-256 summation order and physical PV order. This bounded gather substitutes the pointed reference for intra-head and experimental Tensor Core dispatch on overflow. The `tiled_queries` counter identifies these rows. There is no page-local softmax or reduction over independently normalized tiles.

Above physical ID 65,535 the selector replaces the short mask with two block radix sorts over the same support. One establishes distinct ascending positions. The next groups their ranks by position modulo 256. Each rank needs 12 bits. Its unused upper nibble stores the upper four bits of the corresponding position, preserving the 8,720-byte scratch record through ID 1,048,575. This representation establishes a logical bound only. See the separate long-generation report for executed positions.

## Memory model

Let N = ceil(capacity / 16), R = min(N, 65), S = number of global clean replica slots, A = 10 × R × 32,768 and G = 2,051 × 2,048. The page pool charges the following byte counts before allocation. The table uses 16-byte `PageView` records on x64.

| Allocation | Bytes |
|---|---:|
| Pageable backing, including final page padding | 10 × N × 32,768 |
| GPU payload and overflow scratch | A + S × 32,768 + G + 8,720 |
| Device descriptors and invalid status | N × 16 + 4 |
| Pinned staging, descriptors and status | A + min(N,128) × 32,768 + G + N × 16 + 64 × 2,051 × 4 + 4 |
| Independent device indexer keys | 10 × floor(capacity/4) × 128 × 4 |

`SpillStore::plan` also charges host metadata, including a 24-byte page entry and 4-byte prediction capacity per logical page on this Windows x64 build, a fixed 655,360-entry physical-owner array, allocation handles, selection buffers and object storage. The fixed array keeps growth independent of additional host allocations. Total pinned staging remains below 32 MiB at the architectural limit. These counts describe requested allocation bytes. Driver events, allocator rounding, heap bookkeeping, optional trace I/O buffers and process-wide runtime allocations consume additional slack. They are outside the per-page arithmetic. Recurrent state, PLE buffers, experts and projection scratch are budgeted separately. Admission charges full pageable capacity. Allocation grows in 40 MiB slabs before seal, clipped at capacity. Physical RAM usage depends on pages actually touched.

## Evidence and interpretation

`requests` counts distinct selected sealed pages per 64-query slice or smaller call. `hits` includes already mapped predictions. `faults` is the uncovered count. The byte hit rate for equal-size pages is hits/requests when requests are positive. `payload_h2d` measures restores, predictions and overflow gathers including holes in their transferred span. Total H2D also includes descriptors. Total D2H includes index IDs, newly sealed originals and status. `fault_ns` accumulates host-observed demand service intervals including staging and waits. It excludes speculative transfer work, indexer readback and some device contention. It cannot establish PCIe overlap, a per-fault percentile or end-to-end speedup.

Set `BW_QSA_TRACE` to a new CSV file for a single uninterrupted session. Rows are provisional and appended at selection time, so separate cancellation or reset runs. The schema and offline policy comparisons are in [QSA page reuse](QSA_PAGE_REUSE.md).

Build `validation_tests` with Q4 drafts on and research off. With exclusive GPU access, run `validation_tests.exe --gtest_filter=Q4Spill*.*:Q4CudaElastic.* --gtest_output=json:kv-checks.json`. The tests cover exact restored bits, forced one-slot pressure, sparse overflow, async cancellation, dirty ring wraps, regression against GPU attention, and the final supported physical position. The CPU-only `Q4SpillPlan.*` test checks admission and bounded staging. The existence of these tests does not establish a hardware pass. See [Wave 5 acceptance](WAVE5_ACCEPTANCE.md) for run status.
