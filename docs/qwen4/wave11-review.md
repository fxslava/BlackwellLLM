# Wave 11 independent review

Scope covers the Engine changes from `d99a944` through `7d1f777` and an independent recalculation from Golden delivery CSV files. This is a source review and offline check. GPU validation and any later graph changes need their own evidence. No blocking ordering defect was apparent in the reviewed connected decode path.

## Direct timestamp check

Group `delivery-{lru,query}.csv` by `(forward, layer)` separately for each capture under Golden `evidence/wave10` and `evidence/wave11`. Each group had one distinct reader timestamp. Reduce each group to one sample, `(read - max(end)) / 1000` µs. Count entries with `consumer_api < max(end)` once per layer. Each file had 1,325 records over 431 layers with misses. Every delay was nonnegative. All-hit layers have no last DMA.

| Capture | Mean µs | Median µs | Reader API entered before final DMA end |
|---|---:|---:|---:|
| Wave 10 LRU | 79.295 | 72.065 | 431/431 |
| Wave 10 Query | 79.329 | 71.202 | 430/431 |
| Wave 11 baseline LRU | 71.955 | 67.041 | 431/431 |
| Wave 11 baseline Query | 93.382 | 69.953 | 430/431 |

The 165 µs estimate overstates the typical final-copy gap. Late entry to the grouped launch cannot account for most delays here. API entry alone leaves driver release, queueing, intervening work and dependency waits unresolved. Neither plain speed nor a ranking follows from these profiled samples. For split traces, select the missing subset as the upload-dependent reader. Count physical overlap separately by intersecting the union of resident kernel intervals with the union of same-layer expert H2D intervals. Including host ranges or gaps within a DMA burst would overstate overlap.

## Ordering and ownership

* [Route delivery](../../src/core/q4_offload.h) preserves a real host dependency. The pinned variant records and joins a visibility event on the legacy stream after copying eight IDs and eight scores. Only then can the CPU read the row and reserve slots. The exception path attempts a stream drain. The planner and owner both count the extra 64-byte payload. Expect one event join per route in place of each blocking route copy.
* [Migration](../../src/core/moe_storage.cpp) reserves hits before selecting distinct victim slots. Every overwrite waits for the prior reader. In a mixed group, resident ranks wait for their own prior readers and can launch after route visibility. The [first subset](../../src/core/q4_forward.h) reads the existing input and uses scratch separate from score rounding and shared projections. The missing subset follows both the input fence and matching upload events. All-hit and all-miss routes use the single group. Mixed Query also queries the compute stream, which complicates causal attribution of any timing change.
* [Bank kernels](../../src/kernels/q4_bank.inl) reuse compact temporary rows sequentially on one compute stream. Each subset writes its final rows at the original expert-ID positions. One scatter applies the original score permutation in the original order. Split clears the sticky status once before the resident phase. Clearing it again would lose resident errors. The optional omitted merge clear is separate. Native single-row merge assigns all 2,048 outputs, saving 8,192 bytes of clear payload per layer. The wide path retains its clear.
* All eight last-use records follow scatter and the 224-byte pinned status readback. A nonterminal deferred group makes the legacy stream wait for the last record. The queue stays active and blocks external lookup and migration. Before the next lease or status reuse, the next route readback joins that legacy continuation. The owner checks the borrowed event, synchronizes if necessary, validates all status words and checks cancellation before publishing. The borrowed record cannot be recycled during this interval. A diagnostic trace callback forces an earlier join. The last layer still joins directly. Up to 39 direct host joins per token move to device waits, with possible host fallback.
* If interrupted before recording all readers, rollback synchronizes compute and transfer streams. Once pending, clear drains recorded readers and discards replica tags. [State](../../src/core/q4_state.h) keeps next-layer work provisional until the transaction joins. Failure cancels cursor and KV updates. [Session cleanup](../../src/core/q4_session.h) joins the PLE producer and drains expert work. [Generation](../../src/core/q4_generation.h) restores the committed prefix. A failed drain can require rebuilding the session.

## Limits of the checks

The [deferred test](../../tests/validation/test_q4_pinned.cpp) injects host status into a synthetic batch. The split cancellation fixture exercises transfers and resident readers separately. [Bank](../../tests/validation/test_q4_bank.cpp) and [single-row](../../tests/validation/test_q4_wide.cpp) fixtures cover arithmetic, poisoned outputs, route reuse and status retention. Test presence alone establishes no pass result.

For the combined path, exercise mixed hits with a malformed resident record and then a malformed incoming record, without diagnostic callbacks. Check the next-layer join rejects each failure before publication. Cancel in the pending interval, retry from a committed prefix and compare IDs, position and slot mappings against a clean run. Keep this gate separate from successful connected IDs and check wide prefill independently.
