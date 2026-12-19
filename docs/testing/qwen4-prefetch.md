# Q4 predictive migration contract

Design review against Engine `84564f0` and Golden `6890ab6`. This is a
proposal. The decoder still issues demand only. Keep drafts and speculative
work off by default, public generation disabled and DSV2 unchanged. Keep all
weight access, trace capture and offline policy comparisons in Golden.

## What the cache permits

[MigrationQueue](../../src/core/moe_storage.h) has eight cells. A full
[migrate](../../src/core/moe_storage.cpp) pushes **all eight** requests before
calling `next()`, then checks handle order against dispatch rank. Promotion
alone cannot integrate a speculative transfer. A matching active handle will
never be returned by `next()`, an unrelated active handle can prevent admission,
and a promoted queued request retains the earlier of two deadlines. A time
deadline and a demand rank have different units. Each rank also reuses a
specific pair of pinned ranges and completion events. A separate speculative
queue would leave the staging conflict unresolved.

The owner stages each upload with a host memcpy. Occupied slots require
`last_use → D2H → downloaded → H2D → ready`. The transfer stream waits for
the download while the host stages the upload. The terminal upload event
joins the batch. Publication then copies each recovered victim from pinned
memory into the incoming expert's RAM block. These serial host operations
compete with kernel submission. [check_batch](../../src/core/q4_offload.h)
also joins the expert computation to validate status. Device copy durations
alone understate the lead time. Trace callbacks can add host waits. Keep
profiled estimates separate from uninstrumented decode measurements.

## Smallest candidate if replay passes

1. **Observe** validated demand using `(layer, expert)` within a sequence.
   The [session](../../src/core/q4_session.h) starts one generation per row.
   Keep bounded counters and fixed-point decay in sequence-local metadata.
   Make a row visible to the next prediction only after successful observation.
   Discard provisional history on abort and reset history on sequence change.
   Do not reuse generation IDs. Only demand may call `ExpertPolicy::touch`.
2. **Rank** a bounded set per target layer with explicit confidence, stable
   ties and cold-start abstention. Return physical keys and scores only.
   Any future CPU consumer can read the same metadata. The predictor has
   no checkpoint, device pointer, eviction or queue authority.
3. **Admit** from the single decoder owner at a layer boundary before the
   actual route is known. Consult the cache for residency and pending keys.
   Estimate consumption from earlier layer samples. Subtract queue and DMA
   occupancy, slot readiness, paired service including host work and a
   variance allowance. Never sleep the decoder to meet a target time.
   Skip low-confidence, stale or infeasible work. Expire at the target layer.
4. **Submit** via the existing `MigrationQueue` only between demand batches.
   Use one bounded speculative batch, at most eight distinct free staging
   pairs and distinct eligible slots within the original reservations.
   Bound unused resident predictions as well as in-flight work. For NVFP4,
   each slot costs 1,769,504 bytes and the existing 16 pinned ranges total
   28,312,064 bytes. Skip speculation under pressure, including one-slot
   stress. Reuse [victim order](../../src/core/moe_policy.h) among eligible
   slots. Exclude active leases and reserved slots. Never give an upload
   artificial frequency or generation protection.
5. **Resolve** before admitting the next validated demand batch. Cancel
   unrelated queued requests. Reissue matching queued work at its actual
   demand rank, or promote it in place with a rank-aware ordering fix.
   For an active match, coalesce onto its existing handle. Join submitted
   transfers, publish in order and retire handles before reusing the cells.
   Recheck residency at each demand rank because earlier ranks may evict
   a prediction. A straggler can delay even an unrelated demand. Charge that
   delay in replay. Submission order, physical dispatch, original router
   ranks, scores, accumulation and status checks remain unchanged.
6. **Recover** on cancellation, sequence reset, exception or shutdown.
   Cancelling a handle does not stop DMA. Fence every actual reader and
   transfer using explicit streams and events, then commit or roll back the
   projected map before clearing slots or recycling staging. Retain the
   original RAM owners through the terminal event. Restore the first displaced
   owner of each slot on rollback. Keep drain failures fatal to further use.

## Evidence required

Measure readiness at demand arrival **before** any forced join. Separate
ordinary reuse, on-time prefetch, late matches, misses and predictions lost
to eviction. Report unused traffic, demand delays, useful residency lost
relative to paired demand-only replay and actual DMA/compute intersections.
Log speculative bytes separately from demand counters, resets and drains.
An offline future-aware reference belongs only in Golden.

Require reproducible held-out latency gains including host costs, independent
review and the [existing migration matrix](qwen4-test-matrix.md) before
advancing. Extend its existing hosts for full-batch promotion, active and
queued cancellation, slot pressure, injected failures, retry and shutdown.
Compare every routed ID, score, layer output, final hidden state and complete
logits against the ordered control. No simulated improvement certifies live
ownership, numerical parity or performance.
