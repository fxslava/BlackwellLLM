# Wave 11 · Grouped route and synchronization audit

This source audit starts at the frozen [Wave 10](wave10.md) grouped Query schedule. Counts below describe the short profiled window. Other contexts can add KV service, waits and transfer pressure. Every wait count is an API count. None implies an equal number of exposed device bubbles.

## Reconcile the 93 blocking calls

| Calls per step | Site | Dependency |
|---:|---|---|
| 1 synchronous D2H | [Generation](../../src/core/q4_generation.h) | The CPU selects the next ID after copying 248,320 logits (993,280 B). |
| 1 synchronous D2H | [PLE](../../src/core/q4_forward.h) | The owner reads the four-byte validity word before proceeding. |
| 40 synchronous D2H | [Router](../../src/core/q4_forward.h) | Top-8 writes eight adjacent IDs and scores on the legacy stream. The CPU needs the 64-byte row before sorting and reserving. Grouped scatter receives its permutation by value. |
| 10 event synchronizations | [RAM KV](../../src/core/q4_spill.h) | Each full attention layer waits for the selected indices and metadata on the legacy stream before CPU lookup. |
| 40 stream synchronizations | [Grouped migration](../../src/core/moe_storage.cpp) | Compute joins the input fence, eight leases, six grouped kernels and 224-byte pinned sticky-status copy. The join also covers the last upload. The owner checks status before residual use. |
| 1 stream synchronization | [State transaction](../../src/core/q4_state.h) | Legacy execution finishes before committing the cursor, KV and recurrent state. |

The nonblocking streams explicitly join the legacy producer. The 471.42 stream waits per step equal one PLE ready ticket, 40 input fences, 320 lease dependencies and 110.42 transfer-side last-reader waits on misses. The latter count tracks uploads directly. The per-rank waits distinguish resident last-use generations from fresh ready generations. On longer inputs asynchronous KV prediction can add consumed, ready and uploaded tickets.

## Which ordering could explain missing overlap?

- [Session](../../src/core/q4_session.h) uses a separate nonblocking stream for PLE uploads. The CPU joins the producer before issuing the legacy wait on ready. One native PLE validity read follows. The RAM KV transport also creates a nonblocking transfer stream when configured for async.
- [ExpertCache](../../src/core/moe_storage.cpp) submits H2D directly from pinned layers on its own nonblocking transfer stream. Replica eviction pays no D2H. The transfer waits on the slot reader generation and records readiness. The separate exclusive-mode download stream carries no expert payload in this plan. A Query probe checks the transfer stream once on a nonempty burst. Neither success nor not-ready releases a lease.
- [ExclusiveExperts](../../src/core/q4_offload.h) uses nonblocking compute. The shared projections, score conversion and clear precede its legacy input event. Every rank wait precedes bank_scales. This all-eight barrier directly prevents an all-rank grouped reader from overlapping missing-record transfers of the same layer. The next route needs this layer's residual. Split resident work can bypass waiting for absent records only when it has separate initialized destinations, input readiness and last-reader coverage.
- The independent shared projections use the default stream after host submission of the copy burst. The route copy already returned before the first missing record can be submitted. No per-layer rank H2D occurs in grouped mode. There is no explicit upload-to-shared event edge. Nonblocking transfer does not acquire a legacy null-stream barrier just by virtue of the default-stream launches. An observed serialized physical order therefore needs a scheduling or resource hypothesis, beyond the explicit edges. The status join constrains host progress into the next layer. Removing that join would also require protecting the status and record generations, validating before publication and rolling back uncommitted state on failure.

## Isolated pinned route intervention

With the async route option enabled, a grouped owner reserves a separate 64-byte page-locked row and a timing-disabled event once. Charge this row to other pin usage alongside the 224-byte status block. The router and transfer use the same producer stream, which enforces input order without another stream wait. A dedicated stream would need a router-ready fence to start the same copy. The owner enqueues cudaMemcpyAsync, records the event, joins that generation, then copies the 64 metadata bytes into the original typed local row. This bounded host metadata copy is independent of the weight bank. Failure drains the producer before propagating the exception. Wide multirow routing is unchanged.

This arm exchanges 40 synchronous route calls for 40 asynchronous enqueues and 40 event joins. It retains the same host information dependency. Compare the total span from Top-8 completion to host visibility and the first physical DMA, as well as ordinary turn throughput. The Golden delivery analyzer checks pinned destination kind, stream, event generation and return after the physical copy. The existing Max-Plus reader already follows this event chain. Use the event synchronization return for async route visibility. Measuring only enqueue return would report premature readiness.

Tests in [test_q4_wide.cpp](../../tests/validation/test_q4_wide.cpp) exercise exact pin accounting, unsupported setup, sixteen changing route rows, stale status and valid output equality. The parent slot owns GPU validation and reports the measured comparison separately.
