# Qwen4 memory residency

## Admission and ownership

One InferenceSession owns an immutable model, decoder, expert cache and session budget. The Windows launchers serialize model ownership with Local\BWQ4PrecisionGPU. Separate applications can still use the board. The controller does not change Windows quotas.

[Admission](../../src/core/inference_config.cpp) resolves schedule and width, obtains the ledger from DecoderState, QsaCache, DecoderSession and TextWeights, and admits the initial number of expert slots. An explicit slot count must fit. Automatic tuning lowers it until the fixed allocations and one or more slots fit. The resident and offloaded paths both pass through [ResidencyBudget](../../src/core/q4_budget.h). The public API publishes Q4Plan after admission. The owner checks actual expert and pinned allocations at construction and the mutable pools at resize.

* GPU budget is the minimum of the requested cap, 9,216 MiB and free device bytes less the reserve, default 1,536 MiB. The ledger contains another 1,024 MiB for rounding, fragmentation, context and driver costs. There are no separate CUDA graph allocations in the Q4 path. Every planned dynamic state obeys fixed + active expert slots × 1,769,504 + reclaimable KV slots × 32,768 ≤ budget. Fixed includes append and overflow workspaces.
* Managed host bytes include the full expert preload, PLE reader, CPU teams if enabled, factors, history, sampling vectors, pageable originals, metadata, pinned staging and 2,144 MiB overhead. The cap uses the smaller of free physical RAM and free commit less 8 GiB, the requested limit and 64 GiB. Pinned memory also has a separate default 96 MiB cap. Sealed BF16 backing is allocated once, with working set growing as pages are touched.
* Windows can charge GPU mappings against process commit. The first million-position smoke reported 48,904,675,328 bytes of private commit against 42,013,872,896 managed host bytes. Engine e1142cb added a separate admission bound using host plan plus maximum charged GPU payload, with 2 GiB free system commit retained. Explicit --ram-mib bounds both plans. Construction checks PrivateUsage before admitting chat. The final long run started at 48,902,836,224 bytes of private commit under a 50,603,807,488-byte plan. The hard bounds cover the managed pools. Driver and unrelated process growth are outside the allocator and the commit estimate is not a continuous OS-enforced quota.

## Working sets and resizes

[ExpertCache](../../src/core/moe_storage.cpp) retains its migration queue, rank order, last-use events and CPU owner rules. Elastic mode requires demand transfers and immutable RAM replicas. It divides the device allocation into slabs of 16 expert records. Shrink waits on each retiring slot event, invalidates the slot and frees its physical slab. Growth rolls back newly acquired slabs if allocation fails. A fixed event array survives resizing. Exclusive ownership and streamed layer banks use their original fixed allocations.

[SpillStore](../../src/core/q4_spill.h) has a separate append ring, pageable sealed originals, prediction state, generation-tagged replicas and transfer fences. Only whole 128-page blocks can move. A smaller first block can force one-slot behavior. A working set larger than the pool uses exact sparse gather. See [KV page offload](KV_PAGE_OFFLOAD.md).

At a drained decoder boundary at least 64 positions after the previous decision, the owner estimates required pages from context plus upcoming rows. It first spends unused budget. Under contention it compares time per transferred byte using demand service time and the expert terminal-event wait. Over 1.25 times expert cost favors pages. Over 1.5 times KV cost favors experts when both miss. One expert slab can move per decision. These ratios are heuristics, pending larger matched studies. Wait per byte is a pressure proxy and cannot predict marginal throughput on its own.

Release always precedes admission. No pending free is counted as credit. The next allocation rechecks the free GPU reserve. On allocation failure the successfully reduced pool stays reduced and inference can use the minimum working set. Retry waits for the next epoch. Other CUDA errors propagate. Reset drains both pools, invalidates KV identities and restores the initial targets. Cancellation rebuilds committed history, so recovery latency increases with history length.

## Allocation examples

[Machine-readable plans](../../../Golden/evidence/wave5/runs/plans.json) use width 128, host cap 44,000 MiB, device cap 9,216 MiB and up to 1,024 experts. Numbers below are bytes. Device totals include the fixed 5,650,704,640-byte dense model and 1,073,741,824-byte allowance.

| Capacity | KV | Expert slots | KV device | Recurrent and indexer | Device scratch and staging | Pinned | Device total | Host total |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | GPU | 1,024 | 84,217,860 | 138,180,608 | 29,622,272 | 31,195,876 | 8,788,439,300 | 20,468,869,756 |
| 65,536 | GPU | 763 | 1,342,570,500 | 216,823,808 | 29,622,272 | 70,517,476 | 9,663,594,596 | 20,512,307,836 |
| 65,536 | RAM | 1,024 | 29,768,212 | 216,823,808 | 29,622,272 | 58,858,980 | 8,812,632,852 | 21,850,923,776 |
| 1,048,576 | RAM | 757 | 30,751,252 | 1,475,115,008 | 92,536,832 | 59,842,020 | 9,662,364,084 | 42,013,872,896 |

The last row includes 21,504,091,492 host bytes for KV and metadata. One extra complete position costs 20,480 BF16 payload bytes across ten layers and an amortized 1,280 GPU bytes for pooled indexer keys. Host metadata adds 28 bytes per layer-page plus shared tables. The ring, descriptors, staging and fragment allowance are itemized separately. Hardware allocator overhead per page was not isolated.
