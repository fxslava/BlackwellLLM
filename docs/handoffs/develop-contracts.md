# Development architecture decisions and resource contracts

Wave 1 reviewed Engine `109879e` with Golden `51434b8`. This is the contract for implementation and review. For actual coverage use the [acceptance matrix](../testing/develop-acceptance.md) and fresh verification records. Keep [QSA numerical rules](../QSA_CONTRACT.md) and [hybrid arithmetic and stream rules](../hybrid_architecture.md). No change to public creation, dense service, ABI, default OFF, the 384-position limit or numerical thresholds.

## Dependencies and implementation order

Arrows point to dependencies. Dotted edges are conditional on Wave 3 approval.

~~~mermaid
flowchart TD
  CLI[CLI] --> S[InferenceSession]
  S --> Plan[resolve_chat and backend sizing]
  S -.-> Budget[Process and session reservation ledger]
  Plan -.-> Budget
  Plan --> Caps[Hardware constraints and owner estimates]
  S --> Dense[Dense engine and runtime config]
  S --> Adapter[Q4 backend]
  Adapter --> T[TextWeights and NgramReader]
  Adapter --> G[Generation and phase replay]
  G --> D[DecoderSession and DecoderState]
  D --> F[Forward and actual routing]
  F --> E[ExclusiveExperts]
  E --> H[HybridRuntime]
  H --> W[Schedule, Team, HybridTransport]
  E --> M[ExpertCache]
  H --> M
  M --> P[ExpertPolicy and MigrationQueue]
  F --> Q[QSA adapter]
  D --> Q
  Q --> K[PageStore]
  Q --> A[Selected attention and INT8 codec]
  F --> R[GDN, PLE and indexer]
  Dense --> B[GQA and gated full attention]
~~~

The backend composes owners. Generation borrows them. Compute consumes typed views on the caller's stream. A synchronous callback consumes provisional bytes only. No lower-level module should import the application session or ask a global object for a kernel, page, worker or weight.

| Owner | Exclusive edit surface under src/core unless indicated | Dependency and source-backed gap at baseline |
|---|---|---|
| Storage, KV and attention | kv_pages.h, q4_cache.h | PageStore::plan sizes the store, QsaCache adds descriptor planes after constructing it. The adapter needs a whole-cap check before allocation. PageStore::describe repeats uploads. QsaCache::commit reads status before the store's readiness check. |
| Storage, model and PLE | q4_weights.h/.cpp, q4_ngram.h | TextWeights::schema and SafetensorsLoader validate the text export. Expert file streams stay live past CLI preload. NgramReader::batch allocates sort and staging storage per tile. The reader and planner need common rounded payload sizing. |
| Lead, expert residency and execution | moe_storage.h/.cpp, moe_policy.h, q4_offload.h, q4_hybrid.h, q4_cpu.h (cpu::Team::workspace_bytes), q4_team.cpp, q4_transport.h, operation_cancelled.h | One generation per token and one touch per migration cannot encode grouped demand. Team futures carry runtime errors, cancellation is ambiguous and a second failure can be lost when only waiting on siblings. Keep synchronous owners and disk streaming independent. |
| Lead, prefill | q4_session.h, q4_state.h, q4_forward.h, q4_generation.h and private prefill helpers | DecoderState::run calls forward_one once per row. Step::ffn downloads routes, projects and migrates each token. Multirow PLE reads alone cannot amortize expert loading. |
| Lead, session and configuration | inference_config.cpp, inference_session.cpp, q4_inference.cpp, q4_tuning.h, q4_decoder.h, corresponding include/blackwell and CLI option files | resolve_chat contains combined constants and duplicates staging sizes. Q4Backend checks a subset of allocations after loading and passes an empty stop token. Keep requested options, resolved plan and mutable state distinct. |
| Test owner | tests/validation and coordinated Golden test extensions | Extend established suites and references. No new Engine integration target. Lead owns serialized runs and paired reports. |
| Architect | This decision record, source and change review | Review each contract amendment with the owner and test owner before merge. The lead also owns the future facade proposal. |

Run the two storage tasks alongside lead work. Establish sizes, cancellation type and grouped migration semantics before wiring prefill and session planning. Review the combined diff, then run both build configurations, sanitizers and targeted Golden controls. The ledger depends on acceptance of **all** subsystem contracts, including failure, capacity, concurrency and telemetry tests.

## Contract vocabulary

All sizes are checked byte counts. Validate sums, products, alignment, caps, cardinality and numeric narrowing before allocation. Distinguish pageable RAM, pinned RAM and device bytes. Physical host and commit checks include pinned bytes once. Pinning also has a separate cap. Workspace is a tagged subset of those physical allocations. Compare the maximum simultaneously live total across load, steady execution and recovery. Overlap charges add. Only mutually exclusive lifetimes may use the larger of two amounts. Explicit slack for the driver, allocator, metadata and thread stacks stays visible as allowance. Never present slack or a budget as measured usage.

For a fixed topology each required allocation below has minimum = recommended = maximum unless a range is stated. The ranges describe supported choices before construction. Fixed user values make the chosen point a hard requirement. Only unpinned expert slots and team counts may shrink automatically. All unspecified resource axes are zero for that owner. Credit no cross-session sharing until lifetime and identity are verified. No live resize of fixed pools. Idle capacity is reusable locally. The amount releasable to another owner is zero until storage is actually freed.

| Owner and lifetime | Hard requirements and preferences | Usage, protection and recovery |
|---|---|---|
| Immutable text payload, load to last reader | Device BF16 sum from the selected schema, capped at 5389 MiB. Temporary 16 MiB pinned upload. Include selected shard metadata, file streams and expert source tables under the host allowance. | Validate selected types, shapes, extents, overlap, PLE adjacency and scale before upload. Compare sum of allocated tensor sizes with schema. Keep streams until last preload. Golden may preload again. No mutation or eviction of borrowed weights. |
| PLE reader, configuration to idle teardown | Pageable SSD cache 0, hybrid one slot through table row count with 64 MiB preferred rounded down to whole tagged slots, RAM exactly 128 × 1250028 × 128 bytes. At most 1024 requests and 128 KiB private tile. One serialized reader. | Track resident bytes, slot capacity, source bytes, hits, duplicates and evictions. Only cached SSD rows may be replaced during a read. Reconfigure after drain. Publish a tile only after all reads. Failed replacement can require explicit reconfigure. |
| Expert bank, preload through last lease | N = 10240, S = 1769504 aligned bytes. Reserve N × S host payload through recovery. Device 1 to min(N,1024,2048 MiB / S) slots, prefer largest feasible through 1024. Async pinned 16 × S, synchronous 2 × S and at most 16 slots subject to separate 96 MiB pools. Include factors, slot metadata and policy history. | Track host/device owners × S, free slots, peak occupied slots, traffic and cancellations. Free slot capacity does not reduce a device reservation. Soft protection 0–2 generations, default 1. No displacement of a leased RAM record. Wait for device last use. Drain and return displaced owners on failure. |
| Hybrid and GPU execution, team lifetime | GPU schedule has zero CPU teams. Hybrid 1–6 workers total limited by hardware, prefer four single-thread teams. One active job per team, at most eight records per row. Per team charge copied input, cpu::detail::Scratch, Result and bounded job bookkeeping. Hybrid pin 9 × 2048 floats. Async status 56 pinned ints. One expert compute stream and bounded upload/download streams. | Report available teams, assigned jobs, high water, completions, waits and accepted failures separately. Teams hold leases through final barrier. Collect all accepted futures before upload, release or error return. Join workers before transport and bank teardown. Never reclaim staging until DMA ends. |
| PageStore and QsaCache, session to final lease | PageStore::plan includes 10 layers of 16-row pages, one spare tail per layer, active versions, RAM staging, packed status, slots and tickets. Original row 2048 bytes. Optional extra 1040-byte encoded row. Add device table, host tables for 10 × 64 calls and one status per side. Legacy dense KV lives in DecoderState instead. | Track reserved pools separately from live, peak and free payload by tier, descriptor traffic, packing and COW. Readers retain immutable versions through completion, including across reset. Last lease retains the arena. Never recycle unconfirmed slots. Out-of-space abort leaves committed prefix visible. |
| Decoder and prefill, one transaction in flight | DecoderState::bytes includes recurrent and convolution copies, indexer, PLE and any legacy KV. Baseline 8 MiB device scratch and 128 KiB each pinned and device PLE rows, one producer and transfer stream. Account for all additional grouped activations and route buffers. Prompt 1–64, default 64. Experimental grouped request 2–8, prefer 8 for evaluation. | Track scratch capacity and peak span, tile rows, actual grouped rows and transfers. Borrow logits until next call or reset. No eviction of prefix or pending mutable state. Join producer before recycling tile. Drain all affected streams on failure. |
| Session, construction to teardown | One owner thread. Q4 4–384 positions, default 384. Reserve host history, tokenizer and provisional text under bounded allowances, 248320 floats of logits and optional equal count of rank IDs. Preserve 8192 MiB system RAM and 1536 MiB free device headroom, usable caps 65536/9216 MiB. Dense retains its own runtime geometry and caps. | Inspect free RAM and commit, device availability and CPU capacity before admission. Report effective plan separately from actual allocations. Refuse impossible requests before loading. No active-session mutation from callbacks. Failure restores committed history by phase-correct replay or requires reconstruction. |

Telemetry here specifies required observations for closure. A missing counter or an unverified allowance stays open. Use owner-thread snapshots for mutable counters, lock the page pool for reader-sensitive totals and use immutable snapshots for any new cross-thread reporting.

## Decisions and invariants

1. **Keep storage contracts narrow.** GQA's paging/paged_kv_cache.h uses a sequence-wide page ID spanning layers, fork/rewind and head-major planes. PageStore owns per-layer versioned token-major payloads. Safe common boundaries are checked sizing, capacity reporting, phase, layout validation and completion lifetime. Directly exchanging tables would break both layout and lifetime. Keep specialized GQA, gated full attention and QSA launchers. Require exact extents, causal coverage, explicit caller stream and completion before reuse for each. QSA keeps one global denominator, original BF16 continuation and decode-only packed reads. A staged copy is reusable only for the same immutable version, layer and representation on the same ordered stream. Invalidate reuse at tile boundaries and on failure.
2. **Exclusive residency.** ExpertPolicy ranks eligible candidates. MigrationQueue schedules actual demand. ExpertCache owns physical transitions. Keep original ownership private through victim save, upload and terminal event. Publish without throwing. Failed migration drains, restores first displaced owners and clears or poisons. HostLease blocks same-key migration. Soft age and frequency never override hard leases. No speculative execution.
3. **Layer-major prefill is opt-in.** Require GPU schedule, paged BF16 arithmetic and 2–8 row chunk. Preserve single-row, hybrid, NumPy and legacy controls. Use batched projections and actual per-row routing. Validate every normalized row first. Group unique experts within a layer and issue at most eight per migration. Nonempty masks encode real row membership. Advance one generation per row, age by distance from last use and count each real demand. Preserve original score rank and ascending expert accumulation per row. Keep fixed-width operators row-scoped until separately verified. Run PLE, GDN and attention causally in absolute order. Keep one state publication after all layers, statuses and transfers succeed. Require exact comparison with the same arithmetic and explicit multirow execution evidence before acceptance.
4. **Typed cooperative cancellation.** Only explicit stop checks signal operation cancellation. Real worker, CUDA, allocation and replay faults propagate independently even during cancellation. Stop admission, collect all accepted work, check drains and discard provisional output. Do not retry using an owner whose drain or replay failed. Reset invalidates history and sequence identity after drain. Destructors never throw.
5. **Future coordination only.** An application session submits a checked aggregate plan before model construction. Charge process and session quotas atomically. Use a move-only reservation with automatic rollback for partial construction. Reconcile actual allocation against reservation, commit once, retain until the last physical owner releases. Immutable sharing requires a validated checkpoint identity, device, representation and a real common owner. Charge it once globally, attribute references to sessions and reject conflicting sizes. Never deduplicate mutable caches by filename. Keep pending, committed, current, peak and available amounts distinct. A failed drain retains its charge. Request idle release outside ledger locks, recheck actual returns, then resize or refuse. No allocation, CUDA, callbacks, execution policy or waits under the bookkeeping lock. Race competing requests at capacity and exercise cancellation and rollback before enabling this path.

Wave 1 design approval permits subsystem implementation after baseline verification. It grants no implementation acceptance, facade approval, performance claim or public release.

## Wave 2 independent source review

Reviewed the implementation against the freeze at `1177e9d` during development. **GO for subsystem verification.** This decision is conditional on the [test matrix](../testing/develop-acceptance.md) for a checkpoint. Numerical, throughput and release decisions remain independent.

| Source inspected | Finding |
|---|---|
| `inference_config.cpp`, `q4_tuning.h`, `q4_inference.cpp` | Owner sizes feed one hardware-independent candidate. The migration planner already adds pinned ranges and mixer rows. Count host pinning once and remove the mixer overlap from scratch. Reject fixed constraints before CUDA inspection. CLI-only preload metadata release preserves Golden's secondary reads. |
| `kv_pages.h`, `q4_cache.h`, `q4_ngram.h`, `q4_weights.cpp` | Check whole-adapter budget before constructing the store. A prepare callback queues consumer status only after seal validation. Query the event before reading status. Layer changes, possible packed holes and transaction end invalidate reuse. The reader reuses one bounded workspace. Planning and loading share the fixed tensor schema. |
| `moe_policy.h`, `moe_storage.cpp`, `q4_offload.h` | Generation count advances by actual tile length. Validate masks before queuing. Last set bit determines age and population determines frequency. Grouped savings count avoided physical demands, including potential hits. They do not measure bytes or latency. |
| `q4_hybrid.h`, `q4_team.cpp`, `q4_session.h`, `q4_state.h` | Collect sibling futures even on exceptional exit. Typed stop propagates separately from a producer or worker fault. Failed drains and failed state reset block reuse. Submitted and completed counts refer to team jobs. Failed rows are separate. |
| `q4_forward.h` and Golden `q4_lifecycle_stage.h` | HC reads, joins, router and shared projections use the actual row count. The expert GEMM dimension counts real rows for each ID. Scratch covers suppressed writes on invalid scales. PLE, attention, recurrence, fixed-width activations and logits retain ordered operations. The Golden selector checks multirow traces, saved demands, exact logits and rollback. |

**Wave 3 remains gated.** Before crediting global capacity, close these concrete gaps.

1. Dense `runtime_config.cpp` resolves geometry but `VRAMArena::allocate_weights_pool`, `allocate_dynamic_pool` and `hibernate` in `memory_pool.cpp` still size separate device, pinned and offloaded allocations. Include those phases and the conditional buffers in `engine_impl.h` in a checked dense estimate, including failed allocation and wakeup.
2. Q4 host and device allowances cover unknowns. Measure actual host metadata, team and producer overhead, allocator and driver costs separately from payload. `Team::workspace_bytes` covers the implementation object, excluding OS stacks and dynamic allocations. Fixed scratch capacity gives a bound. Instrument peak utilized scratch before claiming actual consumption.
3. Prove last-owner charging for page leases and host records retained beyond reset or teardown. A lease can retain an entire page pool. Keep mutable readers, file positions, session state and migration maps private. A common model path alone cannot justify sharing.
4. Verify partial allocation and recovery, failed drain and replay refusal, and complete same-policy checks before integration. Redistribution can count only actual releases. The current pools can reuse freed slots locally but cannot relinquish those bytes in place.
