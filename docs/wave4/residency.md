# Expert residency and transfer policies

Draft Qwen4 chat exposes two independent choices through `ChatOptions::q4` and the CLI. `residency` / `--expert-residency` determines who owns a valid copy after migration. `transfer` / `--expert-transfer` determines when copies start. `--execution` selects mathematical execution resources. Placement never replaces or predicts the router's selected IDs, probabilities or accumulation order.

| Choice | Draft status and dependencies | Appropriate use | Cost or limitation |
|---|---|---|---|
| exclusive + demand | Existing path, including CPU-first and dynamic | Constrained steady-state host memory, preserving previous behavior | Occupied GPU victims need a return copy |
| replicated + demand | GPU scheduling | Reuse an immutable preload, especially for sparse or short prompts | Retains the complete host bank |
| replicated + late | Explicit wide GPU BF16, chunk > 8, slots > 512 | Experiment with many active experts per layer and overlap behind current MoE | Uploads even unused experts and halves persistent capacity at 1024 slots |
| replicated + eager | Same restrictions | Experiment with a longer upload window when late issue misses demand | Can interfere with submission during router readback |
| automatic transfer | Resolves to demand | Avoid speculative bandwidth and preserve persistent capacity | Does not try to predict a streaming win |
| serial transfer control | Internal research only | Separate placement from overlap by starting a bank at first use | No interlayer lookahead. Distinct from serial *prefill* |
| Virtual Hot Experts | Offline research only | Evaluate future nonresident demand from completed chunk history | No verified end-to-end benefit |

Use `--expert-residency auto` to resolve wide prefill to replicas and ordinary prefill to exclusive. See the [API reference](api.md) for admission, [resource planner](memory.md) for limits and [performance guide](performance.md) for measured trade-offs. Explicit incompatible settings fail validation. An explicit `--slots` count refers to the **total** capacity.

## Record and ownership lifecycle

Each layer contains 256 immutable NVFP4 records, identified by layer and expert ID. Each record occupies 1,769,504 aligned bytes for three projections, scales, scalar pairs and padding. It is read once into a host block. A GPU slot holds exactly one aligned record. An event follows the last scheduled consumer. A selection of that slot as victim does not permit overwriting it before that event.

~~~text
exclusive miss, occupied slot
  old GPU owner ──last use──> victim staging (D2H) ──saved event──┐
  new host owner ──CPU copy──> upload staging ───────────────────┴─> slot (H2D)
  terminal event ──> publish slot and transfer host block to displaced owner

replicated miss
  immutable host owner ──CPU copy──> upload staging ──────────────┐
  old GPU copy ──last use─────────────────────────────────────────┴─> slot (H2D)
  terminal event ──> publish copy, keep authoritative host block
~~~

[ExpertCache](../../src/core/moe_storage.cpp) operates on at most eight distinct records per migration batch. Slot choices are projected across the batch. If a later demand needs an earlier displaced exclusive record, the saved victim is its source. Before publishing, the owner checks the terminal upload event, transaction and cancellation state. Exclusive rollback restores original owners from pinned saves. Replica rollback can invalidate provisional slots and retry from host. Drains must complete before staging reuse.

[ExpertPolicy](../../src/core/moe_policy.h) separates soft eviction preference from hard leases and events. It ranks candidates by protection age, optional demand frequency, recency and physical record index. Protection depth zero disables frequency preference. Logical generations advance by actual row count, including partial tiles. Grouped demand updates carry count and last row. A new sequence clears demand history. Sequence and generation tags prevent stale migration work from being mistaken for new requests.

## Two-bank scheduling

For S slots, streaming reserves S − 512 persistent demand slots plus banks A and B of 256 contiguous records each. Each bank holds 452,993,024 bytes. No new pinned staging is added. Only physical tiles over eight rows engage the streaming hook. One-token decode and small tails return to demand loading in the persistent slots, without repacking the banks. This preserves existing persistent records during a wide tile but does not warm an empty decode pool.

~~~text
owner          layer L attention/GDN ─── router ── join L ── MoE L ── layer L+1 ...
eager issue    queue L+1 after L producer ─────────┘
late issue                                          issue L+1 ─────┘
transfer       finish L ── wait for free bank ── copy L+1 ── signal ready
compute        read A for L ── last use A ── read B for L+1 ── last use B
reuse          A for L+2 must wait for last use A
~~~

The diagram shows dependencies, with no promise about elapsed time. The first layer starts from an unfilled bank. Eager queues the successor at layer entry. A future waits for the preceding producer to release the two pinned halves and stream. Late queues the successor when the current bank has been joined at first demand. Bank parity alternates. The worker waits on the bank's last-use event, then rotates between pinned halves of eight records each. A copy completion event protects each half from premature CPU writes. One full bank requires 32 H2D calls. A complete 40-layer streamed transaction sends 18,119,720,960 bytes irrespective of token count.

The [router wait](../qwen4/dma-submission.md) is deliberately separate from the two blocking device-to-host copies. On the streamed wide path, the owner synchronizes the legacy compute stream before copying IDs and probabilities. The independent upload stream can still submit bursts while the owner waits. This preserves CPU validation of all eight ranks and the last-use events. On the [12K profile](../qwen4/wave8.md) expert DMA overlap rose from 36.72% to 67.99% with the same 217.437 GB payload.

The router remains authoritative. The consumer waits for a complete bank, processes only selected experts and records last use on the compute stream. The worker checks cancellation between blocks. An exception after partial submission requires draining the worker chain and transfer stream before reusing storage. Cancellation or reset joins consumers, clears pending migration and invalidates demand slots. Exclusive clear writes valid victims back. On a failed turn Generation restores previously committed history. A failed drain or failed replay requires rebuilding the session. Callers must never destroy the session while a call is active.

## Diagnostics and prediction limits

With `--prefill-stats`, `prefill_upload` includes unused expert uploads. `stream_bytes - stream_useful_bytes` counts unused streaming payload. `stream_wait_ns` covers the owner's bank joins, including scheduling delays. It does not isolate DMA time. First transient use counts as a miss, so multiplying misses by stride can undercount streaming traffic. CPU team work also prevents deriving traffic just from route counts. Prefer the actual expert byte counters and keep them separate from page descriptors, host staging and activations.

In Golden's offline study, ranking used completed earlier chunks of the same session, including history of experts evicted from VRAM. An oracle alone saw later demand. Under measured eager upload prefixes at 1024, the oracle gained just 11 timely records across three future code chunks. At 256 and 512 a separate service model found ranking sensitive to whether a few banks were fully late or many were partly late. Coverage does not establish a wall-time gain. No prediction API or speculative cache pollution is required by these modes.
