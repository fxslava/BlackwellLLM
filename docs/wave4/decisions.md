# Architecture decisions for Qwen4 draft prefill

These decisions concern the in-process Engine. The default build still excludes Qwen4 drafts. Public Qwen4 release is out of scope. Use [the session API](api.md) and [execution reference](execution.md) for the actual controls. Historical reports mentioned below live in Golden at the preserved Wave 4 snapshot `831ebc5`.

## ADR 1 — Keep one decoder and make width a physical transaction boundary

**Decision.** Execute all live rows of a wide tile at each layer. Retain the single-row and mask paths. Use the same weights, PLE reader, recurrence, projections, page store and sampling code across modes. Bound the scratch at construction. Keep logical chunks, decoder rows, QSA slices, expert migration batches and GEMM row tiles independent.

**Evidence.** A larger scheduler call alone still visited all 40 layers once per eight rows in Wave 3. In the 4096-code capture, regrouping across 1024 rows reduced expert demands from 802,190 to 35,999 for the same 1,310,720 ordered assignments. Mean useful M rose from 1.63 to 36.41. See Golden `WAVE4_DEMAND.md`.

**Consequence.** The wide working set scales with configured maximum width. Short tails retain specialized kernels. One failed transaction is discarded, and the turn owner can replay earlier committed history. The physical limit of 1024 leaves the chat limit of 384 unchanged.

## ADR 2 — Preserve fast decode and existing callers

**Decision.** Omitted controls retain the established execution path. CPU-first and dynamic scheduling remain available for serial execution. A grouped session uses GPU expert scheduling. A decode token uses a single native decoder transaction and persistent expert storage. The existing small-batch option remains valid. Automatic mode is an explicit choice.

**Evidence.** Wide prefill benefits from many assignments per expert. Decode supplies one assignment per selected expert. A 1024-code cold screen had 470 continuation hits in 960 assignments with demand replicas versus 336 with either two-bank stream. The latter reserves half of a 1024-slot pool for prefill.

**Consequence.** No new layer streaming is submitted for decode. A configured wide session owns its workspace across turns. A serial session does not pay for wide activations or transient banks. Retained decode residency and first-token latency must both be compared before any default change. CPU singleton dispatch during wide prefill stays experimental.

### Automatic width within a GPU session

Keep the width ceiling independent of transfer timing. Auto fits the initial prompt capacity after generation reserve, capped by the requested scheduler chunk. At 320 formatted code positions and 1024 slots, a 256-row bound split the prompt and sent 18.90 GB. One 320-row transaction under a 512-row bound sent 12.64 GB and improved median prefill from 105.81 to 153.31 tokens/s. This comparison used identical visible IDs. The resolver still honors explicit widths and rejects incompatible overrides. A wide plan can allocate more workspace than a small first turn uses. Short residuals and decode retain the specialized path.

## ADR 3 — Keep immutable replicas independent of transfer timing

**Decision.** Expose exclusive ownership and immutable replication separately from demand versus streamed transfers. Only a valid retained host source permits dropping a GPU copy without a writeback. Keep the existing host budget and physical availability checks for the entire preload.

**Evidence.** Both cold 128-prose grouped placements sent 10.56 GB H2D. Replication removed 8.75 GB of victim D2H. It retains up to 1.812 GB more host payload after filling 1024 slots. Both alternatives initially preload 18.12 GB.

**Consequence.** Exclusive placement can reduce steady-state host retention. It cannot admit a machine unable to preload the full bank. Neither policy relies on paging or changes KV layout. A bounded partial replica would need separate per-record ownership and recovery evidence.

## ADR 4 — Make lookahead explicit and preserve a demand baseline

**Decision.** Keep demand loading as the automatic transfer policy. In the draft, explicit streaming uses two alternating banks with last-use events and a bounded pair of pinned staging areas. Late starts the next bank at first consumption of the current bank. Eager queues the next bank when entering the current layer. Both isolate the remaining persistent slots. A serial stream control belongs only to research.

**Evidence.** Golden `WAVE4_CRITICAL_PATH.md` records 39 of 39 future eager uploads ready by demand at width 1024, versus four of 39 at width 128. In the 1024-code cold screen eager reduced worker join by 2.71 ms versus late, yet total worker service increased by about 1047 ms. The schedules sent identical bytes. Contention, staging and launch interference remain possible explanations. Readiness alone cannot isolate their effects.

**Consequence.** Prefer measurements with matching prompts, slot counts, initialization and pool temperature. Never add overlapping owner waits, GPU kernels and DMA durations. Automatic transfer does not infer a deadline advantage from an isolated bandwidth number.

## ADR 5 — Keep online prediction outside the supported plan

**Decision.** Preserve Virtual Hot Experts in Golden. The router remains authoritative. No production prediction table, speculative eviction policy or future route input enters the decoder.

**Evidence.** Golden `WAVE4_VIRTUAL.md` replayed nonresident requests against measured eager prefixes. At width 1024 the oracle could cover only 11 additional records across three post-calibration chunks. At 128 modeled timely recall improved from 74.83% sequential to 88.47% adaptive. This was simulated coverage.

**Consequence.** Intermediate widths are candidates for further controlled study. A predictor must improve connected latency against both demand and deterministic streaming under bounded traffic, including fallback costs, before admission.

## ADR 6 — Keep arithmetic and release gates independent from speed

**Decision.** Use the validated BF16 projection panels, NVFP4 ordered dots, original GPU BF16 KV, causal QSA scorer and SIMT attention. Retain the original ordered GDN update. Exclude rejected Tensor Core attention and indexer candidates and the reordered GDN recurrence. Keep GQA arithmetic separate from QSA even though both use shared page contracts.

**Evidence.** The reordered recurrence failed the bytewise synthetic check. Rejected source remains at Engine `931dfdb`. Golden `WAVE3_RESULTS.md` explains the other numerical rejections. The earlier generation differential matched 283 rows across seven cases. Two answer checks still failed on capitalization and JSON formatting.

**Consequence.** Matching the ordered Engine is necessary. It cannot establish upstream native parity. No numerical threshold has been relaxed. Unresolved upstream comparisons, quality failures and release controls continue to apply.
