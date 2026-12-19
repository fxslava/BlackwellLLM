# Qwen4 long prefill continuation

Stop after two candidate waves. Work only in D:/Projects/BW-QSA-Prefill and D:/Projects/BW-Golden-QSA-Prefill on local codex/qsa-prefill-optimization, based on 084fd39 and 682d59f. No pushes or merges. Keep model storage read-only. Read [QSA](../QSA_CONTRACT.md), [Wave 2](develop-wave2.md), [resource contracts](develop-contracts.md) and Golden QSA_PREFILL_RESULTS.md and QSA_PREFILL_RUNBOOK.md first.

| Local source | Engine | Golden |
|---|---|---|
| Extended controls and trained capture | 57975da | 35a90fa |
| Wave 1, compact IDs and pooled scoring | 907a7b9 | 7a4a866 |
| Wave 2, cached row pointers | 8309a42 | 911a492 |
| Golden measured evidence | same | 30f2ed5 |

The architect and test-suite owner reviewed the research drivers, arithmetic, lifetimes and edge gates. Keep both supervisors, independent research assignments and a single GPU queue. Three agent slots were available alongside the lead. The supervisors also covered attention and indexer research, the architect produced the timeline tool, the selection researcher built the offline analysis and compact variants, the test owner supplied the trained captures and tiled scoring, and the lead ran the GPU and comparisons.

## Decisions

* **GO to a connected experimental layer test** with the pointer specialization and 8-query × 16-group scoring. All 160 replay medians improved. At end 65536, chunk 512 across four captures, prepared scoring + selection + attention fell from 188.28 to 16.27 ms. The control above 4096 is an extended physical reference with global probability storage. The existing supported operator ends at 4096. Neither number is complete-layer latency.
* **NO-GO** for the ID-only kernel as dispatch, for raising any production bounds, and for treating the chunk sweep as full prefill. The best 65k operator median per query was at 256, within about 2.1% of all alternatives. Equal-work connected measurements are needed.
* **Defer** Tensor Core QK/PV, dense masked tiles and selection-aware grouping. The measured 8×16 compact union density varies from .22 to .62 at 65k × 512. Adjacent page overlap overstates selected-key reuse. Grouping by anchor raised modeled density but required expensive all-pairs analysis. Reassess on connected activations. Any candidate must preserve physical V order, not just approximate the logits.
* **NO-GO** for offload comparisons, resource policy selection or release until the next gates. No offloading, KV quantization, global manager, public API, default dependencies or production code changes. Default core-release configured with draft OFF and empty Golden dir. Only the private golden_tests target and experimental binary were built here. The full default suites were not rerun.

## Research boundary

The standalone Golden CUDA harness is the only caller. It builds research/qsa_prefill/physical.cu and includes index.cuh and score.cuh in a separate TU. The controls include the original CUDA implementations to share internal helpers. Never link those TUs again with blackwell_kernels. Before integration, extract shared private device helpers into headers instead of including .cu files. Maintain the existing launchers and limits.

~~~text
Golden native Decoder -> stored attn_input, original IDs, weight ranges
  -> BF16 projections -> repeat pre-RoPE rows -> absolute preparation
  -> GPU-only original KV page table + index keys and queries
  -> score_tile -> stable selection -> per-query bitmap and rank lists
  -> 16 head blocks per query -> BF16 gated outputs -> status fence
~~~

Long inputs repeat short trained rows. They exercise absolute positions, page boundaries and trained scoring, without long hidden-state evolution. No random indexer inputs. The GPU operator test admits only its named shapes and short probes. Grid limits require segmented preparation. Indexer capacities 4..65536 in the experiment only, chunk ≤1024, queries split at 64 for attention. Stable radix merging carries the first 512 groups into the next batch before later IDs. All-score ties favor lower IDs. Last three IDs remain the incomplete tail. Do not rely on future K being absent from a physical page.

A 65536-row layer holds 128 MiB original K0,K1,V0,V1 in BF16, 4096 descriptors of 16 bytes, 8 MiB completed FP32 index keys and 1536 bytes raw tail. At T=1024, scores need 64 MiB, rotated index queries 2 MiB, IDs 8,400,896 bytes. Each prepared Q, gate and output needs 16 MiB. Add live projections and continuous state explicitly. The paired harness reserves 256 MiB physical scratch to compare the control. Compact storage is 8720 bytes per row, aligned to four bytes, including sorted uint16 IDs, rank indices and 257 offsets. Peak 558080 bytes at 64 queries, reusable on one stream. Count, separate from the ID, carries invalid-table sentinel 65535. Shared pointer storage adds 12306 array bytes per attention block before alignment. No host allocation or sync inside experimental kernels. Only benchmark-owned validated inputs may call these private helpers.

Compact selection validates all original page descriptors before marking a causal bitmap. Distinct ranks ascend by absolute token. Per-thread lists preserve position modulo 256 and increasing order for the FP32 denominator. QK uses the original warp tree and BF16 dot boundary. One global max and denominator precede BF16 probabilities and serial physical-order V accumulation, then BF16 output and sigmoid gate. Cached row pointers expire with the block and cannot outlive caller leases. The caller owns error status and all memory until completion. Verification poisons outputs, compares every score bit and output byte, and checks CPU ranking over the computed scores. No independent long score or attention oracle yet. See the Golden evidence for controls, profiler limitations and sanitizer scope.

## Next session, in dependency order

1. **Finish Stages 1–2.** Build a private connected layer runner with long, varied real prompts and position-specific earlier-layer outputs. Preserve the 384-position public candidate, four-position NumPy diagnostic, 4096 native geometry, existing batch 2–8 and explicit decode behavior. Use the existing Golden selectors and synthetic Engine fixtures. Confirm independent score and gated attention arithmetic at sparse eviction, aligned and ragged splits, 65535/65536, stale status and invalid descriptors. Compare equal-work wall time for QKV, index projections and pooling, append, metadata, attention, O, recurrence, HC and experts. Admission must account for the existing 8 MiB decoder scratch limit. Do not infer enlarged decoder capacity from the operator allocation. Review a fallback and dispatch before integrating any winner. Recheck strong timing differences with alternating order.
2. **Stage 3 after resident baseline.** Keep paging independent of expert and PLE placement. Compare resident, synchronous, bounded asynchronous and layer/selection-aware transfer schedules in Golden. The current reader validates the full table. Define a checked sparse table contract before omitting unselected pages. Union pages across a query tile, version-pin immutable originals and staging through DMA and last compute reader, record events and drain failed work before recycle. Measure H2D/D2H, PCIe contention, redundant pages, exposed latency, overlap, GPU gaps, workspace peaks and equal-work throughput. Never infer transfer benefit from logical token overlap.
3. **Stage 4 when constrained.** Accept external device, pinned, pageable and in-flight budgets. Publish checked requirements, current reservations, high water, reclaimable versus protected bytes, active readers, event lifetime, per-tier traffic and failure telemetry. Test layer, access, selection and chunk policies under matched limits. Reject one-byte deficits before mutation. Preserve old committed bindings on failed allocation, transfer, cancellation or status checks. Drain pending work, discard stale generations and retry without publishing partial suffixes. No process-wide resource manager.
4. **Full model.** Retest draft OFF and private builds, lifecycle, generation, retrieval, continued prefill, reset, ragged prompts, memory pressure and cancellation. Measure prefill throughput, TTFT, complete layer costs and process/device peaks separately from quality. Keep inherited 21 native failures, NumPy router divergence, 5/7 tasks, dialogue capitalization, fenced JSON and the prior INT8 p16 discrepancy visible. No thresholds changed. Do not pursue new KV quantization.
