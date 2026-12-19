# Wave 3 connected BF16 QSA handoff

The isolated checkouts are BW-QSA-Prefill and BW-Golden-QSA-Prefill on codex/qsa-prefill-optimization. Start points 87856d5 and 30f2ed5. Continue from the local branch tips. No remote changes. Follow the [original QSA contract](../QSA_CONTRACT.md), [Wave 2 interface decisions](develop-contracts.md), [operator handoff](qsa-prefill-optimization.md) and paired Golden WAVE3_RESULTS.md, WAVE3_RUNBOOK.md and linked reports.

## Checkpoints

| Engine | Purpose |
|---|---|
| fd03234 | Private connected runtime, shape checks, native projections and row-wise controls, NVTX and synthetic validation |
| 47f391d | Independent operator comparisons including SIMT, WMMA, transposed MMA and cross-token staging |
| 6ca6b57 | Connected eight-head SIMT ablation with the same tiled scorer and state transaction |

The matching Golden commits include c8d3c7b for captures, 63f4b48 for operator comparisons, d21ff50 and 3eced02 for lifecycle and timing, and 25a86b4 for connected dependency analysis. The trace and first genuine masks were collected before integrating intra-head reuse. Their symbols, arguments and timing limits are in Golden.

## Private architecture

Use core-release with both BLACKWELL_Q4_DRAFTS and BLACKWELL_QSA_RESEARCH explicitly enabled, plus the paired Golden path. The default has neither feature. The normal public generation limit is unchanged at 384. Keep the four-position diagnostic and the normal 4096 operator checks. The option only exposes internal constructors and launchers for research. Normal is still the default even in a research build. Only explicitly named variants may use larger contexts. No additional CLI or factory path.

~~~text
Golden plan, request and placement
  -> DecoderSession.run_prompt, outer chunk split to <=8 real decoder rows
    -> pending DecoderState, original GPU BF16 page transaction, PLE reader
    -> 40 layers with true HC, GDN recurrence, router and MoE
       -> 10 full-attention layers
          normal       per-row QKV, index, physical paged attention, O
          physical     batched projections and group_scores, serial extended attention
          pointer      batched projections, tiled score, compact attention per Q head
          intra_heads  same tiled score and compact metadata, one block per KV head
    -> final HC and logits per row, stream/status fence, commit
  -> finite final logits and CPU greedy selection
~~~

Every grouped path uses the original native warp GEMV and the same 8 MiB shared session scratch. Pooling, normalization and rotation are shared through prepare_indexer. No extra attention stage changes shared paging. The cache appends each prepared K and V in original BF16 and uploads a complete descriptor table through the tile end. Query-specific causal masks restrict visible reads. All ten layer views stay borrowed until their consumer completes. The owner checks the status and commits or cancels pending recurrence, history and page bindings. Default single-row decode remains explicit. Never switch precision by selecting a different phase.

One page contains sixteen 2048-byte rows. At 65536 the payload is 128 MiB per full layer. Original keys and values stay on device. Index keys add 8 MiB per full layer. Reserve descriptors, live and pending state, page rounding, staging, status, expert slots, and headroom separately. At most eight query rows use 69760 bytes for compact ranks. Serial physical scratch needs 4194304 bytes at the ceiling. Both fit the remaining session workspace. Stage-specific operators with wider alignment use independent cudaMalloc allocations in Golden. Do not cast an arbitrary four-byte-aligned decoder scratch suffix to a 32-byte-aligned tensor workspace.

## Review and decisions

- **Keep pointer as the internal connected reference.** No production dispatch. It amortizes projection launches and descriptor uploads in addition to attention. Do not credit the full wall-time change to attention alone.
- **Keep intra_heads for wider operator research only.** It is exact over the measured masks and won 64-row operator comparisons. A real eight-row tile launches 16 CTAs against 128 for pointer. The isolated eight-query control reversed the ranking. The connected results provide no consistent incentive to switch. Adjacent pairs were exact and slower still.
- **Reject Tensor Core paths for integration.** Only research/qsa_prefill/wave3.cu and the external comparison TU include these variants. The transposed candidate uses the exact user-specified m16n8k16 BF16 instruction, the sole explicit assembly exception. Transposed KQ and VP block layouts avoid a materialized transpose and padding of the eight query heads. A 16-position reduction tail predicates invalid loads. QK and PV separately change the FP32 trees. One global softmax and correct BF16 probability rounding do not repair that change. Even an unchanged selected set is insufficient if group ranks differ. Keep the stable selector.
- **Preserve the arithmetic gates.** Reversed original pages and a scalar FP64 comparison, tied and future group scores, short generation, connected prefill, failed publication, retry and explicit decode followed by prompt are distinct checks. No change to the inherited BF16, router, dialogue, JSON or prior INT8 gates. No KV codec work.

## Wave closure

Golden dc5733b contains the [paired report](../../../BW-Golden-QSA-Prefill/WAVE3_RESULTS.md), timed evidence at 38f083f and the frozen quality comparison at 8609aa8. Use the paired runbook for serial GPU ownership. No follow-up E2E run above 4096 is planned. The 512-slot document experiment was interrupted for performance after saving its 8192 and 16384 probes. Longer comparisons are deferred. The preserved periodic 65536 operator replay cannot predict connected document locality.

All 27 timed jobs match final logits within each prompt. The 4096 code control used one fixed-order trial per path with 1024 expert slots and depth one. Normal, pointer and intra produced 14.654, 15.417 and 15.323 tokens/s with TTFT 279.523, 265.679 and 267.315 s respectively. The 128-token Systems replay found 4.55 s without GPU activity in 8.23 s on pointer. Its fixed-release graph saved only 3.296 ms when removing score and attention GPU durations. Recheck that attribution on comparable windows before generalizing.

The targeted synthetic suite passed 11 tests. The 21-row lifecycle covered all ten QSA layers. Normal and pointer matched 283 logit rows over the frozen generation cases, including decoded tokens and EOS. Exact answers remained 5/7 with shared failures on dialogue and JSON. Keep the failing grade. Memcheck and synccheck passed 128-query replay. Racecheck passed only the focused three-query replay after the broad attempt was interrupted. Full upstream parity and long retrieval are open.

## Next session — single-session layer-wise prefill and MoE

**First question.** Can a wider contiguous prompt tile raise the number of real rows per routed expert and reduce migrations per token while retaining exact single-session behavior? Current run_prompt splits a 512-token call into 64 independent eight-row transactions. Every tile revisits all 40 layers. Each grouped layer scans up to 256 experts, dispatches at most eight distinct records at a time and uses a uint8_t membership mask. On 4096 code tokens there were 20,480 visits, 802,190 record demands and 560,608 misses. The mean expert saw only 1.634 rows. The populated pointer pool moved 1.984 TB. The slot last-use event, victim download, upload and terminal join define ownership.

1. Start from the grouped pointer control. Keep the existing specialized one-token decode and small-batch paths. Study one request with many contiguous prompt rows at a time through each layer. Do not mix independent sessions to manufacture batch size. Separate scheduler chunk, actual live layer width, QSA query tile, unique records per migration batch and the per-expert distribution of M.
2. Review src/core/q4_session.h and q4_forward.h before changing limits. Increasing the scheduler chunk alone leaves the eight-row cap intact. Budget live hidden rows, PLE reader tiles, recurrence, projections, expert gathers, ordered scatter, logits, scratch and pending state before admission. Preserve PLE n-gram order and sequential Gated DeltaNet state, per-row hyper-connections, original BF16 K/V, causal group completion and raw tails, stable ranks and one global softmax. Keep paging independent of QSA.
3. Review q4_offload.h and moe_storage.cpp together. The mask width, queue limit and row-use accounting currently intersect. Represent wider membership independently of transfer depth. Validate full routes before any subset dispatch. Preserve score rounding, original ranks, ascending expert reduction order and exact per-row scatter. Keep active slot leases through consumption. Do not skip required exclusive victim saves. Measure grouped demand, useful rows per expert, submission count, exposed waits and actual transfer bytes before considering policy changes.
4. Isolate scheduling, expert grouping and attention dispatch changes with separate ablations. First use the same archived prompts through 4096, GPU experts, 1024 slots, async depth one, protection and matched initial pool states. Compare complete equal lengths with randomized repeats and cold/warm splits. Bound Systems windows, capture CPU waits and correlate GPU releases. Keep the wide SIMT experiment separate until exact inputs at the real launch width demonstrate a repeatable gain.
5. Verify cancellation before and after layer transitions and migration, allocation failure, page and state rollback, retry, ragged prompts, decode then prefill and full logits against the existing control. Keep draft-off weight-free verification and checkpoint-independent tests in Engine. Keep model-dependent differential, generation and timing jobs in Golden. No change to production admission, public paths or numerical gates. No global manager, KV offload, eviction or quantization. No pushes or merges.
