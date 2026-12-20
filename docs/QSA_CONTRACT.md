# Historical private Qwen4 QSA contract

For the integrated wide decoder, current limits and exact rank rules use the [maintained Qwen4 guide](qwen4/README.md). The following constraints describe the original short-context design.

Design record for Engine 7af909c and Golden fa72da4, codex/q4-qsa-kv.
Capabilities below are design limits. A checkpoint needs separate evidence for
each implemented path. Public generation stays guarded. Keep the 384-position
candidate and the four-position NumPy diagnostic unchanged. Default builds
and fixtures must not acquire, inspect or require model weights.

## Dependencies and ownership

An arrow points to a dependency. Execution borrows storage through views.

~~~text
Generation -> DecoderSession.run_prompt / explicit decode
  -> DecoderState.run (tile transaction) -> live/pending recurrence, PLE, n-grams
  -> forward_one / full -> QK prep + launch_indexer -> ordered selection
                        -> append original KV -> shared page services
                        -> attention dispatch -> selected QSA -> KV readers
GQA caller -> attention dispatch -> existing GQA kernels + native block tables
KV staging + compression publication -> page services + transfer events
codec -> typed payloads only
~~~

Dispatch is a host decision at admission using phase, geometry, layout and
precision. Keep specialized calls and reject unsupported combinations.
Do not pass through a new virtual manager, infer phase from row count or
let storage choose attention masks. There is no new supported public API.

| Owner | Exclusive implementation surface | Responsibility |
|---|---|---|
| Shared storage | src/core/kv_pages.h, kv_transfer.h if needed, src/kernels/kv_view.cuh | Checked byte pools, page versions, leases, COW, bounded staging, publication and telemetry |
| Indexer | src/kernels/q4_indexer.cu and .cuh | Keep launch_indexer, launch_native_qk and legacy reference callable. Change only with evidence |
| QSA | src/kernels/q4_paged_attention.cu and .cuh | BF16 append and selected attention on borrowed pages |
| INT8 | src/kernels/kv_int8.cu and .cuh | Encode completed pages, inline reconstruction and status |
| Mixed | Same paged attention files **after** QSA handover | Specialize decode reads while sharing QSA normalization |
| GQA | src/core/gqa_contract.h if needed | Validate existing native layouts and launch limits. Preserve legacy kernels and manager ABI |
| Chunked prefill | src/core/q4_state.h, q4_session.h, q4_forward.h, q4_generation.h and private q4 cache adapter | Session wiring, phase selection, transaction, replay and recurrence |
| Lead and test owner | Build lists, tests, Golden, protocols, handoff | Serial registration, fixtures, baselines, independent evidence |

## Internal boundaries

* Session owns a single page service and preallocated scratch. One host writer
  and one tile in flight. Separate sessions never share mutable decoder state.
  Keep ordered, NumPy and legacy BF16 controls available. Opt-in paged QSA
  is native BF16 only. No FP32 KV shadow in that path.
* Storage accepts checked geometry, capacities and budgets for device,
  pinned host, pageable host and in-flight work. The control operations are
  reserve, retain/release, acquire a read lease, obtain a private append
  target, stage, publish, cancel and drain. Use opaque byte counts and
  checked addition, multiplication and rounding before allocation. Include
  metadata, staging, page rounding, scratch, events and concurrent copies
  in accounting. Count high water marks, H2D/D2H and compression separately.
  Preserve expert and PLE headroom. Exhaustion leaves the old prefix readable.
* Logical key is sequence epoch, layer and logical page number. A binding
  names a version and valid row count. Residency and encoding are independent
  of that key. Physical slots have generation checks against stale release,
  transfer and publication. Recycle only after the last owner, reader and
  in-flight operation releases its reference. Readers pin one immutable
  version. Concurrent reads must be safe. Copy only the live prefix when
  appending to a shared tail. A unique tail may append beyond the visible
  length without exposing the suffix. Reset invalidates earlier tickets.
* Residency owns staging buffers and events. RAM originals are losslessly
  staged into bounded device storage and leased through consumption. Do not
  issue device reads of pageable addresses. Use direct resident views where
  available. Budget enough staging for the admitted operation or reject
  before mutation. Keep the source valid until successful publication.
  Compression writes a separate slot for a sealed full page, never the
  original or a mutable tail. Bound outstanding jobs, check codec status
  and source version before publication, discard stale results. A failed
  job cannot expose partial data or evict the original.
* K/V append stores prepared K and projected V after native rounding.
  One logical QSA row contains contiguous K0, K1, V0, V1 vectors of 256
  BF16 values each (2048 bytes). A read view supplies an aligned device
  payload, valid rows and an explicit format per logical page. The adapter
  validates layout, provenance, coverage through start + tokens, capacity
  and readiness before dispatch. It supplies device descriptors in logical
  order. Resolve absolute t by quotient and remainder with page_rows.
  Prefill requires original BF16 even for a resumed one-row prompt.
  Reconstructed BF16 is ineligible. Decode chooses one representation per
  page, leaving the original available for future prompts.
* Paged QSA takes start, tokens, capacity, page_rows, page table, prepared
  Q, selected IDs, gate, output, phase and caller stream. Follow MixView
  conventions for exact disjoint device spans (T x 4096 for Q, gate and
  output, T x 2051 for IDs). No kernel allocation, synchronization of the
  host or management of leases. Launch success means enqueue only.
* Indexer inputs stay independent of KV formats. Keep projected T x 640,
  four normalized and rotated 128-wide queries, floor(C/4) completed
  128-wide keys and three raw tail rows. Mean-pool four raw keys before
  unit-offset RMSNorm (epsilon 1e-6) and rotate the first 64 channels using
  theta 1e7 at group start or absolute query position. Preserve native
  rounding. Accumulate FP32 dot products, sum four positive parts and scale
  by 1/sqrt(128). Causal visibility at length n is floor(n/4) groups.
  Sort by descending score with lower group first on Engine ties. Expand
  the first min(512,floor(n/4)) groups in ascending within-group order.
  Fill unused entries with -1 and place n mod 4 tail IDs at offsets 2048
  through 2050. This tie convention is local unless independently established
  upstream. First eviction is at n=2052 (513 complete groups). Never round
  capacity up into visible rows. Internal capacity remains 4 through 4096.
* QSA alone interprets selected IDs. Mask negative, future and repeated
  positions, traverse unique visible positions in physical token order.
  Query h uses KV head floor(h/8), h in [0,16). Preserve native_attend
  operation order, BF16 dot boundary then 1/16 scaling, one global FP32
  max and denominator, BF16 probabilities before V accumulation, BF16
  output and sigmoid gate boundaries. Independent page softmaxes are
  invalid. A plain FP32 online numerator also loses the probability cast.
* INT8 rows contain 1024 signed codes in the same vector order then four
  aligned FP32 scales (1040 bytes). For each vector use RN FP32 division
  max(abs(x))/127, or scale 1 and all zero codes for a zero vector.
  Divide in RN FP32, round nearest even and clamp to [-127,127]. Decode
  with RN FP32 multiplication followed by RNE BF16. Reject nonfinite input,
  nonpositive scale and nonfinite reconstruction before publication.
  Preserve gradual underflow or explicitly reject unsupported subnormal
  cases before fast-math can flush them. Compare codes, scales and decoded
  BF16 bits to an independent reference. Check mixed outputs against the
  same native kernel on independently reconstructed KV. Report approximation
  against original BF16 separately. Retaining both payloads costs 3088 bytes
  per token per full layer before page overhead. No total memory saving is
  implied.

## Transaction and stream order

Keep the existing legacy compute stream, PLE producer and expert joins.
For cross-stream transfers record producer completion, wait on the consumer
stream, then record last use before recycling the slot, descriptor table or
host staging. Same-stream ordering suffices within a stream. No device-wide
fence or per-page host wait in the compute path. Drain all affected streams
on cancellation, exception, reset and teardown. A failed drain invalidates
the session and forbids recycling unconfirmed buffers.

DecoderState.run retains the single commit point after the tile succeeds.
All ten full layers, completed index keys, raw tails, thirty recurrent and
convolution states, PLE phase and both n-gram IDs share that cursor. Keep
the live/pending swap and append-only visibility fence. Earlier rows in
the same tile are visible causally. Failed rows and future groups are not.
Preflight any fallible publication before committing. A cancelled tile
cannot advance the cursor. A failed multi-tile request restores the earlier
committed request by replay or fails closed. For lossy decode, retain phase
and deterministic page eligibility on replay. Replaying all rows as
original-only prompt can silently change recurrent state. Continuation
uses the original K/V actually produced at each step. It cannot infer the
counterfactual trajectory of a different decode mode.

## Capabilities and integration order

| Path | Phase | Layout and limit | Precision |
|---|---|---|---|
| Legacy Q4 controls | Prompt and decode | Contiguous single sequence | FP32 storage, ordered or native rounding. NumPy diagnostic through 4 |
| Paged QSA | Prompt tiles up to 64 rows, cached decode | 16/2 x 256, GPU or staged RAM, absolute positions | Original BF16 |
| Mixed QSA | Explicit cached decode only | Same selection and layout addressing | Completed INT8 pages and original BF16 remainder |
| Existing paged flash GQA | Causal prefill and decode | Separate head-major K,V pools, block table, 16-row pages, D multiple of 16 through 128, integral Q/KV ratio | BF16 only |
| Existing contiguous GQA | Existing entry points only | Preserve native layout and shape checks | Existing precision |

1. Freeze independent source review, numerical and behavioral criteria,
   clean baseline evidence and architecture before implementation.
2. Implement page services, validate the existing indexer and GQA contracts
   and implement scalar codec against the approved view.
3. Verify original-only QSA, then mixed decode. Exercise real weights and
   sparse lengths separately from synthetic tests.
4. Bind the private session, run chunk, rollback, continuation and full-model
   regressions. Measure performance and quality independently. Review each
   subsystem before its checkpoint and audit both repositories together.

## Decision log and change control

| Decision | Basis |
|---|---|
| A1 Retain separate GQA and QSA launchers | The existing paged flash head width and pool layout cannot represent QSA |
| A2 Preserve launch_indexer and native_attend as controls | Existing Golden scripts/q4_semantics.py covers ragged 3 through 2055 with real projections. It does not certify new BF16 page reads |
| A3 Use token-major QSA payloads, independent index planes and versioned leases | Keep one authoritative original and permit bounded alternate representations |
| A4 Keep phase explicit and preserve native probability rounding | A one-token prompt and a decode may have different admissible representations |

Before changing a shared contract send the architect its limitation, proposed
change, affected subsystems, memory or latency impact, compatibility impact
and test changes. Record the decision here, notify all affected owners and
the test owner, then implement only approved changes. Review in progress and
again before checkpoint. Baseline failures remain failures under the original
thresholds. Reject unmeasured release, quality and long-context claims.

## Independent architecture source check

Inspected Golden's isolated Transformers 5.27.0 distribution. The SHA256 of
transformers/models/qwen4_moe/modeling_qwen4_moe.py is
6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce.
Lines 1105–1114 and 1217–1246 select complete groups via default topk,
expand and pad the budget, then append the unpooled tail. Equal-score
ordering is not guaranteed by this call. Lines 1325–1362 perform FP32 mean,
cast, normalization, group-start RoPE and FP32 group scoring. Lines
1386–1428 and 1457–1491 show grouped KV repetition, head scaling, eager
FP32 softmax and the query-dtype probability cast before the output gate.
masking_utils.py uses boolean scatter for selection membership. This review
covers one unpadded text sequence. It does not assert arbitrary tied topk
identity, packed sequences, multimodal rotation or parity with every
upstream attention provider.

## A5. Frozen private C++ boundary for parallel work

The declarations below fix names, field order and ownership. Each owner
writes only the named header and its implementation. Use the existing
q4_mix.cuh MixView for QSA. The generic page header has no Qwen dependency.

~~~cpp
// src/kernels/kv_view.cuh (shared storage)
namespace blackwell::kv {
enum class Format : unsigned { bf16, int8, reconstructed };
enum class Phase : unsigned { prefill, decode };
struct PageView {
    const void* data;
    int rows;
    Format format;
};
}

// src/kernels/kv_int8.cuh (INT8)
namespace blackwell::kv {
struct Int8Row {
    signed char codes[1024];
    float scales[4];
};
static_assert(sizeof(Int8Row) == 1040);
[[nodiscard]] cudaError_t launch_pack_int8(const __nv_bfloat16* original,
    Int8Row* packed, int rows, int* invalid, cudaStream_t stream) noexcept;
#ifdef __CUDACC__
__device__ inline float read_int8(const Int8Row& row, int element) noexcept;
#endif
}

// src/kernels/q4_paged_attention.cuh (QSA then mixed)
namespace blackwell::qwen4 {
struct PagedAttention {
    int start, tokens, capacity, page_rows;
    MixView<const kv::PageView> pages;
    MixView<const float> q;
    MixView<const int> ids;
    MixView<const float> gate;
    MixView<float> output;
    kv::Phase phase;
    MixView<int> invalid;
};
[[nodiscard]] cudaError_t launch_append_bf16(MixView<const float> k,
    MixView<const float> v, MixView<__nv_bfloat16> row, cudaStream_t stream) noexcept;
[[nodiscard]] cudaError_t launch_paged_attention(PagedAttention op,
    cudaStream_t stream) noexcept;
}
~~~

* Pack accepts a separate aligned destination of rows records and rows x
  1024 original BF16 values. This first format is explicitly four vectors
  of width 256. The device reader returns the BF16-rounded value as float
  for element 0 through 1023. A compression ticket owns one invalid word.
  Pack initializes it to zero on stream and sets it to one for bad data.
  Check before publishing. Append takes 512 K and 512 V floats and writes
  exactly one 1024-element BF16 row to a leased append target.
* Page table count is ceil((start + tokens) / page_rows). Require positive
  page_rows, coverage of visible positions, at most page_rows valid rows per
  page and a complete INT8 page. The caller owns descriptor allocation and
  bounds. Only original bf16 and, on decode, verified int8 are readable.
  The reconstructed tag is a negative control. Decode takes exactly one
  row. In the BF16-only checkpoint reject all INT8 descriptors.
* PagedAttention.invalid is one device int initialized to zero **by the
  caller once per tile**. Invalid descriptors (null, misaligned, bad
  extent or format, compressed prefill) must cause a sticky atomic set to
  one without reading the invalid payload. Check coverage uniformly before
  reads. The host adapter rejects known invalid tables before enqueue.
  Validate all direct extents, pointers, alignment, disjointness and phase
  on host. Invalid direct parameters return cudaErrorInvalidValue. Treat
  provisional outputs as unusable after any error. All spans, page leases
  and status words live until their last use completes.

### Bounded execution plan

Use the legacy stream to append into a private active device page. On
sealing, enqueue only dirty rows to pinned backing when using RAM. Do not
copy immutable history back on subsequent tokens. An incomplete tail may
stay device-resident until sealed. A bounded staging area for one layer
can be reused in stream order to bring older RAM pages to the device.
Charge staging against the device budget even if the same slot serves
many layers. Use a resident page directly. Keep each descriptor upload
source immutable through DMA, e.g. a preallocated pinned tile of descriptors.
For compression use a fixed number of tickets. Reserve a new output and
lease the sealed source, wait for the producer, pack, then copy status to
pinned memory. Join completion at tile publication and expose eligible
pages only at a deterministic boundary. If the bound would be exceeded,
preflight the request or schedule bounded batches with ordered slot reuse.
A completion event alone does not publish an invalid or cancelled result.
Copy sticky status to pinned memory before the existing tile stream fence.
Check status and finalize pages before cursor publication. No extra
host synchronization per row or per page is needed.

### Freeze approval

Independent reviewer and architect approved the single-sequence private design.
The lead accepted A1–A5 after the fresh three-policy BF16 baseline and 101/101
weight-free controls. See Golden QSA_TESTS.md for the separate failed gates.

## A6. Page service and initial implementation review

Approved the shared storage owner's internal PageStore API in
src/core/kv_pages.h. Geometry carries layers, capacity, page_rows,
row_bytes, packed_row_bytes, tile_rows and RAM backing. Construct with
checked Budget and one stream. One writer encloses begin(start, rows),
append(layer, absolute_position), describe(layer, end_exclusive,
allow_packed, host_table), seal(pack), stream completion and commit in
one exception boundary. On any failure, including a partial begin, call
cancel and check drain status. Reset invalidates bindings. External readers
lease immutable committed extents until their last consumer completes.
The storage permission allow_packed comes from the caller's phase.
Reusing one layer of GPU staging serializes H2D with that stream's compute.
A RAM history may be staged again on each visit. Profile these costs.

Independent source review approved the initial PageStore, paged BF16
kernel and INT8 packing design for tests. Keep codec scale arithmetic
gradual even when the scale is subnormal and reconstruction is normal.
Keep native attention fast-math settings for parity, isolating the
reader's RN scale multiplication from flushing. Device tests, integration,
mixed reading and performance remain separate gates.

## A7. Combined review and measured performance change

Approved private DecoderSession KvMode selection, explicit phase tagging
in Generation replay, 16-row QsaCache adapter and transactional state
integration. Session owns the storage lifetime through DecoderState.
The shared store handles page identity, bytes, transfers and publication.
The adapter supplies QSA layout, admission and phase. The decoder keeps
its index and recurrent planes. The payload replaces the two dense float
planes. One tile admits up to 64 rows. Full-model work within a tile still
runs one decoder row at a time. This is not a batched full-model speedup.
Legacy GQA and indexer code remain independent controls. GQA compatibility
is limited to its existing managers and layouts.

Approved separate BF16 and mixed reader paths within specialized selected
attention, including the codec-local scale multiply with gradual underflow.
Prefill rejects reconstructed and packed views. Both paths use the same
mask, reduction order and probability casts. Original pages outlive their
derived representations for continuation. The Golden harness isolates
mode-specific captures and preserves native failures. Its FP32 projection
probe checks real selected IDs. Timings alone cannot validate a mixed
sparse run. A four-row prefix cannot exercise restore after a compressed
read. Certification requires separate tests for those cases.

The lead reported roughly 689 us paged versus 145 us contiguous at 2055.
Approved moving V descriptor and format dispatch outside the inner token
loop to reduce repeat work without changing absolute token order or
allocating scratch. Approved the private qwen4 function
paged_active_blocks(kv::Phase, int*) returning cudaError_t, noexcept, for
Golden's explicit performance probe. Use the actual specialization's
256-thread block and zero dynamic shared bytes. Reject invalid phase or
null destination. This query gives theoretical active blocks per SM, not
achieved occupancy. Require renewed parity, failure cases and timings
before any claim of improvement. Keep profiler and traffic reports
separate. Count packed-page status D2H along with payload and attention
status transfers.

## A8. Final independent Wave 3 architecture review

Source review covers the combined private changes against Engine 7af909c
and Golden fa72da4, including the A7 follow-up. The lead reported 109/109
Engine checks and both Golden indexer modes passing 13 probes with mixed
verification at 2055. These decisions address implementation boundaries
and test design. Runtime results and release decisions remain separate.

| Subsystem | Architecture decision | Evidence and scope |
|---|---|---|
| Common contract and dispatch | APPROVE | Borrowed descriptors, explicit phase and host admission. Specialized launches remain separate. No per-page virtual calls |
| Storage and lifecycle | APPROVE | Single page owner, checked arenas, versioned physical slots, lease retention, tail COW, transactional publication and cancellation |
| Residency and telemetry | APPROVE | Pinned sealed originals, bounded staging and same-stream ordering. Status D2H now includes one int per packed page. The lifecycle test counts successful and failed tickets |
| GQA compatibility | APPROVE | Unchanged paged flash and gated full-attention kernels and managers. Their existing layouts and limits remain explicit. No claim of GQA consuming QSA descriptors |
| Indexer | APPROVE | Independent raw tail and completed keys. Golden compares both projection modes at 1, 3, 4, 5 and 2047 through 2055, with fresh versus ragged native replay |
| Dedicated QSA and BF16 | APPROVE | Unique causal membership, grouped head mapping, one FP32 denominator, native BF16 casts and original-only prefill |
| INT8 codec | APPROVE | Separate completed-page output, independent scales, RN reconstruction, checked publication and original retention |
| Mixed decode | APPROVE | Page-major V loop advances by visible rows, skips zero weights and keeps absolute order and one accumulator. Golden independently reconstructs 2048 sealed rows and retains seven original rows at 2055 |
| Chunked prefill, recurrence and generation replay | APPROVE | Single tile commit and explicit decode phase. Engine checks original continuation after mixed reads in four modes. Golden sealed_recovery injects failure after committed decode and compares retry with a clean phase-matched trajectory |
| Performance instrumentation | APPROVE | Phase-specific occupancy query, null and unknown-phase checks, correct 256-thread launch geometry and no invocation in the hot path |
| Golden separation | APPROVE | Isolated mode captures, distinct timing and correctness probes, preserved controls and matched replay comparison |

No remaining architectural blocker for the private checkpoint. The page
service still stages RAM on the compute stream and allocates an alternate
device payload in INT8 modes. It does not establish overlap or net memory
savings. The decoder still executes rows serially within a tile. The
occupancy query gives a theoretical bound. Performance, native numerical
parity, quality and public rollout require their own gates. Keep public
generation guarded.

## Development consolidation

The [source audit and dependency graph](handoffs/develop-audit.md)
and [regression procedure](handoffs/develop-verification.md) govern
development admission. The production tree retains the existing legacy
defaults and public guards. PageStore supports concurrent lease acquisition.
Access position and Traffic counters on the owning thread. Observing these
fields concurrently with a writer requires a new synchronization contract.
The existing Qwen3.5 manager retains its native layout. Demand migration,
separate QSA indexing and explicit prefill/decode phase remain mandatory.
No experimental prefetch or alternate public model path was introduced.

## A9. Layer-major development option

The [Wave 2 candidate](handoffs/develop-wave2.md) adds explicit GPU batched prefill on develop. A tile has 2–8 rows in this mode, with single-row tails. The scalar and grouped paths both enter one state transaction per tile. The QSA backend still visits each absolute position in order. Only consecutive original reads on the same layer and stream can reuse the staged sealed prefix. Another layer, a packed description, cancellation or tile retirement invalidates this reuse. Admission includes descriptors, status, retained versions and staging. Check completion before status consumption. No change to layout, probability rounding, decode eligibility, causal selection, or the 384-position session cap.
