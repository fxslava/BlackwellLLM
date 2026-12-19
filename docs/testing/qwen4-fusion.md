# Q4 private decoder contracts and fusion plan

Design freeze for text operators, engine baseline 4148371, Golden 7d6d85b,
[export 00b1f612](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22).
Use its text_config and [validated headers](qwen4-metadata.md), including dimensions
that differ from library defaults. Sources reviewed without executing downloaded code:

- [Transformers v5.27.0 model](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
  and [shard concatenation](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/conversion_mapping.py).
  Also checked the HC and indexer paths against the main model source snapshot
  SHA-256 9ff17dd92320b081b148e2352faa71d75ced1ae7f091bd5929bbba84869bc947.
- [ModelOpt NVFP4QTensor](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/quantization/qtensor/nvfp4_tensor.py),
  SHA-256 471ccaba79b27b9df0dc52b65a98430657d4e69e9cec7487470ff80edd4f846c.
  This identifies a reference algorithm. The export reports producer version 0.0.0.
  Its exact calibration and serving kernels are unknown.

This is a dependency and storage contract. Each arrow requires independent Golden
verification before fusion. The design authorizes neither a loader nor generation.
See the [acceptance matrix](qwen4-test-matrix.md) for coverage.

## Common boundary

One unpadded contiguous text sequence. No packed batches, vision, MTP or logits.
T positive rows starting at committed position p, p+T within allocated context C.
H=2048, D=4H=8192, R=256, I=512. All arrays dense row major with last
stride 1 and preceding strides the product of trailing dimensions in elements.
Project X by W via X Wᵀ with W[out,in], no bias. BF16 weights unless specified.
FP32 activations, sums, state, dots and outputs in the private verification mode.
No TF32. Retain the existing higher precision norm sum where used.
RMS(x,w) = x / sqrt(mean(x²)+1e-6) × (1+float(w)), over each indicated
last dimension. Offset zero in old HC smoke checks does not test this equation.

Reference the source with BF16 parameters promoted to FP32 for this mode.
Record native BF16 separately. In native mode RMS returns input dtype after
scaling, linear outputs round to model dtype, router softmax is FP32 before
casting selected weights, pooled index keys round before normalization and
GDN recurrence stays FP32. Preserve every cast in any BF16 comparison.
Do not infer native parity from the FP32 mode.

Natural scalar alignment and exact extents, checked products and half-open
ranges before use. Reject null views, partial overlap and disjointness violations.
Default to disjoint writes. Existing in-place norm and rotary views permit
exact alias only. Explicit state updates own distinct state regions per layer.
New launchers enqueue on the caller's stream, with no allocation or host fence.
Caller keeps views live and immutable except declared outputs through completion.
Reject bad host geometry before launch. Device-reported failure invalidates
dependent outputs and pending state. Inspect status after completion before use.
The current GEMM specifically promises untouched Y on invalid block scales.
Keep reductions repeatable across tilings. Test chunk vs row bitwise within one
algorithm and compare against an independent numerical oracle separately.

## Dependency graph

~~~text
IDs -> embedding [T,H] -> repeat as [T,4,H] -> X
IDs + previous two -> hashes -> rows -> PLE K,V ─┐
X ---------------------------> PLE query --------┴-> PLE residual (layer 1 only)
  -> A = attention HC read -> linear (layers 4i+0,1,2) OR full (4i+3)
  -> attention HC join with preserved input and A.injection
  -> B = MLP HC read -> router -> resident records -> routed SwiGLU + weighted sum ─┐
                     └-> shared SwiGLU + scalar sigmoid gate ---------------------┴-> add
  -> MLP HC join with preserved input and B.injection -> next X
after 40 layers -> final HC read without injection -> [T,H]
~~~

Each HC read uses its own weights. Z=RMS(X,w) with w[D] viewed as four
independent H-wide groups. Flatten Z to [T,D] for both branches.
L=SiLU(project(Z,down[R,D])/4), U=project(L,up[D,R]).
The block input is mean over streams 0..3 of sigmoid(U) × Z, elementwise
before reduction. J=2 sigmoid(project(Z,inject[4,D])/4) can run alongside L.
Join Y[t,s,h]=X[t,s,h]+J[t,s] × block[t,h]. Keep raw X and J until join,
Z until both consumers finish, L until up, U until reduction. The final
hyper_connection_mixer has no J, join or extra norm. A static 4×4 matrix
cannot implement these data-dependent weights.

### PLE at layer 1 (one-based ID 2)

For current ID and two predecessors, newest first, fill missing history
with text EOS 248044. An EOS is hashed with preceding context, then the
next token sees two EOS predecessors. ID 248046 is distinct. Read the
trained I64 multiplier[3], size[16] and offset[16] tables. Check IDs in
[0,248320), positive divisors, nonnegative ranges and products fitting
signed 64-bit before xor. For head j xor the first 2 (j<8) or 3 products
ID[i] × multiplier[i], take remainder by size[j], add offset[j]. Reject
padding or invalid extents. Divide global row by 1250028 for numeric
shard index and use remainder for local row. Concatenation is on axis 0.
Use NgramReader with validated physical offsets and a stable file handle.
Gather 16 × 128 E4M3FN bytes per token in head order. Decode with one
shared FP32 scalar multiplier into E[T,H]. Verify this scale direction
against a trusted FP8 embedding reference before claiming trained parity.

K=group RMS(project(E,[D,H])), V=project(E,[H,H]), Q=group RMS(X), groups H.
Free E after both projections. For each stream d=dot(Q,K)/sqrt(H),
a=sign(d) sqrt(max(abs(d),1e-6)), G=sigmoid(a) × V. Retain G while
group RMS(G) feeds depthwise causal width 4, dilation 3, taps oldest
to current with zero initial history. Keep nine normalized D-wide rows.
Return X + (G + SiLU(conv)). The hash reset alone never resets conv or KV.

### Linear attention

From A project QKV[T,8192], Z[T,4096], a,b each [T,32]. Depthwise causal
width 4 on QKV with three previous raw rows, then SiLU, split Q,K each
[T,16,128], V[T,32,128]. Normalize Q,K by sqrt(sum of squares+1e-6),
scale Q by 1/sqrt(128). Each pair of adjacent value heads shares Q,K.
Per head and position decay S[128,128] by exp(-exp(A_log) × softplus(a+dt_bias)),
then S += outer(k, sigmoid(b) × (v − kᵀS)). Emit qᵀS after update. Persist
FP32 S across chunks. Apply RMS over 128 with **direct** trained multiplier
(no unit offset), multiply by sigmoid(Z), flatten and project [H,4096].
The pinned output_gate_type selects sigmoid in the linear gated RMSNorm.
Use hidden_act=SiLU for the convolution only within this block. Earlier
captures through 8452d97 used SiLU for both. Regenerate references before
comparing any layer output, route, logit or timing from that implementation.
Keep Z through gating, reuse QKV scratch after recurrence.

### Full attention and indexer

Two branches share A and absolute positions. Rotate the first 64 channels
as half-split pairs with theta 10⁷, preserving suffix. Text-only positions
coincide on all M-RoPE axes.

1. Project [T,16,512], split each head into Q and gate halves. Project K,V
   each [T,2,256]. Apply RMS over 256 to Q,K separately before RoPE.
   Append rotated K and raw V to distinct [C,2,256] planes.
2. Project [T,640] into Qᵢ[T,4,128] and raw Kᵢ[T,128]. RMS then RoPE Qᵢ.
   Mean four consecutive raw keys in FP32, RMS over 128, then rotate at
   the **first** group position. Persist completed keys [floor(C/4),128],
   up to three raw tail keys and group-start position. For query position u
   only g=floor((u+1)/4) complete groups are visible. Score each by
   sum over four heads of ReLU(dot(Qᵢ,compressed key)) / sqrt(128).
   Select at most 512 groups descending, expand each to four ascending
   token IDs. Pad to 2048 with −1. Append [4g..u] padded to three with −1,
   yielding int32 [T,2051]. Ignore sentinels. Lower group ID wins ties
   locally. Upstream default topk has no stable tie guarantee. Compare
   sets, ordering away from ties and explicit deterministic tie vectors.
   Through position 2050 all tokens fit. A dense shortcut would still
   have to maintain state and is excluded from selection tests.
3. Join branches at causal attention over valid selected positions.
   Match the eager mask in physical position order, head h uses KV head
   floor(h/8), logits QKᵀ/16, FP32 softmax then weighted V. Flatten,
   multiply by sigmoid(gate) and project [H,4096]. Retain gate through
   the join. Scores are scratch. The indexer compresses only its own keys.
   KV compression requires a separately validated storage adapter.

Probe u=2,3,4,2046..2051 (first overflow at 2051), split inside every
group phase. Compare cache planes, tails, selections and outputs to fresh
prefixes. Reset discards all valid lengths and recurrence history.

### Sparse and shared FFN

B projects router logits [T,256], FP32 softmax then top eight normalized
to sum one. Reject nonfinite rows. Existing lower-ID tie policy is local.
Use exact route IDs away from ties and verify score error. B also projects
the shared [T,1] sigmoid gate. For each routed expert's M selected rows
compute gate/up [M,I], SiLU(gate) × up, then down [M,H]. Weight by the
corresponding router score and add in increasing expert-ID order as in
the eager expert loop. Sum with scalar-gated shared FFN using BF16 weights
and the same SwiGLU geometry. Keep B until routing, shared and routed
inputs finish. Reuse expert temporaries after their last consumer.
No unordered floating atomics.

Routed projections alone use these NVFP4 boundaries:

- Weight W[N,K/2] packed low-even E2M1 × (E4M3FN[N,K/16] × weight_scale_2).
  Groups follow K. Each projection has separate rank-zero FP32 scales.
- FP32 X[M,K], K positive multiple of 16. For ModelOpt dynamic blocks
  use positive finite FP32 g=input_scale, local=amax(abs(group))/(6g), replace zero by one,
  clamp to [2⁻⁹,448], round E4M3FN nearest even. Multiply X by the
  correctly rounded reciprocal of float(local) × g capped at FLT_MAX.
  Round signed E2M1 nearest even saturating to ±6, preserving signed zero.
  Emit bytes [M,K/2] low-even and [M,K/16] local scales. Reject nonfinite
  inputs and unsupported scale ranges including overflow in reconstruction.
  Protect division and small values from fast-math changes. Dequantize
  in FP32 with local × g exactly once, pass 1 to existing FP32-input GEMM.
- Gate/up can share input conversion only for identical scales and rows.
  Layer 0 headers and scalar reads give one common gate/up input scale
  (~0.00158110) and a different down scale (~0.00744048). Recheck every
  other selection. Down requantizes the actual product. A replay of
  independent dots on unrelated FP32 inputs cannot certify this chain.

## Proposed execution and memory schedule

1. Preflight plan_prefix and all physical ranges. Reserve all scratch and
   state before touching the committed cursor. One owning host thread
   validates IDs, starts bounded PLE reads ahead of layer 1 if possible,
   and issues token-major work. A separate I/O producer needs exclusive
   reader ownership, bounded staging and an explicit ready signal.
2. Use one compute stream for the dependency graph. Today it must be
   the legacy default for existing norm, router and ExpertCache consumers.
   Independently tested stream-aware operators may use nonblocking streams.
   Cross-stream staging requires record/wait events on producer/consumer
   and a completion event before buffer recycling. No ordering by implicit
   default-stream behavior. A cache lease never escapes to another stream.
3. Issue router first, download IDs and scores (64 bytes per row), let
   independent shared work follow the route-ready event. Host waits on
   that event before validating all ranks. Preserve score/ID pairing when
   sorting for accumulation. Acquire one (layer, expert) at a time through
   the shared ExpertCache, release after enqueue. One-slot operation must
   make progress. On a miss, stage the incoming RAM record, fence the idle
   LRU victim's last default-stream use, wait on the transfer stream,
   recover victim and upload replacement, drain before publishing owners
   and reusing staging. One writeback and upload cost about 3.375 MiB
   per replacement. No speculative reuse of decoded scales across owners.
   Sequential host drains limit overlap. Further prefetch needs explicit
   last-use, ready, cancellation and staging proofs within this cache.
4. Commit after all layers and statuses pass. PrefixCursor tracks progress
   only. Keep pending append ranges invisible and double-buffer mutable
   recurrent/conv/tail state, or invalidate and replay from a retained
   prefix on cancellation. Drain consumers and transfers before releasing
   owners. Rebuild on drain failure. Rewind requires history restoration
   or replay, never merely decrement the cursor.

Prefill at p=0 starts from zero recurrence and empty caches. Tile projections
over T and group routed rows by expert only while preserving deterministic
per-row accumulation. Chunked prefill carries absolute positions, raw tails,
histories and S. Causality applies per query even after batched appends.
Keep true recurrence inside kernels. Decode T=1 reuses the same layouts,
appends one KV row, and publishes one index key every fourth token.
Short launches and cache turnover may dominate decode. Measure separately.

### Working set estimate

Example T=64, C=4096, all 40 text layers, one sequence. Bytes from header
extents and planned arrays, no fit or measured-peak claim.

| Allocation | Bound or calculation |
|---|---|
| Resident text excluding experts, n-gram rows, LM head, MTP and vision | 4,633,586,204 bytes including embedding and final mixer, round to 4419 MiB before allocator slack |
| Full K,V and compressed index keys | 10 × C × 2 × 2 × 256 × 4 = 160 MiB and 10 × floor(C/4) × 128 × 4 = 5 MiB |
| GDN and linear conv | 30 × 32 × 128² × 4 = 60 MiB plus 30 × 3 × D × 4 < 3 MiB |
| PLE conv, token and index tails | 9 × D × 4 plus IDs, ten group-start positions and raw tails, allow 1 MiB |
| HC pair, exclusive slots and expanded weight scales | 2 × T × D × 4 = 4 MiB, 16 × 1,769,504 < 27.1 MiB, 16 × 196608 × 4 = 12 MiB |
| Proposed scratch cap | 128 MiB incl. one mutable-state shadow (<64 MiB), sequential branch reuse. Each [T,D] costs 2 MiB. Dense [T,16,C] attention scratch costs 16 MiB per plane. Index scores [T,C/4] cost 0.25 MiB, IDs ~0.51 MiB. Stream one expert's intermediates. Replan if larger. |
| Device total | <5844 MiB with 1024 MiB additional slack. Check against min(9216 MiB, free minus 1536 MiB saturated at zero) and measure before/after. Never infer support for maximum advertised C. |
| Host | 10,240 aligned records = 16.876 GiB rounded up. Two pinned record ranges = 3,539,008 bytes. PLE gather 2048T bytes per tile, table 19.07 GiB file-backed. Budget file cache, metadata, I/O, references and other processes separately. Cap pinned at 96 MiB and planned host at min(available budget,64 GiB). |

## Fusion opportunity matrix

Logical savings per token, per routed expert where applicable, for separate
producer and consumer kernels with materialized FP32 rows. Removing one
write and one read saves 8 bytes per element. Estimates exclude cache
effects, extra rereads, resets and validation. Measure actual global and
DRAM bytes separately. Register and occupancy risks are hypotheses.

| Candidate | Potential traffic and launch savings | Pressure, numerical risks, reuse and effort |
|---|---|---|
| RMS + activation quantization | No direct edge. HC mixing intervenes. B feeds router and shared path. | Reject here. Holding norm reductions and group maxima together adds registers and barriers with no eliminated buffer. |
| Gate/up + SwiGLU | 8 KiB and 2 launches if two projections and activation become one | Two accumulators per lane risk fewer warps. Preserve gate SiLU, scale identity, statuses and down rounding. Shared and routed variants differ. High effort. |
| Down + weighted accumulation | 16 KiB and 1 launch | One extra sum and score per output, moderate pressure. Retain ordered updates, separate multiply/add rounding and invalid-output isolation. Routed only, moderate effort. |
| HC join + next group RMS | Up to 32 KiB of rereads and 1 launch. Raw residual stays live. | Group reduction may spill or need reread. Preserve unnormalized join and rounding. Reused twice per layer except intervening PLE. Moderate effort. Full mix has two GEMV dependencies. |
| Q/K RMS + RoPE + K append | Up to 36 KiB normalized Q,K round trip plus 4 KiB rotated K and up to 3 launches across separate Q and K paths | Head-local reduction, pair exchanges and positions increase registers. Preserve suffix and cache ownership. Reuse for index Q, pool index K first. Moderate effort. |
| PLE decode + projection + injection | E has two consumers. At best remove 8 KiB write and 16 KiB reads and 1 launch by decoding twice. | Repeated conversions per output tile, register and bandwidth cost. Gating, normalization and dilated history block wholesale fusion. One layer, high effort. Prefer bounded gathers. |
| HC sigmoid + stream mean | Up to 64 KiB and 1 launch if sigmoid materialized | Four independent lanes of work per feature, modest registers. Preserve mean order and saturation. Reuse all 81 reads, low effort. |
| Reuse gate/up quantization | Save one H-wide input read, 1152 encoded bytes written and one conversion launch when scales match | No extra accumulators. Extend input lifetime through both consumers. Exact scale equality mandatory. Low effort, common subexpression elimination. |

Kernel fusion changes device code and removes materialization. Launch
aggregation batches independent rows or projections without changing their
logical outputs. CUDA Graph replay reduces host submission work for stable
addresses and topology. Capture only static device islands after successful
stream-capture tests. Host route decisions, leases, I/O and transfer drains
stay outside. Async scheduling overlaps independent work using explicit
events. None of these mechanisms proves any of the others profitable.

## Ordered backlog and acceptance

1. Verify checkpoint membership and hashes, split layer 33 expert 48
   (gate shard 3, up/down shard 4), independent activation bytes, HC
   intermediates, PLE indexing/scale and index selection. Preserve synthetic
   invalid-range, alias, stream, rollback, one-slot and reset tests.
2. Replay connected routed and shared chains, HC joins, GDN state, PLE
   conv and indexed attention in Golden. Compare max absolute and relative
   L2 errors per intermediate, selections exactly with ties documented.
   Require unfused parity for layers 0,1,3,33,39 and sequence 0..3 with
   split prefill, decode, cancellation and fresh-prefix replay.
3. Record hot/cold connected traces, allocation peaks and one-slot turnover.
   Recompute Max-Plus on host issue, per-stream execution and event edges.
   Do not serialize independent streams or add overlapping waits twice.
   Existing projection [timings](../handoffs/qwen4-drafts.md) motivate
   measuring gaps and swaps first. They cannot rank connected bottlenecks.
4. Prioritize reuse of identical conversions and HC pointwise joins if
   visible on the measured path. Then compare ordered down epilogues and
   paired projections. Keep only paths with independent three-way parity,
   reproducible wall-time improvement, register/occupancy and traffic
   evidence, graph checks where applicable, and clean sanitizer runs.
   Preserve unfused paths. Internal readiness and public release remain
   separate decisions.

## Session Q4 implementation amendment

Engine 9d975fa supersedes the earlier design-only scope for private text.
The pinned headers have no separate final norm. The final mixer normalizes
each stream and projects the collapsed H-vector through the untied BF16
[248320,2048] head. The draft returns device FP32 logits borrowed until
the next chunk. The Golden host binds verified weights. Application creation,
MTP, sampling and public generation remain closed.

DecoderSession owns one non-reentrant sequence, its pinned tile, scratch,
nonblocking transfer stream and ready event. NgramReader serializes access
and owns one open handle. The 128 contiguous numeric parts start at byte
21184. Each contains 1250028 rows of 128 bytes. The base is 704 mod 4096,
so one in 32 rows can span two 4 KiB pages. SSD sorts and deduplicates
requested ranges with no private table. Hybrid maps row modulo slot count
into 136-byte tagged slots. RAM reads a single 20480458752-byte snapshot
in chunks of at most 4 MiB. All modes preserve head order. A RAM snapshot
can page out, and reclaimable filesystem pages can duplicate resident bytes.
No whole-table mapping, system cache purge or page locking of the bank.

Hashes use copied token history only. An asynchronous worker prepares up to
64 rows of 2048 bytes each and records H2D completion. Layer 0 can execute
in parallel. Layer 1 joins the future and waits explicitly on the event.
Existing expert leases and compute stay on the legacy stream. On error
drain the worker, transfer and expert consumers. Rebuild after drain failure.
The session applies forward_one once per token, using physical layer numbers.
Append-only KV and index keys beyond the cursor remain invisible. Shadow
GDN, linear convolution, raw tails and two alternating PLE histories publish
with token history only after the entire chunk succeeds. Reset zeros live
mutable state and discards append visibility. Cancellation is cooperative
at tile, row and token boundaries. An internal observer may abort mid-layer.

### Sizing before allocation

The previous estimate excluded the head. Dense device storage totals
5650704640 bytes including 970 MiB each for embedding and head and 240 MiB
shared FFN. Another 284 host bytes encode hashes and scale. At C=4096,
KV and keys cost 165 MiB, mutable recurrence, conv and tails under 64 MiB
per copy, scratch 8 MiB including logits and unpacked scales, tile 128 KiB,
16 slots 27.01 MiB and slack 1024 MiB. Plan against the lesser of 9216 MiB
and free after context minus 1536 MiB. The verification fixture uses C=64.
ExpertCache reserves up to 18119720960 aligned host bytes. Pinned peak
is 16 MiB for dense upload, released before expert staging 3539008 plus
131072 tile bytes. Reserve 96 MiB aggregate, 2 GiB other allocations
and 8 GiB OS margin. Count PLE backing once including tags. Before loading,
require the sum to fit available physical and commit headroom, with a
64 GiB plan cap. Full RAM thus needs about 46.04 GiB available. Recheck
before each large host reservation. Explicit modes never fall back.

## Portable arithmetic verification policy

The internal session fixes its arithmetic policy at construction. The default
keeps the existing hardware order. Golden's BLACKWELL_Q4_NUMPY=1 selects
a four-position verification mode. Both share token history, state transactions,
PLE reader, real indexer, top-eight selection, exclusive cache, ModelOpt
activation quantizer, FP4 decoding and decoder graph. No input comes from
an oracle or a reference trace. The portable mode changes arithmetic in the
engine. It cannot consume row five or run the timing baseline.

The NumPy CPU gate projects four rows together. Using the four-row arithmetic
for each independent row preserves split execution. Synthetic probes identified
448-column FP32 FMA panels with balanced last panels on the pinned SkylakeX
OpenBLAS build. The narrow projections reduce 16 partials, the shared scalar
gate eight. RMS and softmax use pairwise sums with eight accumulators per
128-element leaf. Normalize by division after FP32 square root. Preserve
rounding between separate array operations, especially HC joins, GDN state
updates and residual paths. The 32 logaddexp values per linear layer use
scalar host libm. Expert projection operands round to FP32 before widening
for FP64 accumulation, then round the output once. This policy adds explicit
host transfers in the linear branch. No throughput inference is intended.

The SIMD polynomial constants follow NumPy's
[exponential data](https://github.com/numpy/numpy/blob/main/numpy/_core/src/umath/npy_simd_data.h)
and [trigonometric functions](https://github.com/numpy/numpy/blob/main/numpy/_core/src/umath/loops_trigonometric.dispatch.cpp).
See [NumPy license](../../src/kernels/NUMPY-LICENSE.txt).
The pinned numerical gate is authoritative for compatibility. A different
CPU, math library, BLAS build or tile may change the result. Tiny differences
at activation midpoints can alter subsequent discrete routes, even when
both floating-point calculations pass independent local operator tests.

## Opt-in generational migration

These contracts extend the synchronous sizing and dispatch above. Keep the
two-argument exclusive constructor and DSV2 disk cache as controls. The
three-argument constructor enables migration on the same ExpertCache.
One cache binds one model through its preload callback. Physical key
`layer * experts_per_layer + id` identifies an aligned record within that
cache. Shared FFN weights remain dense. No routed cross-layer sharing was
found. Only the six FP32 launch arguments are indexed separately on CPU
(245760 bytes total). They cannot reconstruct a record.

### Steps, admission and leases

- One inference owner serializes cache calls. Each prefill row and each
  teacher-forced decode starts one generation before layer zero. Neither
  layers nor expert ranks advance it. Reset assigns a new sequence.
  Changing sequence clears usage history but can retain immutable physical
  residents. Explicit cache clear drains them. Aborted steps consume their
  identifier. Decoder position and mutable history still roll back.
- MigrationQueue uses eight fixed cells. Coalesce equal model-local key,
  sequence and generation, promote demand, then order by deadline and FIFO.
  Demand can displace queued speculation. A full demand queue fails without
  waiting. Reused handles are stale. A router row itself must be unique.
  No speculative producer, background worker, future route input or pending
  cross-token request is needed. This is a single-owner queue with
  concurrent GPU operations. CPU submitters must serialize calls.
- The second queue is a bounded scan of projected slot keys. Every choice
  reads current metadata, so there are no stale heap entries. Empty slots
  win. Depth zero uses recency alone. At depth one prefer older generations
  over current, at depth two prefer G-2 and older, then G-1, then G.
  Within a bucket use lowest cumulative demand count, oldest use, physical
  key. Count hits and misses across evictions within a sequence. Disable
  frequency to isolate generation-only LRU. When all slots are protected,
  take the lowest-ranked protected slot and count the fallback.
- A callback holds a hard lease until it enqueues its last consumer.
  Reentry, clear and an implicit or blocking compute stream are rejected.
  The event recorded after the callback fences the physical slot even
  after the logical lease ends. One slot can process a whole top-eight row
  in ascending expert ID order with original rank/score pairs.

### Transfers and commit

The legacy route producer records an explicit inputs event for nonblocking
expert compute. Each reused slot follows the dependency chain below.

```text
last use -> D2H victim -> saved event -> H2D demand -> ready event
         -> compute waits -> expert and scatter -> new last use
```

H2D and D2H run on distinct nonblocking streams. Per-rank event pairs and
pinned source and recovery ranges live through the batch. A later demand
for an earlier displaced resident uploads from its saved range. Hit
consumers chain through last use. No device-wide fence or per-rank host
wait is required. After the last upload event, the owner publishes all
moves in chronological order. Every displaced payload reuses the incoming
host block. Filling an empty slot releases that block. At stable boundaries
a complete record has exactly one authoritative RAM or VRAM owner. Staging
is transient and bounded, never used as a second cache.

Expert outputs remain provisional until one 56-status D2H and compute join
per layer. Initialize provisional scratch before first use because invalid
data may suppress a write. Any failed status aborts before residual join.
On pre-commit cancellation or enqueue failure, drain compute and both copy
streams, restore the original displaced owners, then clear to RAM. An
unrecoverable CUDA drain error poisons the scheduler and requires rebuild.
A failed host allocation during clear leaves remaining owners intact and
blocks admission until a successful clear. Device loss is outside retry
coverage. Transfer counters include rollback and teardown, so compare
per-sequence deltas excluding clear.

### Joint limits

Size each slot at 1769504 bytes including eight bytes of padding. A single
step accesses 320 records (540.01 MiB). Migration requires the requested
capacity to fit exactly, capped at 1024 slots, 2 GiB and the free-memory
limits above. At 640/1024 slots the reservations are 1080.02/1728.03 MiB.
Persistent state bytes are `132937728 + 40960*C + 5120*floor(C/4)`.
The 1024-slot Golden plan needs about 9815 MiB free at C=64 and 9977 MiB
at C=4096, including budgeted slack and the 1536 MiB reserve. C=4096 is
a budget projection. Preflight again on the current GPU before allocation.

Pinned runtime storage totals 28443360 bytes (16 record ranges, 131072-byte
PLE tile and 224 status bytes). Golden's separate payload check adds one
record temporarily. The GPU has no extra swap slot. Host data peaks at
18119720960 bytes during preload or full drain. Subtract one stride per
stable GPU resident for live payload only. Windows commit, allocator
retention, mapped file pages and process working set are different measures.
Add SSD, 64 MiB hybrid or 20480458752-byte RAM PLE storage as selected.
Keep the physical and commit checks, pinned reserve and OS margin above.
