# Connected Q4 heterogeneous execution

## BF16 arithmetic contract

DecoderSession owns one immutable Arithmetic selection. Default ordered
and the four-position NumPy control retain their precision and cache
rules. The opt-in bf16 mode is a private execution candidate. Scheduling
may change between prefill, decode and continuation. Precision cannot
change while cached state is live. Buffers remain float arrays. BF16
denotes rounding points and does not imply reduced resident bytes.

- Round dense projection results including router and head, weighted
  grouped norms, hyper-connection gates, products, means, injection and
  residual joins to BF16. Retain FP32 reductions for these native paths.
- Round FP8 PLE reads after applying the checkpoint multiplier. The PLE
  carries rounded normalized history. GDN rounds convolution and SiLU,
  beta, recurrent readout and gated normalization according to the
  upstream cast order. State recurrence and Q/K normalization use FP32.
- Round stored attention keys and values, partial RoPE, probabilities,
  value aggregation and gate. The one-sequence token loop and existing
  attention/indexer storage are unchanged. Indexer group scores remain
  FP32 with the established lower-ID tie rule.
- Rank BF16 logits. Validate normalized FP32 dispatch probabilities, then
  round scores on device for weighting. Visit experts in ascending ID
  order. Round contributions and the running sum after each addition.
- Retain the calibrated NVFP4 quantizer. For BF16 only, reconstruct
  local scales, accumulate in FP32, apply the product of tensor scales
  once and round each projection to BF16. The CPU and GPU share pair
  and warp reduction order. This emulates the scaled operation. Engine
  does not call the SM120 tensor-core scaled_mm used by Golden.
- Round SiLU and the subsequent product separately. The CPU shares a
  single 128 KiB table of finite BF16 gate encodings generated from
  the same activation, with no model inputs. The GPU computes it
  directly. The table fits the existing host allowance.

Use the reference with the matching arithmetic contract. The native
comparator uses cached upstream BF16. The independent promoted NumPy
diagnostic and the ordered hardware control must remain independently
reproducible, with no tolerances transferred between them.

## Ordered routed arithmetic after the precision rerun

The ordered CPU and CUDA paths now decode weights and activations in
FP32, accumulate gate and up dot products in FP64, then round each
projection once to FP32. Both use the shared FP32 SwiGLU in
`src/kernels/q4_activation.h`. Preserve the exact division and FMA
sequence before computing the per-16 E4M3 scale and E2M1 nibbles. The
GPU launch must follow its inputs on the caller's expert stream. The
down projection retains its ordered FP32 accumulation. The CPU SIMD
change applies to the ordered AVX-512 path. Avoid generalizing exact
agreement to untested ISAs, subnormal handling or arbitrary inputs.

The private four-token portable path retains its separate reductions.
Shared experts, state ownership, cache transfers, policy selection and
the DSV2 layout are unchanged. The FP64 work is a correctness cost.
Remeasure before relying on old latency estimates. A BF16 checkpoint
does not by itself make the FP32 activation stream match cached BF16
inference. See the current [handoff](handoffs/qwen4-drafts.md).

Wave 1 design for Engine `84564f0` and Golden `6890ab6`. Select CPU arithmetic, worker and lease contracts from `8fd24fc`. This is a private draft extension. Synchronous, portable NumPy and unconfigured asynchronous runs retain their current control flow. Public generation stays closed. No predictor, extra cache, on-disk changes or changes to DSV2 layout.

## One owner, one row

* The session's engine thread owns the cache, route, CUDA submissions and decoder transaction. Keep an optional bounded hybrid runtime beside the async batch in `ExclusiveExperts`. Construct it only on explicit internal configuration. Keep synchronous constructors and GPU-only dispatch usable on their own. Use the existing Golden decoder harness for the opt-in switch.
* In `Step::ffn`, reuse the current MLP input, router and shared expert. Preserve device scores, the original rank and the ascending-ID permutation. Factor the full route check out of `dispatch` and run it before any lease or submission. Reject invalid shapes, IDs, duplicates, scores or normalization. Never validate a GPU subset against a unit sum or renormalize it.
* The scheduler consumes the eight **actual** IDs, residency, worker availability and measured costs. Its fixed-capacity plan gives each ascending-ID ordinal one backend, one result offset and its original rank. GPU hits precede GPU misses in stable order. CPU offsets form a contiguous suffix. Require disjoint exhaustive assignment. Allow zero CPU rows or zero GPU rows.
* Production of independent rows may be reordered. Consumption is always by ascending ID. Keep `Step::expert`, the shared expert, `scatter_add`, `finish_ffn`, residual and traces. Give each routed down projection its own 2048-float scratch row. Reuse intermediate scratch serially on the existing expert stream. The enlarged output area adds 14,336 words to the one-row layout. Include all provisional outputs and the entire 56-int status area in initialization. Keep the existing scratch extent check.

## Dependencies and measurement

An arrow is a required ordering. For every operation v, use finish(v) = max(finish of each dependency, availability of its assigned resource) + elapsed service(v). Include host enqueue time as a predecessor of device work, and measure blocked host intervals only once. GPU clocks and host clocks require alignment or stream-ordered event anchors. A blocking route copy includes all unfinished decoder work ahead of it. Report that host wait separately from the copy engine interval. Trace capture that downloads all tensors must run separately from timed decoder trials.

~~~text
tile entry -> pending-state copy -> embedding -> current residual x
PLE reader -> tiled upload -> ready event --+-> layer 1 PLE -> x
x -> attention HC read -> linear state update OR full KV/index attention
  -> attention residual join -> MLP HC read -> mixed activation
mixed -> router GEMV -> top-8 -> ID and score readback -> validate, sort
  -> stable cache lookup -> assignment -> CPU lease / GPU demand lists

legacy    mixed, plan -> optional input D2H -> ready -> shared expert + gate
          -> rank upload, zero routed, provisional rows and flags -> inputs event
host      plan -> input enqueue -> shared enqueue -> wait ready -> submit teams
          -> publish inputs event -> issue GPU demands -> terminal upload join
          -> publish ownership -> collect CPU batch -> enqueue output H2D
          -> check GPU statuses -> issue ordered scatter
workers   leases + input ready + team available -> prepare gate/up -> GEMV
          -> SwiGLU -> prepare down -> down GEMV -> release -> batch ready
download  selected victim last_use -> victim D2H -> saved
upload    host staging + saved if needed + prior upload -> H2D -> slot ready
compute   inputs event + prior compute + hit last_use OR required slot ready
          -> expert kernels -> last_use -> ... -> batch status D2H
legacy    CPU output H2D + GPU checked + ranks + zeroed routed
          -> eight serial weighted scatters -> shared finish -> HC residual
          -> next layer or final mixer -> LM head -> logits -> tile commit
~~~

Elide empty branches and their transfers. Shared expert operations are independent of routed outputs. The existing compute input event conservatively orders them ahead of routed compute when emitted after scratch initialization. The legacy and nonblocking streams only overlap when explicit dependencies permit it. CPU work overlaps host staging, DMA and GPU execution. With a single owner, `migrate` blocks until terminal upload and ownership commit. Include this predecessor of CPU result submission even when the CPU finished earlier. Host staging reads, victim publication writes, CPU GEMV and DMA can contend for memory bandwidth. Estimate service times under joint load, counting each interval once. Compute idle time from interval unions, never a sum of overlapping waits. Report which branch was ready first using completion timestamps at the actual join.

## Activation and publication

The mixed FP32 row is device-resident. Neither the host route nor the PLE staging rows contain it. Use one reusable pinned input of 8,192 bytes and up to 65,536 pinned output bytes for all eight rows. Account for 73,728 payload bytes plus any pool alignment, in addition to existing status and migration buffers. Preallocate once. Enqueue D2H only when the CPU is used. Record readiness immediately after that copy on the legacy stream. Enqueue shared operations before waiting for readiness. CPU workers use one immutable row whose lifetime extends until collection. No CPU thread calls CUDA. Share gate/up conversion when the checked projection input scales match. Different global factors require separate conversions even with identical activations. Down conversion depends on the expert-specific product.

Keep the existing persistent team mechanism. Four single-worker teams are the starting point. For more rows than teams, give each team a bounded lane of independent records, deterministic private destinations and one completion notification. Keep disjoint output-row partitioning and phase barriers available for larger teams. Never submit nested blocking work or exceed eight records. Preserve the copied-input single-job API for existing callers. A borrowed batch input or destination must be retained through **all** accepted completions, including submission failure.

Publish the CPU suffix with a single H2D on the legacy stream. The next route readback on that stream orders staging reuse. On exceptional exit explicitly drain before buffer destruction or reuse. Use the existing batch flag check on the nonblocking expert stream for GPU jobs. Only after both sides succeed, enqueue eight single-row scatters on the legacy stream, each with the original score and rank. One eight-row scatter would race on the same destination. A preweighted CPU partial changes FP32 rounding when contributions interleave and can change fused multiplication behavior. It is not an allowed optimization. The returned FP32 down rows remain unweighted until scatter.

## Residency, cancellation and reset

1. Inspect at a stable owner boundary. GPU and RAM are the only published owners. GPU-bound uploads and RAM-bound victims are internal to `migrate` until the terminal event. Reentrant inspection, lease acquisition or dispatch during a transition is unavailable. A failed drain prevents reuse. Do not maintain a second residency map.
2. Port move-only `HostLease`, exact raw byte extents, atomic reader release, per-key completion counters and immutable block lifetime. The owner checks active readers before a synchronous swap **and** before admitting any GPU migration of that key. Reject the whole conflicting demand before staging. Unrelated owners may migrate. A previously evicted GPU demand can use its earlier saved buffer within the same batch. The no-throw publication loop must never overwrite a leased host block.
3. Reuse `ExpertCache::migrate` once for nonempty GPU demand, including its queue, generation policy, protection, one-slot reuse, stream dependencies, rollback and upload fence. Record last use after the final weight consumer. The separate down row makes later scatter independent of the slot. CPU success updates demand history on the owner in deterministic order for the same token generation. It changes neither VRAM membership nor GPU hit/miss counts. Keep lease admissions and completed jobs separate from successful layer publication.
4. Stop accepting on failure or cancellation. Drain every accepted lane, including any lane finishing after an exception in another. No worker may skip a phase barrier. Never expose a partial result. Drain outstanding reads and writes on every participating stream before reusing scratch or staging. Keep the existing migration rollback, cache clear, session health and whole-tile rollback. Preserve committed cursor, live recurrent state and history. Ignore uncommitted append-only KV suffix. If draining fails, require reconstruction. Reset changes sequence only when no requests are outstanding. Shutdown joins persistent workers before releasing input, result or cache storage.

## Review and verification boundaries

Use the existing synthetic storage and FFN hosts for same-key exclusion, unrelated migration, constrained slots, failure injection, sorted join, mixed routes, saturation, reset and drain. Golden owns all real weights, independent reference, route and persistent-state comparisons. The existing Golden route CSV indexes `last_hit_mask` and victims by demand ordinal. A compact, reordered GPU batch needs an explicit inverse mapping and CPU tags. Never report a stale GPU mask on an all-CPU layer. Retain the original GPU replay and strict CPU projection checks. Record first divergent ID, margin, score, input and quantized block. Timing success cannot override a numerical failure.

Separate scheduler, cache/CPU workers, transport, GPU dispatch, decoder join and test ownership. Review each before checkpoint. Compare measured connected timelines and end-to-end trials with the predicted completion path before accepting a policy. The CPU checkpoint's isolated transfer measurements are unsuitable for that gate.

## Implemented boundaries

Only the four-argument ExclusiveExperts constructor can enable this path.
HybridMode::gpu bypasses HybridRuntime. The other modes share the same
one-owner state machine. A 64-byte readback combines adjacent router IDs and
scores. HybridTransport serializes reuse with the legacy stream. The status
area and provisional output rows share checked scratch. The owner submits
one batch per occupied team and waits only at collection. Within a batch,
equal validated activation scales reuse converted inputs. Workers never
modify residency. The reader count gates migration preflight. Usage counts
track completed CPU jobs, while policy touch occurs on the owner after
status validation. There is no speculative traffic.

The ordered CPU GEMV splits each 64-input chunk into four groups of eight
adjacent pairs, executes two FP32 FMAs per lane and reduces in GPU shuffle
order. It requires AVX-512F and DQ plus OS state. Original scalar, AVX2 and
automatic AVX-512 arithmetic remain available to diagnostic callers. The
CPU exponential can differ from GPU fast math. Acceptance requires checking
the next quantization boundary and uninterrupted decoder, including later
routes. Do not infer bitwise equivalence for arbitrary future inputs.

The single-owner callback cannot observe a record in flight. During a move
the source, victim and provisional target are internal to the existing
migration transaction. Reentrant access fails closed. Each decoder row
joins all previously accepted jobs, so live queue delay at admission is
zero. The scheduler accounts for additional jobs via team waves and accepts
an explicit queue delay for controlled scheduling tests.

## Short-context generation owner

Generation borrows a DecoderSession, NgramReader, hash metadata, expert
owner and existing weight lookup. Golden assembles these from one verified
export. No model-specific loader is registered on the public engine.
The initial generation choice on the Ryzen 5 7500F is first with four
single-worker teams, limit eight, no promotion. GPU-only is a distinct
control construction. A provisioned hybrid owner can select GPU, first,
fixed or dynamic between tiles. Phase changes neither transfer ownership
nor create another cache. For expert replay the old default remains GPU.

Admission counts the full formatted suffix, committed history and all
requested selections, including a possible terminal token, up to 384.
No prefix matching or automatic BOS. The caller passes only new text IDs.
The loop feeds back every selected ID, even a stop or final limited token.
Callbacks receive provisional, visible IDs only. A failed request requires
the consumer to discard those callbacks. On cancellation or exceptions,
drain and replay the bounded committed prefix and phase choices without
external callbacks. Failed recovery poisons the owner. Reset clears expert
residency and sequence. This is intentionally more expensive than undoing
one tile. See [the state handoff](handoffs/qwen4-cache-next.md).

The generic sampler lacks stable lower-ID ties, explicit seed and top-k
together. The draft uses checked host logits for finite validation and
deterministic selection. Greedy is the verification default. The separate
seeded test uses temperature 1, top-p 0.95 and top-k 20. The draft Chat
adapter accepts a text conversation with final user and explicit reasoning
effort off. It emits protocol IDs separately from literal UTF-8 tokenization.
It returns raw token bytes, not a public text stream. Tools, media, other
reasoning levels, beam search, rewind and public request options are outside
this verified subset. No public factory, ABI or application flag changes.

## Development option for grouped GPU demands

The [Wave 2 candidate](handoffs/develop-wave2.md) keeps the one-row rules above for hybrid scheduling. The explicit layer-major path is confined to the GPU expert schedule. Each tile advances one generation per row. Per-layer masks track the validated rows selecting a given expert. The highest selected bit determines last-use age and the number of set bits determines frequency. Physical demand counts can therefore fall while logical demand stays constant. Only full per-row distributions are normalized. The ordered scatter uses each row's original rank. No predictor participates.
