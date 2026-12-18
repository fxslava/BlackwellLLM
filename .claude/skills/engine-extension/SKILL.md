---
name: engine-extension
description: Checklist and invariants for modifying BlackwellLLM engine internals — src/core/ (engine.cpp, engine_impl.h, memory_pool, kv_cache/, paging/, ssm/), or any code that calls BlackwellEngine. Use before adding engine features, new model-architecture paths, new device buffers, new config knobs, or engine-facing tool features (overlay/playground).
---

# Engine Extension — Invariants Checklist

Work through every item that applies. These invariants are load-bearing; the engine's own
comments state them at each site — preserve that comment discipline in your changes.

## 1. Threading (always applies)

- The engine control plane is **single-threaded**: one owning thread after load. In
  `poc_overlay` that is `LiveTranslationTracker`'s worker — route new engine-facing work
  through `LiveTranslationTracker::PostEngineTask()`, never call the engine from the UI /
  CaretTracker STA / timer threads.
- Callbacks you fire *from* the worker thread must only enqueue/marshal (PostMessage
  pattern) — never touch windows, COM, or the engine.
- Lifecycle contract: `hibernate()` requires an idle engine; `get_weight_ptr()` throws
  while hibernated (violations are loud by design). Activity wins over queued lifecycle
  ops.
- The doctrine is CHECKED at the DLL edge: every `EngineCom` method (`engine_com.cpp`)
  runs `BLACKWELL_VERIFY_OWNING_THREAD()` — a debug-only `std::abort()` if a non-owning
  thread enters (owner = the `CreateBlackwellEngine` caller). A new operational
  `IBlackwellEngine` method MUST open with this macro (`Release` is the sole exception —
  teardown-after-join). White-box callers below the COM edge aren't covered — keep the
  marshaling discipline there.

## 2. Impl members & device memory

- **Declaration order = construction order = reverse destruction order** in
  `BlackwellEngine::Impl` (`src/core/engine_impl.h`). Config/runtime members precede `arena`;
  `kv_mgr` follows `arena` (holds a reference into it); the paging chain
  (`kv_vram_pool → kv_tier_backend → kv_pager → prefix_cache → prefill`) follows `kv_mgr`.
  Place new members deliberately and write the placement comment.
- New device buffers are `blackwell::DeviceBuffer<T>` members (`src/core/device_buffer.h`)
  — declare (placement still deliberate, with the comment), `.allocate(count)` in the
  ctor or the owning subsystem's composition branch, and NEVER touch `~Impl()` (it is
  `= default`; buffers free themselves in reverse declaration order). Model-conditional
  scratch declares empty and allocates inside its branch. The implicit `operator T*()`
  keeps kernel-launch sites and white-box test probes unchanged; no implicit zero-fill —
  call `.zero()` when a buffer is read before first write (the full-attn KV cache is the
  example).
- Exception-safety rule this layout exists for: once `CUDA_CHECK` throws (Roadmap #2),
  a mid-constructor failure must leak nothing — so any device resource acquired before a
  potentially-throwing point must be owned by a RAII member, never by a naked pointer.
  The only raw device pointers left in Impl are the NON-owning arena views
  (`d_X_accum` / `d_X_norm`); keep it that way.
- Buffers that are per-decode-step hot must be allocated once and reused (see the
  `d_next_token` comment in `step_embedding`: a per-step malloc/free pair is forbidden).
- Subsystem state that is conditional on model family stays behind `unique_ptr` + null
  checks (pattern: `ssm_state`, `prefix_cache`) — the ctor is the single composition root.

## 3. Error handling — the Hybrid doctrine (every new code path)

- Pick the tier by phase, not by taste (`blackwell/engine_status.h`):
  **INIT** (ctor / factory / setup) → `CUDA_CHECK_THROW` (throws
  `blackwell::cuda_error`; RAII members make it leak-free). **RUNTIME**
  (`run_token` / `step_*` / anything per-token) → return `blackwell::EngineStatus`,
  propagate with `ENGINE_TRY`, check CUDA calls with `CUDA_CHECK_RETURN` (both
  defined atop `src/core/engine.cpp`). Destructors use neither — raw `cudaFree`,
  errors swallowed (see `DeviceBuffer::reset()`).
- Runtime facade methods are `*_status` ONLY — noexcept, with a `catch(...)` →
  `status_from_current_exception()` net inside so stray subsystem throws become
  statuses (copy `forward_status`). There are NO throwing runtime wrappers (purged
  2026-07): every caller — COM boundary, coordinator, tracker, adapter, tests —
  branches on the returned `EngineStatus`. The coordinator's COMPUTE phase reports via
  the `status` fields on `Result`/`UpdateStats`/`EngineSequence` (halt gracefully,
  roll back, self-heal); its session-admin surfaces (acquire/budget/commit/finish) and
  the AOT-warmup facet stay exception-tier — `blackwell::engine_error` is the carrier
  there.
- Never add legacy exit()-`CUDA_CHECK` sites in engine code; unmigrated subsystems
  (`memory_pool`, `paging/`, `ssm/`, kernels) convert opportunistically when touched.

## 4. Capability gating & configuration (any new feature knob)

- Query `ModelCapabilities`; never infer support ad-hoc. Gate with a `require_*()` helper
  that throws `std::runtime_error` telling the caller **what to do instead** — copy the
  tone of `require_branching()` / `require_prefix_cache()` in `src/core/engine.cpp`.
- New knobs flow `InferenceConfig` (intent) → `build_and_validate_runtime()` (validation,
  in `runtime_config.cpp`) → `RuntimeConfig` (resolved plan) → members size themselves
  from the plan. Low-level escape hatches go on `RuntimeOverrides`. **Never** add loose
  constructor parameters — the legacy ctor maps onto this flow and stays frozen.
- Benign no-ops beat errors for lifecycle sweeps (`spill_kv_cache()` on a model without a
  substrate returns 0); hard errors are for caller mistakes.

## 5. Model-architecture paths

- New layer kinds dispatch inside `Impl::run_token`'s per-layer branch; keep the
  legacy uniform path untouched when `layer_types` is empty.
- Respect the stream contract: compute on the legacy stream, transfers on
  `VRAMArena`'s transfer stream, ordering via `cudaEvent` only — call
  `arena.ensure_layer_ready(layer)` before any kernel reading layer weights, and keep
  `prefetch_layer(i + 1, pos)` overlap intact.
- Recurrent (SSM) state has **no rewind** — anything that resets/branches sequences must
  handle it explicitly (see `reset_state()` and the CoW-branching veto in the ctor).

## 6. The DLL boundary (any facade / public API change)

- `blackwell_core.dll`'s surface is `include/blackwell/iblackwell_engine.h` +
  `src/core/engine_com.cpp` (Roadmap #1). **No exception escapes a boundary method**:
  every body runs under `boundary()`, which maps via `map_current_exception()`. Out-params
  are checked (`E_POINTER`) before work; arrays/strings use the two-call protocol
  documented in the header.
- A new `BlackwellEngine` facade method that boundary consumers need gets a matching
  `IBlackwellEngine` method (HRESULT + out-params, ABI-frozen types: `int32_t`, `BOOL`,
  POD structs) in the same change. White-box-only surface (coordinator, paging) does NOT
  go on the interface yet — tools link `blackwell_core_obj` for that.
- Consumers are one-tier-only: COM consumers include the boundary header exclusively;
  white-box consumers may use C++ headers but link the OBJECT lib, never the DLL.

## Sparse FFNs and application contracts

Keep mixer kind, FFN geometry, routing semantics and storage independent.
Adapt checkpoint names at the loader boundary. Reject unknown layouts. For
Qwen3.6, validate BF16 fused expert `gate_up_proj` and `down_proj` without
a weight suffix. Split gate first. Use FP32 logits, softmax, top-k
renormalization and accumulation. Weight the selected SwiGLU results, add the
sigmoid-gated shared output, and apply the residual once. Never drop routes.
The router ranks logits with lower expert IDs first on ties. Reject the
nonfinite-row sentinel (-1) before indexing or scheduling any expert.

Size gated attention output by query width even when it exceeds hidden width.
Account for recurrent and convolution state, KV, snapshots, activation scratch,
resident weights and expert buffers separately. Bound pinned staging and GPU
slots. Track copy and last-use events, drain on teardown and refresh stale
addresses after wakeup. Reduce tile or cache size before rejecting an infeasible
request. Never silently change context or precision.

Have the contract guardian check COM vtables, HRESULTs, null outputs on failed
creation, two-call UTF-8 sizing, CLI and serve framing, bridge, playground,
overlay and agent behavior. Test offload, low memory, stub and dry-run modes.
A failed init cannot emit READY. A dry run cannot report generated text.
Use capability-gated reset/replay when valid. For unresolved failures, create
a ticket under `docs/issues/` with caller, mode, reproduction, expected and actual
behavior, root cause, workaround, owner and regression test.

## 7. Verification

- Start with the weight-free validation and synthetic integration checks in
  [build-and-test](../build-and-test/SKILL.md). Add unit tests only for MoE
  components. No new integration tests by default in core.
- For numerical changes use [Golden](../golden-dumps/SKILL.md) for PyTorch
  references, dumps and real-checkpoint parity. Parameterize family, slice,
  layers, token sequence and cache size. Keep legacy tests opt-in until each
  migration gate passes. GLM-4 four-prompt generation stays on demand.
- Reject unfamiliar families before allocation. See the [Qwen4 metadata
  review](../../../docs/testing/qwen4-metadata.md) before adapting routing,
  quantized expert storage, history state or tokenizer behavior.
- Public C++ API changes: keep `include/blackwell/engine.h` light (forward declarations,
  no engine/CUDA includes) and update `docs/INFERENCE_API.md`.

<evolution_protocol>
**Landed so far (2026-07):** the Roadmap #1 COM boundary (section 6), the Roadmap #3 Impl
migration to `DeviceBuffer<T>` (section 2, `~Impl()` is `= default`), the Roadmap #2
Hybrid error doctrine for the engine core (section 3: INIT throws `cuda_error`, RUNTIME
returns `EngineStatus`, both mapped at the DLL edge), and the Roadmap #9 thread-ownership
asserts (section 1: `BLACKWELL_VERIFY_OWNING_THREAD()` on every `EngineCom` method).

**True Batch Mode + Batched Prefill — ✅ landed (2026-07).** The engine now has a
batched forward path (`Impl::run_chunk`) beside the single-token `run_token`:
prompt prefill processes the uncached delta in Tensor-Core chunks (up to
`Impl::m_token_capacity`) rather than sweeping token-by-token, and
`EnginePrefillCoordinator::run_delta` tiles the delta through `run_chunk`
(falling back to `run_token` only at token capacity 1). Load-bearing pieces:
`VRAMArena` activation buffers + every `Impl` per-step scratch buffer size by a
plan-derived token capacity (batch=1 decode is capacity 1 → byte-identical to
before); `PagedKVManager::prepare_prefill_step`/`attention_prefill` are
implemented over batched RoPE, batched paged KV-append, and a chunked
paged-flash prefill kernel. **Dual-path dispatch:** `LinearDispatcher::forward`
gained a `num_tokens` param and routes on `RuntimeConfig::batched_gemm_threshold`
(tier-2 `InferenceConfig` knob, default 16, override-able) — below it the
low-latency per-row GEMV sweep, at/above it the batched Tensor-Core GEMM. All
three weight formats have batched GEMM kernels now (`batched_bf16_gemm`,
`launch_batched_awq_gemm`, `launch_batched_fp8_gemm`, all TF32-accumulate);
`COMPRESSED_TENSORS_INT4` joined them in 2026-10 (`launch_batched_sym_int4_gemm`,
TF32 like the rest), so **E8W5 is now the only format that still sweeps** — and
there the obstruction is structural, not unwritten (see the comment in
`ops_dispatcher.cpp`). Worked example of adding one, including the two things
that are NOT obvious from the AWQ kernel: `docs/PERF_QWEN35_HYBRID.md` (P4).
Briefly — BLOCK_M must cover a whole prefill tile or the weight is still re-read
per M-tile, and the N-major `[M][K/8]` pack stages the B tile along K per output
row, the opposite way round from AWQ's K-major `[K][M/8]`. The batch=1 GEMV
kernels are UNCHANGED. When extending: gate batching by capability (`requires_ssm_subsystem`
rejects `max_batch_size > 1` and never batches — recurrent state has no rewind,
section 5) and keep new batched kernels numerically equal to the GEMV run per row
(the `*MatchesSingleTokenLoop` / `BatchedAgreesWithGemvRowByRow` parity tests).

**A chunk path with a `for (int t = 0; t < num_tokens; ++t)` loop in it is a defect,
not a design (2026-10, `docs/PERF_QWEN35_HYBRID.md` P6).** Both hybrid chunk
functions had one, each issuing 8–10 launches per token, and together they were
37.8% of prefill at ~4.2 us per launch — pure WDDM launch cost on data as small as
32 floats. The comments called the stages "position-serial"; almost none were.
**Depending on a position is not depending on another token:** RoPE needs its own
row's position, a KV append needs a distinct slot, and attention over
`0..start_pos+t` is the causal mask, not a dependency on token `t-1` having
attended. Rules for the next one:

- **Add a token axis to the existing kernel, on `grid.y`, and take the per-token
  stride from `gridDim.x`.** `grid.y == 1` then IS the decode launcher, every
  offset zero, so there is one body and no second copy to drift. `qg_split`,
  `rope_partial`, `kv_append`, `full_attention_decode`, `split_norm_broadcast` and
  the bf16 GEMV are all done this way.
- **Bitwise is the bar, and `*MatchesSingleTokenLoop` compares BYTES**, not a
  tolerance — a tolerance hides exactly the reassociation these tests forbid.
  Preserve the reduction order by construction rather than hoping: a batched
  warp-per-row FP32 GEMV (`launch_bf16_gemv_batched`) exists precisely because the
  TF32 `launch_bf16_gemm_batched` truncates the activation, and the Gated DeltaNet
  `a`/`beta` feed a recurrence the golden dumps pin.
- **A genuine recurrence gets carried INSIDE a kernel, not across launches.** The
  conv1d ring (`launch_causal_conv1d_chunk`) and the delta-rule state S are the
  only two left in the hybrid prefill path, and both are a closed form over the
  chunk with the state read once at entry and written once at exit.
- **Per-token scatter copies mean the wrong output layout.** Four
  `cudaMemcpyAsync` D2D per token disappeared when the batched kernels wrote
  token-major directly, because token-major is what the consumer wanted anyway.
- Check CTest coverage BEFORE touching a kernel. Six of the nine P6 touched had
  none: `tests/standalone/` is not run by CTest, and an incidental use by another
  suite is not a check. New batched kernels need both bars — vs the single-token
  launcher (exactly) and vs an FP64 reference (to tolerance), because "equals the
  sweep" is self-referential when the sweep was never checked either.

**A batched kernel whose grid is one dimension of the problem will not fill this GPU
(2026-10, `docs/PERF_QWEN35_HYBRID.md` P7 item 1).** `sym_int4_gemm_batched_kernel`'s
grid was `(out_features/64, num_tokens/64)`, and at the prefill tile `num_tokens == 64`
that is `out_features/64` blocks — 64 of the 240 slots a 48-SM part offers for the
4096-wide projections, which measured **54% of the throughput** the 12288-wide ones got
on identical work per block. Split-K on `grid.z` took those shapes 1.78–2.84x and
prefill 1.29x. Rules this established, for the next kernel that needs a bigger grid:

- **Add the slice axis to the existing kernel on `grid.z` and pass the slice width**,
  the same trick as P6's token axis: `gridDim.z == 1` is passed `k_per_split == K`, so
  the un-split path is the old launch verbatim — one body, nothing to drift.
  `SplitKSingleSplitIsBitwiseIdentical` pins that with `memcmp`.
- **Never `atomicAdd` a cross-slice reduction.** It is neither bitwise stable nor
  run-to-run reproducible, and this engine's gates compare logits. Use a
  `[slices, ...]` fp32 partials buffer and a second kernel that sums in a FIXED slice
  order, with `SplitKIsRunToRunDeterministic`-style `memcmp` across repeats pinning it.
  Reassociating an fp32 sum is a tolerance change (here 0.507% → **0.482%** of the logit
  range — *better*, since slice-then-sum is shallow pairwise summation), which is a
  different thing from being non-deterministic and must not be confused with it.
- **The slice count is the launcher's, from the resolved shape and the device**
  (extension pattern #2) — never a `#define` and never per call site, because the count
  that helps one shape hurts another. Calibrate it: `research/perf/sweep_splitk_int4.cu`
  forces every factor on every real shape, and the data killed the obvious rule.
  **Throughput is not monotone in grid size**: 256 blocks into a 240-slot wave measured
  *slower* than not splitting at all, so "grow the grid to one wave" picks exactly the
  worst case. What works is minimizing `ceil(slices * base_grid / sm_count) *
  k_per_slice` with ties going to the FEWEST slices, so a saturated shape keeps the
  bitwise path.
- **Kernel-layer scratch is caller-owned, and the owner is the dispatcher.**
  `src/kernels/` allocates nothing; `LinearDispatcher` holds the partials as a
  `DeviceBuffer<float>` next to the FP8 scale buffer it already owned, allocated in its
  ctor (INIT tier, so it may throw) and **sized once from the device, not per shape** —
  the launcher's own caps bound `slices * T * M` by `grid_cap * kBM * kBN` whatever the
  shape, which is what makes a one-time allocation correct. Pass the capacity too, so a
  short buffer costs throughput instead of corrupting memory.

**Compressed KV (TurboQuant) — ✅ landed (2026-10), as a worked example of the three
extension patterns.** `docs/TURBOQUANT_KV.md`. Worth reading before adding any new cache
format, because it shows where each pattern actually bit: **capability gating** —
`ModelCapabilities::supports_compressed_kv` is a *topology* gate (dedicated gated attention
path + an addressable `head_dim`), while the per-code-width kernel limit is checked against
the REQUESTED bits in `build_and_validate_runtime`; splitting it that way is what let the
refusals name a fix instead of a fact. **Tiered configuration** — five tier-2 knobs
(`compress_kv`, `kv_key_bits`, `kv_value_bits`, `kv_exact_sink`, `kv_exact_recent`) resolve
to `RuntimeConfig::{compressed_kv, tq_*}` with `std::optional` twins in `RuntimeOverrides`;
one override (`tq_recent_tokens = 0`) is deliberately the ONLY way to express a plan tier 2
refuses, which is how a measured cliff becomes a checked invariant rather than a comment.
**Declaration order** — the code/scale/window planes are declared AFTER the fp32
`d_full_k_cache`/`d_full_v_cache` they replace, because the two are alternatives sized from
the same geometry and exactly one is ever allocated. Note where it did NOT follow the plan:
the integration point is `Impl::step_full_attention`, not `IKVCacheManager`, because Qwen3.5's
head_dim-256 layers never reach that interface — when a seam does not cover the path you are
extending, say so in the doc rather than bending the path to the seam.

**Remaining debt this skill tracks:**
- **Error-handling migration is COMPLETE for all production code (Roadmap #2 done,
  2026-07):** `memory_pool`, `paging/`, `ssm/` all converted `CUDA_CHECK` →
  `CUDA_CHECK_THROW` with NO signature cascade (kernels never had `CUDA_CHECK`). The
  pattern, if you add a new subsystem: INIT throws unwind via the ctor's
  `try/catch → release_pools()`-style cleanup (→ `E_OUTOFMEMORY`); lifecycle throws map at
  the `EngineCom` boundary; a rare runtime-path throw propagates up through
  `step_*`/`run_token` into `forward_status`'s noexcept catch (→ status). Teardown stays
  RAW `cudaFree` (nothing may throw in a destructor). The legacy exit()-`CUDA_CHECK`
  survives ONLY in test fixtures' `CudaVector` + `src/experiments` — leave it (dying loudly
  is fine in test code).
- **RAII migration (Roadmap #3) still pending** for the raw device pointers in
  `memory_pool` / `paging/` / `ssm/`: migrate them to `DeviceBuffer<T>` (or an RAII
  equivalent for non-buffer resources like streams/events) when you next touch each,
  shrinking the hand-maintained `release_pools()`/destructor free-lists. Update CLAUDE.md
  row #3 as subsystems land.
- Sanitizers (Roadmap #10, idea): ASan for the CUDA-free agent stack first; UBSan/TSan
  via a clang-cl or Linux CI lane. (Note: the MSVC ASan runtime shipped with toolset
  14.34 crashes in its own init — `Symbolizer::PlatformInit`; use a 14.4x runtime.)
</evolution_protocol>
