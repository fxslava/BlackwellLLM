# Architecture closure checkpoint

Engine `109879e` and Golden `51434b8` were clean local develop checkouts before work. The architecture and test freeze is `1177e9d`. The reviewed source pair is Engine `1bc892e` and Golden `e2da368`. The reports follow the source commits. No protected worktree or model changes, network publication, public Q4 factory, context extension or new default dependency.

**Stop at the Wave 2 exit gate.** Independent review approved the scoped subsystem changes for local verification. Global admission remains unsafe to implement against the current contracts. There is no process ledger, reservation API or resource-manager facade in this checkpoint. Keep the existing single-owner session and guarded local CLI. See the [dependency diagram and ADRs](develop-contracts.md), [acceptance matrix](../testing/develop-acceptance.md), [chat guide](../CHAT.md), [inference API](../INFERENCE_API.md) and paired Golden `WAVE2_RESULTS.md`.

## What changed

| Source | Implementation and boundaries |
|---|---|
| `inference_config.cpp`, `q4_tuning.h`, `include/blackwell/inference_config.h`, `src/apps/main.cpp` | Check explicit limits before initializing CUDA. Resolve placement, host capacity, workspace, allowances and pinned staging in a temporary plan. Apply constrained slot sizing against free VRAM. Keep the existing opt-in and separate requested overrides. |
| `q4_weights.cpp/.h`, `q4_ngram.h`, `q4_inference.cpp` | Compute BF16 bytes from one schema, check allocated size and validate contiguous PLE layout. Round hybrid residency to whole tagged slots. Reuse 147456 bytes for sorting and batch staging. Release reader handles and record offsets once the CLI finishes preload. Golden can retain them for verification. |
| `kv_pages.h`, `q4_cache.h` | Admit store and descriptor budgets together. Preserve versions and lock live capacity snapshots. Check tile admission before status DMA and completion before reading the result. Reuse immutable RAM prefix staging only on consecutive same-layer original reads within a tile. Retain the single stream and the original BF16 representation. |
| `moe_policy.h`, `moe_storage.cpp/.h`, `q4_offload.h` | Advance generations per real row. Validated membership masks drive last-use age and frequency. One physical migration per distinct demanded ID per layer, at most eight IDs per batch. Count saved demands separately. Existing leases, rollback, event ordering, fallback, slot caps and soft protection remain. |
| `operation_cancelled.h`, `q4_generation.h`, `q4_team.cpp`, `q4_cpu.h`, `q4_hybrid.h`, `q4_transport.h` | Propagate the caller stop token. Distinguish cancellation from worker, producer and drain errors. Collect sibling futures even on failure. Retain bounded persistent teams and expose team workspace and job counts. |
| `q4_state.h`, `q4_session.h`, `q4_forward.h` | Single transactional state publication for either row-wise or layer-major execution. Poison failed resets and drains. Use the existing 8 MiB scratch and shared operator implementations. Batch HC, router, shared projections and actual expert GEMMs. Preserve ordered PLE, GDN, attention, BF16 scatter and per-row logits. GPU-only opt-in, chunk 2–8, paged BF16 arithmetic. Scalar decode and single-row tails remain explicit. |
| `tests/validation/test_{embedding,inference_session,moe_storage,q4_pages}.cpp` | Extend existing synthetic suites. Test one-byte deficits, worker and placement constraints, actual vs planned PLE storage, cancellation, invalid masks, age and frequency, one-slot pressure, retained versions, staged reuse and failed publication. |
| Golden `tests/integration/q4_{decoder,lifecycle}_stage.h`, `scripts/q4_cli.py` | Reuse the decoder and CLI fixtures for exact per-row logits, failed-tile retry, conversation replay and a separate performance selector. No changes to native references. |

The source review found no new circular dependency in these changes. The composition layer knows the execution plan. The cache owns migration and retirement. The policy ranks eligible records. Grouped and scalar paths share the same quantization, GEMM, stream ordering and state transaction. Grouped dispatch validates each complete route before partitioning. Reuse ends at the physical layout boundary for GQA versus QSA. There is no general task framework or extra kernel dispatch layer. Open duplication includes independently sized dense buffers and budget slack outside exact pool sizing.

## Verification record

Use [the existing environment](develop-verification.md) and [build commands](develop-chat.md) in both local checkouts. All Engine logs below are ignored files in `out/`. Check both Release CLIs with `--help`. Keep GPU runs serial.

| Check | Starting pair | Reviewed source |
|---|---:|---:|
| Default Release validation, integration | 257, 13 | 257, 13 |
| Draft Release validation, integration | 318, 13 | 321, 13 |
| Compute Sanitizer memcheck, synccheck | Not rerun at start | 40, 37 with zero errors |
| Host MSVC ASan | Not rerun at start | 77 passed |
| CPU offload, CUDA offload and migration repeated | Not rerun at start | 17 × 10 passed |
| Golden CrossShard with XML CPU marker | 1 passed, three ISAs | 1 passed, three ISAs |

Logs use `wave1-` and `wave2-` with `{default,draft}-{build,help,validation_tests,integration_tests}.log`. The ASan build is RelWithDebInfo with both C++ and CUDA host instrumentation. Use the existing filter plus `InferenceChat.*`. See `wave2-asan.log`, `wave2-{memcheck,synccheck}.log` and `wave2-repeat.log`. No skipped or empty filter counted. Compute Sanitizer covered synthetic GPU tests. The connected grouped model run used regular Release. Default cache confirmed OFF with an empty Golden path. Draft cache confirmed ON with the paired checkout. Both used SM120 real code.

## Continuation order

1. **Dense sizing.** Trace `VRAMArena` weight and dynamic pools, pinned mirrors, spill/hibernate and wake, layer scratch, activation capacity, conditional `engine_impl.h` buffers and KV layouts. Build checked phase estimates from the actual allocation formulas. Exercise exact and one-short limits, every injected partial allocation and wake failure in the existing pool tests. Preserve dense model admission and Qwen3.5 text replay.
2. **Measured coverage.** Bound header and tokenizer metadata and count real loader, stack, event, producer, driver and allocator overhead. Record utilized scratch high water at the owner. Reconcile estimates with actual payload on load, prefill, decode, reset and recovery. No budget credit for an unused slot in a physically reserved pool.
3. **Lifetime.** Define the final release point for retained host records and page arenas. Verify leases outliving reset and teardown. Separate an immutable weight owner from preload state before sharing. Validate identity, device, representation and final-reader release. Share no mutable cache or decoder state.
4. **Failure and contention.** Add deterministic drain and replay faults, retry versus poisoned-owner tests, full partial-construction fault coverage and simultaneous admission probes. Obtain renewed independent approval of each resource contract. Only then open Wave 3. Use the contract record for reservation rollback, cancellation, shared attribution and idle reclamation. Verify real release before redistribution and avoid any hot-path lock.
5. **Independent acceptance.** Preserve the native and quality failures in Golden. Run fresh independent, native and same-policy campaigns before broad numerical approval. Continue to profile per-row attention, logits, activation gather and fixed staging costs independently.

## Gate decisions

GO below is limited to the tested development scope. A NO-GO bars the broader claim even if a related control passed.

| Gate | Decision | Evidence or blocker |
|---|---|---|
| SOLID architecture | GO for local changes | Independent source review and acyclic changed dependency graph. No engine-wide certification. |
| DRY | GO for common operations | One text schema, PLE layout, migration owner and tile commit. GQA stays native pending layout and lifetime proof. |
| Subsystem isolation | GO for changed paths | Dedicated storage, policy, reader, worker and operator tests. Typed narrow interfaces, no service locator. |
| Resource accounting | NO-GO | Q4 planned totals, occupancy and payload counters available. Dense phases and process attribution remain incomplete. |
| Memory pressure | NO-GO globally | One-byte-short limits, eviction, retained pool exhaustion and retry passed. Concurrent process reservations and redistribution do not exist. |
| Expert residency | GO for tested policies | One-slot fault and cancellation controls, protection, mask bounds and repeated suites. No DSV2 branch changes. |
| Attention | GO for covered paths | GQA, gated full, QSA and original-only continuation checks. No interchange of incompatible page formats. |
| Prefill | GO for opt-in GPU path | Real multirow layer traces and bit-exact 21-row comparison. 1309 physical demands and 1251 coalesced on first tile. No hybrid batching claim. |
| Scheduling | GO for existing policies | Repeated CPU/GPU suites and CLI first, GPU, dynamic replay. The policy does not predict future experts. |
| Configuration | GO for session constraints | Hardware-independent plans, CLI guard and exact pressure checks. Automatic 440 at 7300 MiB, explicit 128 retained and 1024 rejected. |
| Lifecycle | NO-GO for complete closure | Cancellation, injected failure retry, reset and conversation replay passed. Exhaustive failed-drain and partial construction coverage remains open. |
| Compatibility | GO for covered scope | Default and draft suites, Qwen3.5 text replay and shared MoE storage. Parallel DSV2 worktree and real DSV2 deployment untested. |
| CLI | GO for local chat | Both help commands, default refusal, sparse serve refusal, controlled stream interruption, exact token replay and reset. |
| Performance | GO only for measured workload | Warm median 1960.652 to 1419.670 ms on one 28-token GPU prompt. No broad release or throughput approval. |
| Quality and native parity | NO-GO | Inherited 5/7 tasks, 21/21 native rows failed, independent router discrepancy and INT8 p16 difference. No new full native campaign. |
| Wave 3 and release | NO-GO | Keep release guards. Resume with the four resource prerequisites above and obtain a fresh review before facade implementation. |
