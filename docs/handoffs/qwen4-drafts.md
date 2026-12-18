# Session Q4 · private operator drafts

Verified source pair `(a8be937, 658b5e5)`, synthetic suite `(a8be937, q4-synthetic-v1)`. The engine and Golden branches are both `codex/qwen-moe`. Public generation remains blocked. [Session A](orchestrator-handoff-qwen4.md) is the historical starting state. Its dirty inventory was checkpointed locally before draft writes.

## Checkpoints

| Engine | Golden | Boundary |
|---|---|---|
| 88f1291 → c5858c5 | 02428aa | Original 17 engine paths and five Wave A source/documentation files. Golden's unrelated untracked DSV2 script remains outside Git. |
| 89a1fcd | q4-synthetic-v1 | Joint ranges, constructor rollback, norm aliasing and Q4 schema rejection checks |
| 30ea684 | q4-synthetic-v1 | Audit corrections for block table capacity, page ownership and router aliasing |
| a8be937 | 658b5e5 | All five private drafts, validation extensions, external synthetic reference cases |

No pushes, downloads, model reads, public headers, application or UI changes. The existing disconnected build uses local dependency source overrides read-only. Work and generated build output stayed in the MoE and Golden trees.

## Freeze and dispatch

Architect, test-auditor and frontend review approved private synthetic work only. The runtime allowed three concurrent workers. The first three rows launched together, followed by lookup and decoder as capacity became available. All operators are internal. `BLACKWELL_Q4_DRAFTS` defaults off. No engine integration case or unit file was added.

| Owner and source | Frozen contract | Existing engine validation harness |
|---|---|---|
| draft-nvfp4-gemm · kernels/q4_gemm | Contiguous byte views. FP32 X[M,K] times transposed E2M1 W[N,K/2], low nibble first. Positive FP32 input, global and [N,K/16] multipliers. FP32 sums and Y. Caller stream. Read invalid-scale status after completion and before consuming Y. | test_moe_ffn |
| draft-moe-router-offload · core/q4_offload | Existing FP32 router, 1 ≤ k ≤ E ≤ 1024. Lower ID wins ties. Reject the entire invalid row. One complete aligned gate/up/down record including scales per (layer, expert). Exclusive pageable RAM or GPU ownership between transfers. One transient pinned record. Idle LRU, default-stream consumer drain, cancellation and retry. | test_moe_router, test_moe_storage |
| draft-norms-rope-mix · kernels/q4_mix | Element counts. FP32 rows, BF16 weights, explicit norm offset, existing double sum of squares. Exact in-place or disjoint. Even partial half-split RoPE leaves suffix intact. FP32 [4,4] × [T,4,H] into disjoint output on the default stream. No implicit residual join. | test_rmsnorm, test_rope |
| draft-ngram-lookup · core/q4_ngram | Explicit part and row, same-handle extent validation, unaligned binary range read up to 1 MiB. Two previous IDs per sequence, rewind from retained prefix. | test_embedding |
| draft-decoder-glue · core/q4_decoder | Plan only. Contiguous layer completion commits a chunk. Cancel discards pending progress. Reset returns to zero. No logits or model dispatch. | test_moe_config |
| Lead · core/moe_storage, moe_slice, paging/paged_kv_cache | Per-physical-file half-open ranges across resident tensors and expert layers. Pool setup rolls back after each of five device operations and two pinned allocations. Reject over-capacity prefixes, append and upload. Preserve references on exhaustion. | test_moe_config, test_offload_pool |

The planner accepts caller-estimated byte bounds. Include KV, indexer, PLE, scratch with state and allocator slack, resident weights and two four-stream FP32 buffers. Reserve at most 16 slots and 96 MiB of expert VRAM, with at most 96 MiB pinned. Cap planned device use at the smaller of 9 GiB and free minus 1,536 MiB, saturating at zero. Count the cold host bank, staging, metadata and other host costs within the caller's RAM budget and 64 GiB. Validate actual free memory before and after future model initialization. The standalone cache does not enforce the whole-engine budget.

## Verification on RTX 5070

Release, SM 120, VS 2022 toolset 14.43.34808. Exact commands and maintenance rules are in [q4-test-maintenance](../../.claude/skills/q4-test-maintenance/SKILL.md) and [golden-dumps](../../.claude/skills/golden-dumps/SKILL.md#q4-orchestration-only). All logged rows below use `(a8be937, 658b5e5)`. Paths are local ignored artifacts in MoE.

| Scope | Passed | Evidence |
|---|---:|---|
| Draft CPU selection including 9 Q4 cases | 37/37 | out/q4-final-cpu.log |
| Draft GPU selection including 8 Q4 cases | 21/21 | out/q4-final-gpu.log |
| Existing synthetic integration label | 13/13 | out/q4-integration.log |
| External CPU dequantized dots vs GPU, layer seeds 0/1/3 and distinct expert slices | 3/3 | out/q4-golden.log |
| Restored default CPU and GPU selections | 29/29 and 14/14 | out/q4-default-cpu.log, out/q4-default-gpu.log |

Build records are in `out/q4-audit.log` and `out/q4-default.log`. Earlier initial logs predate the final decoder and RMSNorm selections. The restored core-Release cache has drafts, legacy parity and Silero off, Golden empty and FetchContent fully disconnected. Zero Golden cases discovered in the restored configuration. Shared paged-KV safety tests remain active. No full validation sweep, sanitizer, timing, PTX tuning or model parity run.

## Follow-up

[The bounded range gate](../testing/qwen4-metadata.md#nvfp4-range-gate) at `(132c249, c03c154)` supersedes the original header and sampled weight blockers below. Keep the remaining model and public gates closed.

## Stop gates at the draft checkpoint

- The shallow audit found no new shared-memory bank conflict pattern. The draft GEMM and mix use no shared tile. The norm reuses the existing warp reduction. This was source inspection. Status and view lifetimes still require the caller to honor the declared stream. No multi-stream offload support or device-fault recovery claim.
- [Metadata](../testing/qwen4-metadata.md) identifies an export only. Independent arithmetic checks cover the chosen synthetic encoding. Actual headers, shapes, padding, nibble order, scale direction, activation quantization and group axis remain unverified. Golden alone owns real layouts, reference outputs, dumps, weights and heavy comparisons.
- Require an independently validated slice spanning PLE and the first full-attention indexer. Establish layer numbering, n-gram hashing and FP8 scales, index selection/cache replay, HC injection, stream order and collapse, MTP omission, split-prefill, rewind, reset and one-slot equivalence. No actual model fit or throughput claim.
- Keep the config whitelist and runtime MoE refusal, internal prefix without logits, COM failure with null output and CLI refusal before READY. No template registration. Verify both stops 248046 and 248044, Unicode, newline, both thinking cues, prior reasoning removal, cached vs replayed history and COM UTF-8 sizing in Golden or the appropriate frontend harness. [CLI history](../issues/qwen-cli-history.md) and [playground, overlay, bridge and agent verification](../issues/qwen-gui-runtime.md) remain open including low memory, cancellation/retry, stub and dry run. Public entry points received static review only.
