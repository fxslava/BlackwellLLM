# Session A handoff · Wave 3 review and Golden Wave A

For the current private short-context checkpoints, guard decisions and
next-session evidence, start with [the Q4 handoff](qwen4-drafts.md).
The Session A record below is historical.


`D:\Projects\BlackwellLLM-MoE` · `codex/qwen-moe` · HEAD `88f1291`. All Session A changes are uncommitted. No running Session A builds or tests. No production engine changes.

## Wave 3 review

Independent source and [Wave 2](orchestrator-handoff-wave2.md) log review only. `out/stage4.log` and `stage8.log` record 2/2 per depth, worst hidden relative L2 `9.87249e-7` and `1.33745e-6` for four tokens. Sparse activations, routing and accumulation stay FP32 with BF16 weights. Dense defaults remain unchanged. The five absent dense Qwen3.5 `l0_*` probes are optional telemetry. The logged one-slot sequential/chunked evictions were 127/111 and 255/219. No fresh GPU parity run.

**Open review findings, recorded here only**. No separate tickets or fixes for these three.

- `src/core/moe_storage.cpp:42–52` and `moe_slice.cpp:99–111` check individual ranges without ruling out cross-layer or resident/expert overlap per shard.
- `src/core/paging/paged_kv_cache.h:104–126` can leak earlier raw device allocations if `SequenceManager` construction fails.
- `src/kernels/rmsnorm.cu:95–96` declares restricted input/output pointers despite in-place Q/K calls in `src/core/engine.cpp:777–780,1554–1558`. Compiler aliasing risk remains unverified at runtime.

[Text-only template discovery](../issues/qwen-moe-chat-template.md) remains resolved. Public CLI/COM creation still rejects partial MoE generation before `READY`. No public ABI change identified. [Interactive CLI history](../issues/qwen-cli-history.md) may retain thinking tokens and omit a newline. Runtime reproduction pending. [GUI matrix](../issues/qwen-gui-runtime.md) remains open for playground, overlay, bridge and agent paths including cancellation, low memory, stub and dry run.

## Golden and weight-free build

- `D:\Projects\BlackwellLLM-Golden` is a separate local Git repository. Session A created `.gitignore`, `README.md`, `scripts/generate_qwen36_moe.py`, `scripts/check_prefix.py` and `tests/integration/test_qwen36_moe.cpp`. These are untracked. The sibling also contains an unrelated DSV2 script. Leave it untouched and avoid blanket staging.
- Extracted existing Qwen3.6 prefix cases and CPU reference. Copied and byte-compared 112 files under `dumps/qwen36_moe_{4,8}` (38 + 74 including manifests). Offline fixture inspection passed. Originals retained. Release `golden_tests` built and discovered all four cases. New row-level comparisons, hash checks against actual model metadata, effective slots and post-init headroom have **not** been verified against weights.
- `core-release` configured offline with local dependency overrides. Clean `out/build/core-Release` Release builds of `validation_tests` and `integration_tests` succeeded. The selected 19 CPU checks passed there and in `x64-Release`. The latter listed 13 synthetic integration cases. Discovery alone does not establish a pass. Both caches now have Golden path empty, legacy parity and Silero off, FetchContent disconnected. Legacy Release builds also succeeded. No four-prompt GLM run.
- Ignored evidence in `out/wave4-*.log` includes `wave4-preset.log`, `wave4-preset-build.log`, `wave4-cpu.log`, `wave4-discovery.log` and `wave4-recheck.log`. [Migration and cleanup inventory](../testing/golden-migration-plan.md) covers Waves B/C, which remain pending. No tracked files deleted. [Qwen4 metadata review](../testing/qwen4-metadata.md) records NVIDIA revision `00b1f612ea8c24739c2fc38d010d92ce54349e22`, tokenizer layout, hyper-connections, indexer, PLE n-gram parts, MTP and per-expert NVFP4 names. No snapshot, tensor inspection or support claim.

## MoE worktree · git status --short

```text
 M .claude/skills/build-and-test/SKILL.md
 M .claude/skills/engine-extension/SKILL.md
 M .claude/skills/golden-dumps/SKILL.md
 M .gitignore
 M CMakePresets.json
 M docs/issues/qwen-moe-chat-template.md
 M scripts/generate_qwen35_dumps.py
 M tests/CMakeLists.txt
 M tests/integration/live_tracker_engine_test.cpp
 M tests/integration/test_audio_pingpong_pipeline.cpp
 M tests/integration/test_qwen3_5_hybrid_integration.cpp
 M tests/validation/test_tiktoken_tokenizer.cpp
?? docs/handoffs/orchestrator-handoff-qwen4.md
?? docs/issues/qwen-cli-history.md
?? docs/issues/qwen-gui-runtime.md
?? docs/testing/
```

The two linked testing documents are the contents of `docs/testing/`.

## Isolation

Leave `D:\Projects\BlackwellLLM` on `wip/e8-uncommitted` (`2177daa`) untouched. Existing build configuration references its cached dependency sources as read-only inputs. Session B owns `codex/dsv2-exclusive-offload`. `F:\AI\models\` is read-only. No model downloads, edits or deletions. No new integration tests by default in core. New unit tests only for MoE components. GLM-4 four-prompt baseline stays on demand. Work stopped at the user's request.

## Development consolidation

Resume from the local develop pair in
[the development handoff](develop-qwen4.md). The previous Qwen4 and
QSA branches remain historical checkpoints. Do not merge the divergent
CPU or prefetch tips into the consolidated branch. The current backlog,
source evidence and release blockers are recorded in the
[source audit](develop-audit.md).
