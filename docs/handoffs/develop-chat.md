# Local text inference handoff

The Engine commit containing this handoff extends develop from 45966a2 and pairs with Golden `51434b8034d0235ab7bb5a9b5c8bfd73597608d0`. Use the [chat guide](../CHAT.md) for the application API, launch commands, effective configuration and tuning matrix. Golden `CLI_RESULTS.md` records transcripts, timings, executable hash and opt-in reproduction.

**GO for local experimental chat.** Keep Qwen4 private to opt-in in-process sessions. The default configuration still builds without weights and with drafts OFF. The public dense model factory, DLL, service, bridge and GUI have no new Qwen4 admission. The Qwen4 ceiling remains 384 total positions. No changes were made to model storage or numerical thresholds.

## Contract and independent review

- [Configuration](../../src/core/inference_config.cpp) inspects the checkpoint, checks architecture and resource constraints and resolves the effective plan. It reuses dense runtime validation and the existing Qwen4 migration planner. Only unpinned expert slots and CPU teams adapt to hardware. No trial inference or policy search occurs.
- [Session](../../src/core/inference_session.cpp) owns the immutable plan and one backend. The user-facing [header](../../include/blackwell/inference_session.h) exposes synchronous token callbacks with borrowed, provisional bytes. A stop token is the cross-thread cancellation mechanism. The owner thread alone may operate on the session. Dense cancellation invalidates cache reuse and rebuilds from committed history on the next turn.
- [Qwen4 adapter](../../src/core/q4_inference.cpp) keeps the tokenizer, text weights, PLE reader, decoder state and expert bank alive through generation. The [checkpoint reader](../../src/core/q4_weights.cpp) checks the selected tensor shapes, dtypes and physical ranges before uploading BF16 weights. Both the CLI and the Golden decoder fixture consume this reader. The independent Python references remain separate. The session checks expert residency, pinned staging and remaining VRAM after allocation.
- Cancellation in the Qwen4 trace or provisional callback unwinds through the existing decoder rollback and replay path. A replay error propagates as an exception. Only successful turns advance the committed conversation. The CLI controls input, display and cancellation without owning streams, cache pages or expert scheduling.
- The architect and independent reviewer approved the final source for local development. Review found inaccurate dense layer reporting, sparse MoE availability, ignored dense manual tuning and an impossible prompt budget that could reach weight loading. Resolution now caps finite GPU counts at model depth, reports unavailable MoE, rejects unsupported manual tuning and checks the actual system text plus a minimum nonempty user turn before constructing weights. Actual requests still undergo full token admission.
- Review also identified a duplicate engine risk from linking the DLL and object library together. [CLI linkage](../../src/apps/CMakeLists.txt) now keeps the dense serve adapter local and links one engine. The draft executable's dependency list contained ICU, DirectStorage, D3D12 and Kernel32 only. No DLL API or descriptor changes were needed.

## Regression record

Use the [existing build setup](develop-verification.md#reproduce-the-build) for MSVC 14.43.34808 and CUDA 13.2 SM120. These checks used Release builds of the affected targets. Run from the Engine worktree.

```powershell
foreach ($mode in 'default','draft') {
    $targets = @('blackwell_llm','validation_tests','integration_tests','blackwell_core')
    if ($mode -eq 'draft') { $targets += 'golden_tests' }
    cmake --build "out/$mode" --config Release --target @targets --parallel 5 -- /p:VCToolsVersion=14.43.34808
    if ($LASTEXITCODE) { throw "$mode build failed" }
    foreach ($suite in 'validation_tests','integration_tests') {
        & "out/$mode/tests/Release/$suite.exe"
        if ($LASTEXITCODE) { throw "$mode $suite failed" }
    }
}
```

| Configuration | Validation | Integration |
|---|---:|---:|
| Default, drafts OFF, no Golden | 257/257 | 13/13 |
| Drafts ON with Golden | 318/318 | 13/13 |

Four new synthetic chat cases cover dense setup, sparse refusal, invalid requests and the Qwen4 metadata/build guard. One additional draft test exercises automatic sizing and pinned constraints. Existing public rejection and lifecycle controls remain in the full runs. The real Golden decoder lifecycle test passed exact same-policy recovery. The CLI passed instruction and UTF-8 replay with CPU-first, GPU and dynamic scheduling, live Windows Ctrl+Break, callback cancellation, overflow, continued chat, reset, advanced RAM-backed INT8 execution and dense Qwen3.5 text generation. The targeted console test did not simulate a physical Ctrl+C keystroke.

## Remaining limits

The two-turn BLUE recall probe passed. It does not change the [pre-existing release decision](develop-qwen4.md). The prior native replay failed 21 of 21 parity rows and generation passed 5 of 7 tasks. Dialogue capitalization and fenced JSON still require investigation. This patch did not repeat the full native quality study, sanitizer campaigns or performance benchmarks. Keep the [existing backlog](develop-audit.md), including aggregate admission across sessions and transfer overhead. The reported byte budgets are per-session planning estimates. No long-context, multimodal, concurrent-session or public release approval follows from these checks.
