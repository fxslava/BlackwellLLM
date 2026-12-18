# Qwen text clients need live runtime verification

**Open · verification gap · proposed owners** Playground and overlay maintainers, with the engine contract guardian. The [text-only template issue](qwen-moe-chat-template.md) remains resolved for the tested tokenizers.

## Evidence and risk

The Wave 2 cache disabled `BUILD_AGENT_PLAYGROUND` and `BUILD_POC_OVERLAY`. Syntax checks, a CLI refusal and the COM tokenizer probe do not exercise a live UI, event loop or cancellation. No GUI failure has been reproduced. The missing evidence is the reason for this ticket.

Inspect `src/tools/playground/playground_server.cpp:277–303`, `src/tools/poc_overlay/translation_service.cpp:410–425` and `live_translation_tracker.cpp:420–476` at `88f1291`. The bridge and agent callers also need runtime checks when initialization fails. Do not mark the UI ready just because a tokenizer loaded.

## Reproduction and closure

Use a separate GUI-enabled build and approved local inputs. Record commit, runtime options, device memory, event order, screenshots or redacted logs and actual outcomes per caller. Start clean for each row.

| Caller and mode | Action | Expected result | Observed |
|---|---|---|---|
| Playground and overlay, supported dense Qwen text | Submit Unicode, then a second turn. Compare token IDs with a fresh template rendering including both cue modes | One cue per turn, valid UTF-8, no prior hidden reasoning, correct stop handling | Pending |
| Both apps, partial Qwen3.6 | Select the prefix-only directory and try to start | Visible unsupported generation error, no ready state, fabricated reply or stale active backend | Pending |
| Live tracker and bridge | Edit a prompt across a token boundary, cancel, retry and switch session | Capability-gated replay for hybrid history, no stale output or leaked state | Pending |
| Apps and agent, low memory or offload error | Exercise the existing failure doubles, then retry with a supported setup | Predictable error, recoverable session, no silent precision or context change | Pending |
| Apps and agent, stub and dry run | Exercise startup, request, abort and shutdown | Explicit mode reporting, no claim of generated text on dry run | Pending |

Until verified, use the existing COM probe for tokenizer behavior and a supported checkpoint for generation. Keep unsupported MoE generation disabled. Reuse existing harnesses and attach results for each row before closure.
