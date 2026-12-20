# InferenceSession for draft Qwen4

Use the in-process C++20 interface for one text conversation. Build Engine with `BLACKWELL_Q4_DRAFTS=ON`. The default remains OFF. This path works with `BLACKWELL_QSA_RESEARCH=OFF` and needs no Golden artifacts. The public COM factory, dense serving protocol and model release gates are unchanged. [Session capacity](../qwen4/README.md) defaults to 4,096 positions, including template tokens, prior turns and generation.

## Quick start

[session_example.cpp](session_example.cpp) is a complete example. Its two arguments are a read-only model directory and either `auto` or `wide`. Both variants request GPU experts. The explicit variant requests a 128-row maximum, logical chunks of 192 and replicated demand loading. Each example submits two turns, checks cancellation, prints the effective plan and actual execution width, then resets.

From Engine root, use a VS 2022 developer prompt to type-check the example against the public headers.

~~~powershell
cl /nologo /std:c++20 /EHsc /Iinclude /Zs docs/wave4/session_example.cpp
~~~

For an in-tree application, link the application's existing CMake target with `target_link_libraries(your_target PRIVATE blackwell_core_obj)` and use `blackwell_copy_dstorage_dlls(your_target)` as in [the CLI target](../../src/apps/CMakeLists.txt). Keep CUDA runtime libraries available. The example is caller source, with no new shipping executable or exported DLL entry point.

## API surface

The following declarations are in namespace `blackwell`. See [inference_config.h](../../include/blackwell/inference_config.h) and [inference_session.h](../../include/blackwell/inference_session.h) for definitions.

~~~cpp
ModelInfo inspect_model(const std::string& model_dir);
EffectiveConfig resolve_chat(const ChatOptions& options);
std::string describe(const EffectiveConfig& config);

using TokenStream = std::function<void(uint32_t, std::string_view)>;

class InferenceSession {
public:
    explicit InferenceSession(ChatOptions options = {});
    ~InferenceSession();
    InferenceSession(InferenceSession&&) noexcept;
    InferenceSession& operator=(InferenceSession&&) noexcept;
    InferenceSession(const InferenceSession&) = delete;
    InferenceSession& operator=(const InferenceSession&) = delete;

    const EffectiveConfig& effective() const;
    size_t position() const;
    GenerationResult generate(std::string_view user, const TokenStream& stream = {},
                              std::stop_token stop = {});
    void reset();
    // Private implementation omitted.
};
~~~

* `inspect_model` reads metadata. `ModelInfo` includes the architecture, Qwen4 flag, availability, context limit and capabilities. A recognized checkpoint may be unavailable in the build.
* `resolve_chat` validates the request and computes a resource plan. It can query CUDA and Windows memory. It reserves no memory for a future constructor. Check `session.effective()` for the actual plan after admission. The reference borrows session state. `describe` renders the plan including fallback, attention, expert policies and byte estimates.
* Construction creates the tokenizer, loads weights, configures PLE storage, reserves state, preloads experts and checks device headroom. It can reject a system prompt or generation reserve that leaves too few positions for even the shortest user input.
* Each session owns its conversation and resources. Use it from its owning thread. Never re-enter generate or reset from the stream callback. A separate thread can request cancellation. Move only while idle. Operations on a moved-from object throw. Keep the session alive until the operation returns.

## Inputs and precedence

| Field on ChatOptions | Meaning for Qwen4 |
|---|---|
| `model_dir`, `system_prompt` | Model root and optional system message. Initial encoding includes the fixed reasoning-off instruction. |
| `request` | `InferenceConfig`. Chat defaults to automatic total context, greedy temperature 0 and top-p 1. Context must resolve to 4–1,048,576 with GPU wide mode required above 4,096. One non-branching text sequence. |
| `max_new_tokens`, `top_k`, `seed` | 64, 20 and 0 by default. Reserve the entire positive generation maximum at each call. Top-k must be 1–248320. A positive temperature uses per-call seeded top-k and top-p sampling. |
| `preference`, `execution` | Balanced by default. Performance selects dynamic scheduling when no execution or schedule is specified. Quality requires BF16 arithmetic and excludes INT8 decode. |
| `autotune` | Defaults true. May size unpinned expert capacity and CPU teams against available resources. Explicit counts are binding. |
| `ram_bytes`, `vram_bytes`, `pinned_bytes` | Optional upper bounds in bytes subject to engine caps and physical availability. |
| `overrides` | Dense runtime overrides are separate. Qwen4 rejects unsupported dense controls, including split-K, compressed KV and dense layer placement. |
| `q4` | `Q4Overrides` below. Dense models reject Qwen4 controls. |

| Field on Q4Overrides | Accepted values and dependencies |
|---|---|
| `schedule` | `Execution::cpu_first`, `gpu`, `dynamic`. Overrides `ChatOptions::execution`, which overrides the preference default. CPU-first and dynamic require AVX-512F/DQ and serial prefill. |
| `teams`, `threads` | CPU-capable scheduling only. Default request four teams of one worker, at most six workers and within hardware capacity. |
| `arithmetic`, `kv` | `ArithmeticMode::bf16` defaults to `KvStorage::gpu`. `ordered` requires `legacy`. Other inherited storage values are `ram`, `gpu_int8`, `ram_int8`. Wide prefill uses original BF16 with GPU or managed RAM KV. |
| `ple` | `PleStorage::hybrid` by default, also `ram` or `ssd`. |
| `slots`, `protection` | 1–1024 physical expert slots, default request 1024. Protection depth 0, 1 or 2, default 1. |
| `prefill_mode`, `prefill_width`, `chunk` | `PrefillMode::automatic`, `serial`, `small_batch`, `wide`. See [execution](execution.md) for sizing and automatic selection. Width is a physical ceiling. Chunk bounds scheduler input. |
| `batched_prefill` | Existing small-batch switch. Requires GPU experts and paged BF16 arithmetic. Do not combine with mode or width. |
| `residency` | `ExpertResidency::automatic`, `exclusive`, `replicated`. Replicas require GPU scheduling. |
| `transfer` | `ExpertTransfer::automatic`, `demand`, `eager`, `late`. Streaming requires replicated wide execution, chunk above eight and more than 512 slots. |
| `kv_slots`, `kv_async`, `dynamic_budget` | [Managed RAM](../wave5/KV_PAGE_OFFLOAD.md) only. Elastic budgets require replicated demand. |
| `attention_backend` | [Reference, SIMT, automatic or explicit Tensor Core](../workspace/TENSOR_CORE_ATTENTION.md) |
| `diagnostics` | Defaults false. Enables per-turn timing and counter fields. |

`EffectiveConfig` carries the model, normalized request, context, sampling choices, tuning settings and backend-specific plan. Qwen4 populates `q4` with a `Q4Plan`. Its resolved mode, width, chunk, schedule, teams, threads, slots, protection, arithmetic, KV, PLE, residency, transfer and fallback are fixed for the session. `ple_bytes`, host/device workspaces and allowances, planned RAM/VRAM/pinned bytes and their respective budgets are planning quantities. A successful construction still depends on contemporaneous physical memory.

## Turns, sampling and failures

`generate` takes a nonempty UTF-8 user message. The backend formats either an initial prompt or a continuation suffix, then checks the remaining context including the generation reserve. A continuation preserves committed history and closes an unfinished assistant message as needed. The caller supplies only the new message. Width can change as a consequence of suffix length. To change the configured plan, construct a different session.

The decoder checks finite logits before selection. Greedy ties use the first maximum. A positive temperature uses top-k with token-ID tie breaks, nucleus truncation and the configured seed. Every selected token advances the decoder, including EOS (248044 or 248046). Only visible tokens reach the synchronous callback. The borrowed view can contain part of a UTF-8 character. Copy bytes during the callback if needed. Streamed output is provisional until the turn commits.

A pre-requested stop returns a cancelled result. A stop during active computation unwinds provisional page, activation and recurrence state. If prior tiles have committed within the failed turn, generation resets and replays the previously committed prefix without callbacks. Replay preserves decode versus prefill boundaries. A successful cancellation returns `cancelled=true`. Callback exceptions propagate after rollback. Discard provisional output in either case. Cancellation may take time while transfers drain and history replays. If draining or restoring fails, treat the session as unavailable and rebuild it.

Invalid options or empty input can raise `std::invalid_argument`. Context overrun can raise `std::out_of_range`. Allocation, I/O and GPU failures are exceptions. `position()` counts committed positions, including EOS. `reset()` clears conversation state. Recreate the session for a controlled cold expert pool.

## GenerationResult and diagnostics

| Fields | Interpretation |
|---|---|
| `prompt_tokens`, `generated_tokens`, `text`, `eos`, `cancelled` | Newly ingested template and user token count, visible output token count, concatenated output bytes and terminal flags. |
| `prefill_ms`, `decode_ms` | Always reported on success. Timing starts after prompt formatting. Prefill ends when the final prompt transaction returns. Decode includes selection, callbacks and token consumption. |
| `physical_width`, `ttft_ms`, `first_decode_ms` | Diagnostics only. Largest actual physical tile, elapsed time through first selection and time to consume that first selected token. First decode excludes selection and callback. TTFT excludes loading and tokenization. |
| `prefill_hits`, `prefill_misses`, `prefill_saved` | Expert cache demand counts and additional routed assignments grouped onto existing demands. CPU work need not appear in GPU migration counts. |
| `prefill_upload`, `prefill_download`, `stream_bytes`, `stream_useful_bytes`, `stream_wait_ns` | Expert payload bytes by direction, streamed subset, useful subset and host time waiting for upload workers in nanoseconds. Wait overlaps other activity. |
| `decode_hits`, `decode_misses`, `decode_upload`, `decode_download` | Corresponding post-prefill expert counters. Include consumption of the terminal token. |

Detailed counters are deltas across one completed turn. They remain zero when disabled or cancelled. A streamed first touch counts as a miss, including when its bank was already ready. Use transfer counters to quantify traffic.
