# Interactive text inference

`blackwell_llm` uses one C++ session for local interactive chat. The default
directory is `F:/AI/models/Qwen4-35B-A3B-NVFP4`. Qwen4 is experimental and
requires `BLACKWELL_Q4_DRAFTS=ON`. The default build keeps drafts **OFF** and
can run a supported dense model selected explicitly. Building or running the
synthetic Engine suites needs no weights.

The local session leaves public Qwen4 creation and generation guarded,
including the COM DLL, bridge, GUI and CLI `--serve` path. [Qwen4 wide prefill](qwen4/README.md) supports up to 1,048,576 positions subject to admission. The [inherited baseline](handoffs/develop-verification.md)
records all 21 failed native comparisons, generation at 5/7 and a distinct
INT8 p16 result. A completed chat does not establish parity, quality or
performance approval. See the [chat handoff](handoffs/develop-chat.md)
and the paired Golden `CLI_RESULTS.md` for runtime evidence.

See the [draft prefill CLI reference](wave4/cli.md) for automatic selection, physical width and expert storage controls.

## Build and launch

Use the [develop Release configuration](handoffs/develop-verification.md#reproduce-the-build)
for VS 2022, MSVC 14.43.34808, CUDA 13.2 and SM120. With `out/draft` configured
and the CUDA runtime on the search path, run these PowerShell commands.

```powershell
Set-Location D:\Projects\BW-Dev
$env:VCToolsVersion = '14.43.34808'
cmake --build out/draft --config Release --target blackwell_llm --parallel 4 -- /p:VCToolsVersion=14.43.34808
if ($LASTEXITCODE) { throw 'CLI build failed' }
$chat = 'D:\Projects\BW-Dev\out\draft\src\apps\Release\blackwell_llm.exe'
& $chat --help
& $chat --inspect
& $chat
```

Type a question, then a follow-up in the same process. `Ctrl+C` or
`Ctrl+Break` during generation requests cancellation. To reproduce it, enter
`/cancel-after 1` on its own line, then a prompt. The command applies to
the next turn. `/reset` clears history and pending cancellation. `exit` or
`quit` closes the session. Use `--trace-tokens` to print generated IDs after
each completed turn.

```powershell
& $chat --model 'F:/AI/models/Qwen3.5-9B-AWQ-4bit' --ctx 2048 --max-new-tokens 48
& $chat --execution gpu --kv ram --chunk 16 --trace-tokens
& $chat --execution dynamic --teams 2 --threads 2 --slots 256 --autotune manual --inspect
& $chat --execution first --schedule gpu --inspect
& $chat --preference quality --kv gpu_int8 --inspect  # expected rejection
```

The fourth example resolves to GPU expert execution because the explicit
schedule wins. The final example violates a precision constraint and exits
with an error before loading weights.

## Application contract

In a C++20 application built inside this tree, link the target to
`blackwell_core_obj` and deploy its runtime dependencies. See
[the existing target](../src/apps/CMakeLists.txt). The new headers expose
a source-level API. They add no DLL methods or COM descriptor fields.
Only the existing CLI's legacy dense `--serve` path needs the local factory
adapter built with `BLACKWELL_CORE_LOCAL`. A new chat-only application
can link the object library directly.

```cpp
#include "blackwell/inference_session.h"
#include <exception>
#include <iostream>

int main() try {
    blackwell::ChatOptions options;
    options.max_new_tokens = 32;
    options.request.temperature = 0.0f;
    // To select a dense model, change only options.model_dir.
    const auto model = blackwell::inspect_model(options.model_dir);
    if (!model.available) {
        std::cerr << "This build cannot run " << model.architecture << '\n';
        return 1;
    }

    blackwell::InferenceSession session(options);
    std::cout << blackwell::describe(session.effective()) << '\n';
    std::stop_source stop;
    auto stream = [](uint32_t, std::string_view bytes) {
        std::cout << bytes << std::flush;
    };
    auto answer = session.generate("Name a planet.", stream, stop.get_token());
    if (!answer.cancelled) {
        std::cout << "\nCommitted positions = " << session.position() << '\n';
        session.generate("How many moons does it have?", stream);
    }
    session.reset();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
```

- [Model discovery and planning](../include/blackwell/inference_config.h)
  separate inspection from admission. `inspect_model(dir)` reads
  `config.json`, identifies the architecture, reports capabilities and
  returns a context limit. `available` is a build gate. Metadata alone
  cannot establish that the tokenizer, weights and hardware are usable.
- `resolve_chat(options)` performs preflight without loading weights.
  `--inspect` prints `describe(resolve_chat(options))` and exits. Qwen4
  preflight queries the CPU, Windows memory counters and CUDA free memory.
  A device and working driver are necessary even for Qwen4 inspection.
- [Session construction](../include/blackwell/inference_session.h) resolves
  again against current resources, validates model-dependent inputs and
  allocates one model for one conversation. Read `session.effective()` for
  the active configuration. Its `q4` or `dense` plan describes the selected
  backend. Avoid parsing the formatted diagnostic for program logic.
- The caller supplies one nonempty UTF-8 user message per `generate`.
  The backend formats the prompt, runs prefill and autoregressive decode,
  and manages history, device transfers, scheduling and state. Applications
  need no token framing, CUDA handles or KV descriptors.
- Use the owning thread for all operations. Callbacks run synchronously
  and receive a borrowed byte view valid only for that call. A Unicode
  character can span multiple tokens. Copy bytes to retain them. Avoid
  reentry, moving or destroying an active session. Another thread can call
  `stop.request_stop()`. Use a fresh stop source for the next turn.
- Streamed bytes are provisional. A cancelled turn returns `cancelled=true`
  and leaves the prior conversation committed. Discard its partial display.
  `position()` counts committed positions including consumed stop tokens.
  `reset()` clears history without choosing a new model. On Qwen4 the
  decoder can replay the previous prefix during rollback, so cancellation
  may take time. If replay itself fails, surface the exception and recreate
  the session. Avoid reporting a failed replay as a cancelled turn.
- `GenerationResult` reports text, EOS, ingested prompt tokens, generated
  tokens excluding EOS, prefill and decode milliseconds. CLI rates use
  `1000 * tokens / ms`. Treat interactive timings as diagnostics. Streaming
  callbacks and terminal output can affect wall time.

## Supported inputs

| Model | Admission and template |
|---|---|
| Qwen4 | Local text path for the validated `qwen4_moe` ModelOpt export with NVFP4 experts, FP8 PLE and 10 full plus 30 recurrent layers. Uses `tokenizer_config.json`, `tiktoken.model`, checked control IDs and the dedicated text template with reasoning off. No arbitrary Jinja execution. |
| Dense Qwen3.5 | Select the AWQ directory explicitly. Uses `BlackwellEngine`, `TokenizerFactory` and the checkpoint's supported chat template. The engine can re-render and prefill history if the previous token prefix changes. |
| Other dense models | Discovery recognizes Qwen2, Qwen3, Llama, GLM, GLM4 and ChatGLM identifiers. Each checkpoint still needs supported geometry, a readable local index, compatible weights and a supported text template. |
| Other MoE | A recognized sparse manifest such as `qwen3_5_moe_text` still encounters the dense engine's MoE rejection. |

Provide the checkpoint directory containing `config.json`,
`model.safetensors.index.json`, referenced shards and tokenizer files.
Use local files read-only. The second stage checks actual checkpoint data
and allocation success. Before loading weights, Qwen4 tokenizes the system text
and checks that the shortest nonempty turn plus the generation budget fits.
Qwen4 validates the expected text tensor names,
shapes, types and shard ranges. It checks available RAM and commit capacity
again before allocating the host expert bank. After allocation it checks
expert residency bytes, pinned bytes and the remaining VRAM reserve.

On Qwen4 the initial text frame starts with the reasoning-off instruction,
then the optional system message and user message. A continuation appends a
separator and the next user message, closing a length-stopped assistant turn
first. IDs 248046 and 248044 both stop generation. Supply plain text rather
than adding these delimiters yourself.

## Resolution and validation

The [resolver](../src/core/inference_config.cpp) takes `ChatOptions`, whose
`request` and `overrides` are the existing `InferenceConfig` and
`RuntimeOverrides`. `q4` holds optional backend-specific overrides.
The following order is independent of option order on the command line.

1. Model geometry, build availability, context and safety limits apply to
   every request. Text sessions accept batch one and no branching or audio.
2. Hardware availability bounds memory and worker capacity. Model defaults
   supply omitted values.
3. High-level preferences select defaults. Qwen4 `performance` selects
   dynamic scheduling by default. `balanced` and `quality` select CPU-first.
   Explicit `execution` supersedes this scheduling preference.
4. An explicit `q4.schedule` wins over `execution`. Dense overrides win
   over their corresponding request values. Conflicting safety or quality
   requirements still fail validation.
5. Automatic Qwen4 sizing may reduce **unpinned** teams and expert slots
   to fit. Manual mode validates the exact requested or default sizes.
   Changing hardware can change the plan between inspection and startup.

| Common option | Meaning |
|---|---|
| `--model DIR`, `-m DIR` or positional directory | Specify once. Interactive default is Qwen4. `--chat` is implicit. |
| `--ctx N` | Total positions. Omit for automatic sizing, equivalent to API request length 0. Dense defaults to 16,384 capped by a known model limit. Qwen4 defaults to 4,096. Above 4,096 use GPU wide prefill and check admission. |
| `--max-new-tokens N` | Default 64. Must be positive and smaller than the context. A turn must fit the formatted prompt, history and generation budget. |
| `--temperature F`, `--top-p F` | Defaults 0 (greedy) and 1. Temperature must be finite and nonnegative. Top-p must be in (0, 1]. |
| `--system TEXT` | Optional system message. Dense chat supplies its existing assistant instruction by default. |

Dense chat accepts `--gpu-layers N`, `--kv-mode continuous` (default) or
`paged`, `--split-k N` (0 auto, 1 disabled) and `--gemm-threshold N`
(positive). See [dense validation](INFERENCE_API.md). Dense models reject
Qwen4-specific controls, non-balanced preferences and CPU expert policies.
`--prefill fast` and `--prefill loop` belong to the legacy dense `--serve`
protocol only. Dense chat forwards its existing runtime overrides. The
chat autotune setting controls only Qwen4 resource sizing. Dense chat rejects manual resource tuning.

## Qwen4 settings and tuning matrix

| Controls | Default and allowed changes | Automatic behavior |
|---|---|---|
| `--autotune auto` or `manual` | Auto | Bounded planning with existing expert budgets, no trial inference or timing sweep |
| `--preference` | `balanced`, `quality`, `performance` | Quality requires BF16 and excludes INT8. Performance changes the default schedule only. |
| `--execution`, `--schedule` | `first` (CPU-first hybrid), `dynamic` (hybrid), `gpu` (GPU experts) | Policy selected once, no timed policy search |
| `--teams N`, `--threads N` | 4 teams, 1 thread each. Hybrid requires AVX-512F/DQ. GPU-only rejects both flags. | Reduce unpinned teams to fit at most six workers and hardware concurrency. Threads stay fixed. |
| `--slots N` | 1–1,024 resident expert slots | Largest feasible count through 1,024 unless pinned |
| `--protection N` | 1, allowed 0–2 | Fixed expert protection depth |
| `--ram-mib`, `--vram-mib`, `--pinned-mib` | Positive MiB limits, API units are bytes | Bounds checked before allocation, never increased to fit the request |
| `--ple` | `hybrid` (64 MiB cache), `ram`, `ssd` | Explicit placement, no storage benchmark |
| `--chunk N` | Serial 1–64, new batched modes 1–1024 | Logical scheduler chunk. See [physical width, transfer and placement options](wave4/cli.md#options-and-precedence). |
| `--batched-prefill` | Off. Requires GPU expert scheduling, paged KV and BF16 arithmetic. Defaults to chunk 8 when selected. | No implicit fallback for incompatible requests. A final single row uses the scalar path. |
| `--arithmetic` | `bf16` or experimental `ordered` | Ordered requires `legacy` KV and selects it when omitted |
| `--kv` | `gpu` (default BF16), `ram`, `gpu_int8`, `ram_int8`, `legacy` | Paged modes require BF16. Experimental INT8 is additive for decode. Original history remains available for prefill. |
| `--top-k N`, `--seed N` | Top-k defaults to 20 in 1–248,320. Seed defaults to unsigned 32-bit 0. | The sampler initializes from this seed each turn. |
| Dense split-K, GEMM threshold, layer split, TurboQuant | Unsupported on Qwen4 | No dense kernel selection results applied |

[Qwen4 sizing](../src/core/q4_tuning.h) uses worker availability and the
existing migration planner. No independent tuning database or optimizer is
created. Dense dispatch uses its existing [runtime configuration](../src/core/runtime_config.cpp).

The Qwen4 plan limits usable RAM to the lesser of available physical and
commit capacity less 8,192 MiB, capped at 65,536 MiB. Usable VRAM reserves
1,536 MiB and is capped at 9,216 MiB. Caller limits can lower these caps.
The separate pinned budget must fit staging and transfer buffers. In
`describe`, each `*_bytes=planned/budget` pair is in bytes. These values
are estimates for admission. They do not measure process peaks or reserve
memory against other applications.

## Experimental layer-wise prefill

```powershell
& $chat --execution gpu --batched-prefill --chunk 8 --kv gpu --trace-tokens
```

This private option groups actual routed tokens within each layer. Hyper-connection reads and joins, routing, shared projections and the NVFP4 expert calls can process multiple rows together. Each expert sees only the rows that selected it. PLE, GDN and attention update in causal order. A prefill after decode still uses original BF16 K/V. The decoder publishes a tile only after the workers, copies and status checks succeed. A cancelled conversation turn restores the previously committed prefix. GPU execution remains explicit. CPU-first and dynamic retain the original prompt loop.

The `batched_prefill` diagnostic reports the resolved selection. `device_workspace` includes decoder scratch and device PLE rows. `host_workspace` includes the PLE workspace, team objects and host sampling arrays. Both are subsets of the totals. `host_allowance` and `device_allowance` report extra conservative planning amounts in bytes. Pinned memory counts once toward RAM and also has an independent limit. The temporary model upload ends before session staging begins. Estimates exclude any guarantee against a competing allocation. See the [resource contracts](handoffs/develop-contracts.md) for what still needs measurement.

## Effective configuration example

Default `--inspect` on the draft CLI at Engine `1bc892e`. Free memory and unpinned capacity can vary between processes. The schedule and KV lists describe the build's choices, each subject to the constraints above.

```text
model=F:/AI/models/Qwen4-35B-A3B-NVFP4 architecture=qwen4_moe context_limit=384
full_layers=10 recurrent_layers=30 single_session=1 streaming=1 context=384
max_new_tokens=64 temperature=0 top_p=1 tuning=auto preference=balanced
available_kv=gpu,ram,gpu_int8,ram_int8,legacy available_schedules=first,gpu,dynamic
top_k=20 seed=0 experimental=1 arithmetic=bf16 schedule=first teams=4 threads=1
slots=1024 batched_prefill=0 host_workspace=2300704 device_workspace=8519680
host_allowance=2248146944 device_allowance=1073741824 protection=1 chunk=64 kv=gpu
ple=hybrid ple_bytes=67108864 ram_bytes=20466311612/36835082240
vram_bytes=8686559876/9663676416 pinned_bytes=28762852/100663296
```

## Diagnosing failures

| Symptom | Action |
|---|---|
| `[usage]` and exit 2 | Run `--help`. Check option names, value ranges and chat versus serve flags. |
| `[error]` at startup and exit 1 | Check the model directory, draft build, device availability and selected backend controls with `--inspect`. If inspection succeeds, check tokenizer files, index, shards and allocation errors. |
| Worker or budget rejection | Unpin team or slot counts in auto mode, lower an explicit slot count or select `--execution gpu` without CPU flags. Check free memory and the required pinned byte count. |
| Context overflow during a turn | Shorten the message, use `/reset` or restart with a smaller generation budget. Account for system and template tokens. |
| Output before `[cancelled]` | Discard the partial turn. Verify the committed position before continuing. |
