# Qwen4 chat and prefill controls

Use the existing **blackwell_llm** executable on Windows. The in-process chat path is draft-only and has a [plan-dependent limit](../qwen4/README.md) including template, history, EOS and generation reserve. Qwen4 is unavailable in the default build and through dense serving. The COM model admission rules are unchanged. See [all chat controls](../CHAT.md#qwen4-settings-and-tuning-matrix), [session API](api.md) and [resource planning](memory.md).

## Build and inspect

In a VS 2022 developer PowerShell at the Engine root, use the standard dependencies and SM120 setup in [the build guide](../handoffs/develop-verification.md#reproduce-the-build). Golden is optional and is omitted here.

~~~powershell
$env:VCToolsVersion='14.43.34808'
cmake --preset core-release -B out/integrated -DBLACKWELL_Q4_DRAFTS=ON -DBLACKWELL_QSA_RESEARCH=OFF -DUSE_SILERO_VAD=OFF
cmake --build out/integrated --config Release --target blackwell_llm --parallel 3
$chat=(Resolve-Path out/integrated/src/apps/Release/blackwell_llm.exe).Path
$model='F:/AI/models/Qwen4-35B-A3B-NVFP4'
& $chat --help
& $chat --model $model --inspect --execution gpu --prefill-mode auto
~~~

Inspection reads metadata and checks resource availability. It does not preload model weights. A different free-memory reading at session creation can change admission.

## Options and precedence

| Flag | Values and defaults | Effect |
|---|---|---|
| --execution, --schedule | first, dynamic, gpu | Schedule overrides execution, which overrides preference. Balanced and quality start CPU-first, performance starts dynamic. CPU-capable scheduling requires AVX-512F/DQ and serial prefill. |
| --prefill-mode | auto, serial, small, wide | Omission keeps serial unless width or the old batched flag is supplied. Auto uses the [resolved plan](execution.md#automatic-selection). Use GPU execution to opt into grouping. |
| --prefill-width | 1–1024 | Maximum rows. One selects serial, 2–8 small, 9–1024 wide. Explicit serial, small and wide default to 1, 8 and 256. GPU auto with original BF16 uses context minus generation reserve, capped by any explicit chunk. A specified width must agree with the selected mode. |
| --chunk | Positive positions | Logical scheduler maximum. Serial defaults to 64 and accepts up to 64. New batched modes default to width and accept up to 1024. A smaller chunk limits actual width. |
| --batched-prefill | Off, no value | Existing small GPU mode with chunk 2–8, default 8. Conflicts with explicit mode and width. |
| --expert-residency | auto, exclusive, replicated | Wide defaults to immutable replicas and other modes to exclusive. Replication requires GPU experts. All require the initial host bank. |
| --expert-transfer | auto, demand, late, eager | Default and auto use demand. Explicit streaming requires wide, replicated, chunk above 8 and at least 513 total slots. Two transient banks occupy 512 slots. |
| --prefill-stats | Off, no value | Print actual width, token selection and first token consumption times, prefill and decode hit/miss counts and bytes, grouped savings and worker wait. |
| --slots, --protection | 1–1024 and 0–2 | Default slot request 1024 with depth 1. Auto tuning can shrink unpinned capacity. Explicit counts must fit. |
| --kv, --arithmetic | gpu and bf16 by default | Wide accepts gpu or ram with BF16. Small requires paged BF16 arithmetic. See [legacy representations](../CHAT.md#qwen4-settings-and-tuning-matrix). |
| --ctx, --max-new-tokens | 4–1,048,576 and positive, defaults 4096 and 64 | Reserve generation positions even when EOS might occur earlier. A formatted prompt must fit. |
| --kv-slots, --kv-transfer, --residency | Clean page count, sync or async, fixed or dynamic | Wide RAM only. Dynamic requires replicated demand. |
| --attention-backend | auto, reference, simt, tensor-core | [Dispatch contract](../workspace/TENSOR_CORE_ATTENTION.md) |
| --ram-mib, --vram-mib, --pinned-mib | Positive MiB | Lower existing admission limits. Insufficient budget can trigger an unpinned automatic fallback or a startup error. |
| --trace-tokens | Off | Print visible IDs. Compare these and EOS under identical input and sampling settings. |

Both --flag=value and --flag value work for valued settings. Switches reject values. The last occurrence of a valued setting wins. Use --inspect to check competing overrides. The legacy --prefill fast or loop setting belongs to --serve and is invalid for chat. Unsupported combinations fail at startup. A turn-level context error leaves the conversation available.

## Workload examples

Use the variables defined above. For interactive CPU-first decode and a short follow-up, submit one question per line in the same process. The second command exercises the dynamic scheduler.

~~~powershell
& $chat --model $model --execution first --max-new-tokens 16 --prefill-stats
@('Count from 1 to 200.', 'Continue.', 'exit') | & $chat --model $model --execution dynamic --max-new-tokens 16 --prefill-stats
~~~

For wide prefill and a constrained slot budget, compare the effective plans first. A smaller exclusive pool reduces expert VRAM but cannot compensate for insufficient host memory at load time.

~~~powershell
& $chat --model $model --execution gpu --prefill-mode wide --prefill-width 128 --chunk 192 --expert-residency replicated --expert-transfer demand --prefill-stats
& $chat --model $model --inspect --execution gpu --prefill-mode wide --prefill-width 128 --slots 256 --expert-residency exclusive
& $chat --model $model --inspect --execution gpu --prefill-mode wide --prefill-width 512 --expert-transfer late
~~~

For a reproducible local comparison, use the same text and greedy settings in each new process. Compare the first turn separately from post-reset repeats. A reset drains and invalidates experts and clears the history. It preserves the loaded model and allocations. The exact benchmark inputs reside in the paired Golden evidence.

~~~powershell
$text=('Review the bridge inspection report and summarize its conclusions. ' * 10).Trim()
foreach($mode in 'small','wide'){
    @($text,'/reset',$text,'/reset',$text,'exit') | & $chat --model $model --ctx 384 --slots 1024 --execution gpu --prefill-mode $mode --expert-residency replicated --temperature 0 --seed 0 --trace-tokens --max-new-tokens 8 --prefill-stats
}
~~~

At startup check prefill_mode, prefill_width, attention, expert_residency, expert_transfer, slots, fallback and planned/budget byte pairs. During generation compare physical_width against the actual prompt and chunk. For residual tiles through eight rows a wide session uses the native small path. A printed first_decode_ms measures token consumption. The ordinary decode_ms includes selection, callbacks and EOS handling. GPU hit counts exclude CPU assignments. Worker waits are host measurements and can overlap activity. See [counter definitions](api.md#generationresult-and-diagnostics).

Use /cancel-after 1 before a prompt to request cancellation after the first visible token. Discard provisional text on cancellation. Use /reset for a fresh conversation or exit to close the session.
