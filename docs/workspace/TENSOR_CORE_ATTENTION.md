# Tensor Core QSA execution

**Decision for develop**  Explicit Tensor Core attention is admitted under the [Wave 5.5 numerical contract](NUMERICAL_ACCEPTANCE.md). Automatic selection keeps ordered reference arithmetic. Qwen4 still requires the draft build. The public release gate, default model support, checkpoint, reference indexer and Gated DeltaNet recurrence are unchanged.

Use the installed [chat profiles](DEVELOPMENT_WORKFLOW.md) on an idle GPU. These invocations are alternatives. Exit the current chat first.

~~~powershell
./Engine/scripts/wave5/interactive.cmd --attention-backend reference
./Engine/scripts/wave5/interactive.cmd --attention-backend tensor-core
./Engine/scripts/wave5/long.cmd --ctx 8192 --max-new-tokens 64 --attention-backend simt
~~~

| CLI | ChatOptions.q4.attention_backend | Current dispatch |
|---|---|---|
| auto | AttentionBackend::automatic | Conservative reference |
| reference | AttentionBackend::reference | Ordered BF16 reference |
| simt | AttentionBackend::simt | Same ordered SIMT implementation |
| tensor-core | AttentionBackend::tensor_core | BF16 MMA in compatible wide prefill only |

The public C++20 tier is InferenceSession. Set the enum before resolving configuration. The previous Q4Overrides.tensor flag and --attention reference or tensor remain compatible. Conflicting explicit API overrides fail admission. Command-line values use the final occurrence. The resolved plan shows attention_backend, attention and overflow_attention.

The selected-key kernel uses SM120 BF16 MMA with FP32 accumulators, eight query heads per KV group, one global normalization over selected ranks, causal masking and the original probability rounding point. The indexer retains exact ranked groups. No tensor indexer, modified RoPE, quantized KV or reordered recurrent kernel was accepted. Decode keeps reference math. Wide transactions up to eight rows use the native path through capacity 4,096. Longer positions use the long ranker.

When the selected sealed-page union exceeds the available RAM replica slots, the spill path shares a transient page union for at least eight rows with at most 128 missing pages. Otherwise it gathers per query. See [ordered overflow](WAVE6_EXECUTION.md). It preserves physical order and one normalization over the complete support. It dispatches ordered attention even when tensor-core is selected. Use --prefill-stats and inspect tiled, kv_requests, kv_faults and the transfer counters. In the 4,096-token pressure test, eight initial slots with asynchronous transfer caused 30,880 such queries. Consequently, arithmetic can depend on the memory budget in tensor mode. A uniform MMA fallback would need an independently validated rank-aware gather that preserves tensor tile reduction order. It was not admitted. Use reference for strict lossless comparisons.

The isolated Wave 5 median improvement of 1.435× was measured over 24 cells. The connected [integration results](DEVELOP_INTEGRATION_REPORT.md) show no proven end-to-end crossover. Keep automatic promotion blocked. For the capture and exact reproduction recipe see the paired Golden/docs/workspace/TENSOR_CORE_ATTENTION.md.
