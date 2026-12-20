# Wave 6 handoff

No Wave 6 experiment has started. Start only with explicit authorization in a new slot after confirming both develop hashes against Tools/pair.json, checking the GPU lease and reviewing the [integration decision](DEVELOP_INTEGRATION_REPORT.md). Keep the separate precision investigation paused.

## Baseline

Wave 5 demonstrated 4,096 uninterrupted generated tokens at 16.11 tok/s and 66,572 executed positions with controlled input. The checkpoint allows 1,048,576 logical positions. The latter remains an architectural ceiling. A 20-bit page descriptor test cannot establish end-to-end stability. Each position needs 20,480 BF16 payload bytes across ten full layers, plus indexer metadata, recurrent state and staging. Committed Windows memory can include GPU mappings. Measure process private bytes and working set separately. The [historical long report](../wave5/LONG_GENERATION_RESULTS.md) identifies exact input and output counts.

## Research questions to resolve later

1. How much context can be sustained physically under fixed device and host caps, including Windows commit, pinned buffers and other active allocations? Separate successful position count from generated tokens.
2. At forced KV residency ratios, measure actual faults, restoration bandwidth, eviction traffic, descriptor traffic and sparse locality across layers, prompt families and long existing prefixes.
3. How does changing the expert and KV split affect contention for PCIe and decode stalls? Compare fixed controls with dynamic redistribution using identical arithmetic and routing where feasible.
4. Measure useful asynchronous restoration and attention overlap using actual timelines. Keep predictions causal. Distinguish fewer demand misses from reduced traffic and wall time.
5. Measure sustained decode, numerical behavior and retrieval quality at large existing context. Include cancellation, rollback, reset and recovery. Preserve native RoPE, EOS, expert contributions, exact support and unquantized BF16 KV.
6. Keep ordered attention as the matched control. Explicit tensor-core prefill passed the operator gate but connected logits and routes can shift. Report every ordered overflow and do not infer performance from isolated kernel timings.

The local baseline has no public release approval. Native BF16 parity, inherited answer failures, full sanitizer coverage and a validated automatic tensor crossover remain unresolved. Keep Golden local. Return exact paired revisions, machine-readable measurements and stop conditions for each experiment.
