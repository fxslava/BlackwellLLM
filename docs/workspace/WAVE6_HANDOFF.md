# Wave 6 handoff

The local S06 candidate reached 196,608 connected positions. Full 1,048,576-position E2E is deferred by request. The process drained after turn 13. There is no live model state to resume. Keep S08 separate. No release, automatic tensor crossover or integration into develop is authorized.

## Review order

1. Read [RAM execution and lifecycle](WAVE6_EXECUTION.md), [numerical acceptance](NUMERICAL_ACCEPTANCE.md) and [the verified baseline](DEVELOP_INTEGRATION_REPORT.md).
2. In paired local Golden, read WAVE6_RESULTS.md, MILLION_CONTEXT_RESULTS.md, WAVE6_VERIFICATION.md and WAVE6_REPRO.md. Use the paired checkpoint for exact hashes. Keep Golden and private activations local.
3. Review the stable radix cutoff, coalescing, asynchronous fences, overflow sharing and lazy host slabs independently of the research-only fixtures. Production uses the strict score. Preserve ordered reference attention and all existing numerical gates.

The new single-layer MMA score and refinement headers are isolated experiments. Expanded rescoring can lose strict support on cancellation. Tensor attention also changed the downstream selections of the connected 8K control. No general exclusion bound or connected parity clearance exists. Keep the existing paths authoritative. The two-lane RAM prototype is in Golden only. Its pinned staging cannot simply be added to the full-capacity budget.

The 93 validation cases, three targeted memchecks and checkpoint cancellation and retry test cover the lazy runtime. Re-run the paired suites after any functional change. Historical upstream parity issues and incomplete sanitizer coverage remain open. No KV quantization, extended RoPE or new resource controller was introduced.

## Future work

Use 30-second smokes and short measured windows with a maximum of 120 seconds per benchmark. Reuse prepared fixtures and archived traces. Prove safe exclusion before changing the selector. Reduce gather packing and descriptor costs before adding scheduling complexity. Confirm the full memory ledger, rollback and connected equality before considering a dedicated long run. A projected throughput or a successfully admitted plan alone cannot validate a million-position session.
