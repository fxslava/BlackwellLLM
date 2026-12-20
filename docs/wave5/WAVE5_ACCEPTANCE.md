# Wave 5 acceptance

Decisions apply to local Qwen4 draft inference on the tested RTX 5070. Keep reference attention and synchronous transfers in the launch profiles. Public release remains blocked by [upstream BF16 parity and two inherited answer failures](../handoffs/qsa-wave4-integration.md). No change to the precision investigation or numerical acceptance criterion was made.

| Gate | Decision | Scope and evidence |
|---|---|---|
| 1. Interactive usability | **GO** | Release with real tokenizer, native chat, history, streaming, cancellation, reset and continuation. Both launchers obtain the GPU lease and preload before reading input. |
| 2. Long-generation stability | **GO within measured bounds** | 4,096 uninterrupted greedy output tokens and separately 66,572 total positions in a controlled session. **NO-GO** for claiming sustained million-position inference. [Limits](LONG_GENERATION_RESULTS.md) |
| 3. Unified memory accounting | **GO for managed allocations** | Device, host, pinned and Windows commit checks. Drained boundaries protect reclamation. Driver allocations and system-wide growth remain outside the controller. [Accounting](MEMORY_RESIDENCY_ARCHITECTURE.md) |
| 4. Expert compatibility | **GO for tested paths** | Existing GPU residency and RAM-backed reference produced the same visible IDs. Replicated demand execution supports elasticity. CPU execution remains available separately with its existing restrictions. |
| 5. Lossless KV eviction and restoration | **GO** | Byte-level BF16 tests, dirty partial prefixes, generation checks, cancellation and repeated forced one-slot overflow. Resident, synchronous and asynchronous controls agreed. [Page ownership](KV_PAGE_OFFLOAD.md) |
| 6. Dynamic redistribution | **GO for functionality** | 88 successful pool changes through 66,572 positions with no budget overrun or failed resize. The heuristic is workload-dependent. [Tradeoff](EXPERT_KV_BUDGET_TRADEOFF.md) |
| 7. Asynchronous QSA scheduling | **GO as opt-in** | Stream fencing, prediction and deduplication pass forced tests. **NO-GO** for default use. Short-run demand faults fell from 360 to 30 with equal bytes and slower median decode. No measured overlap fraction. [Reuse](QSA_PAGE_REUSE.md) |
| 8. Tensor Core correctness | **NO-GO** | 42,173 gated values changed on captures. The first generation difference was visible token six on every matched short trial. [Numerical results](TENSOR_CORE_QSA_RESULTS.md) |
| 9. Tensor Core prefill performance | **GO for isolated kernel result only** | Median of paired cell medians was 1.435×. **NO-GO** for default acceleration or a general TTFT claim. |
| 10. Combined end-to-end performance | **NO-GO** | The combined configuration changed token IDs and achieved 15.80 tok/s against 16.16 baseline on the short comparison. No established overall gain. |

## Validation record

* [CPU selection](../../../Golden/evidence/wave5/runs/cpu.json) passed 41 tests. [Integrated CPU and GPU selection](../../../Golden/evidence/wave5/runs/gpu.json) passed 95 tests, including overlapping CPU coverage. These are selected tests, not an exhaustive project run.
* [Independent transcript audit](../../../Golden/evidence/wave5/forced-audit.json) checked visible IDs, position arithmetic, cancellation rollback, continuation and reset. The one-slot controls each recorded 630 overflow queries. The ordered gather retains one global normalization. The diagnostic tensor path has different arithmetic.
* The Golden audit and reuse tests each passed two offline checks. The archived [tensor report](../../../Golden/evidence/wave5/tensor/report.json) reproduced offline. [Machine-readable evidence](../../../Golden/evidence/wave5/runs/) includes prompts, commands, binary digests, latency distributions, traffic, memory samples, actual positions and committed IDs. Use [reproduction](WAVE5_REPRO.md) to recheck the evidence without launching a model.
* [Interactive startup](../../../Golden/evidence/wave5/runs/eager.log) loaded the model before the first prompt and processed a Russian greeting with ten visible tokens and native EOS at position 38. [Long startup](../../../Golden/evidence/wave5/runs/finalprofile.log) admitted the full configured allowance and cancelled back to position zero. [Seeded sampling](../../../Golden/evidence/wave5/runs/sampled.log) at temperature 0.8 and seed 109 reproduced the same eight IDs in one reply and a split 4 + 4 reply despite an intervening cancelled continuation. Reset reproduced the initial four IDs.
* The shared lease and private input files prevent benchmark traffic from entering the live console. User chat and the automated trials have separate lifetimes. No timing result relies on the user's own conversation.

## Limits of the evidence

No new full sanitizer run, per-operation PCIe overlap profile, CPU crossover benchmark or independent long-context quality reference was collected. The scope does not establish freedom from leaks or races over unlimited sessions. No sustained decode at 65,536 or more positions was measured. A new performance default requires repeated stable gains at real prompt lengths and a passing numerical and generation gate.
