# Develop integration report for Wave 5.5

**GO for local development.** Default builds exclude Qwen4. The reference path and explicit Tensor Core option are integrated. Automatic Tensor Core promotion and public release remain **NO-GO**. For subsequent changes see [Wave 6.1 verification](../qwen4/verification.md).

## Ancestry and scope

Engine began from the verified remote develop at 084fd396164319a996fb1e290776a5df02639914. Golden began from local develop at 682d59f56687e2c3edcc350588b42610f794c2ff. The owner selected local-only Golden preservation. The historical remote Golden branch was two commits behind that local base and was left untouched. Both integration/wave55 branches fast-forwarded through the original Wave 4 commits to Wave 5. Engine gained 82 commits and Golden 99 before new integration work.

| Checkpoint | Engine | Golden |
|---|---|---|
| Wave 4 | fdb4e896c3290e7c87bd52ab2c5a68a4a87b5f84 | 228e8db0653b1fbc35f66ad2b9bf91055f3bd2bf |
| Wave 5 | 28e336172f3d11213c55a8c82c0a03d68a9de8b1 | daab357213e8f2a416d37d88034e38bc633623ae |
| Standalone chat source | 7c51046b231525405cc6472abe7911fc6a8ff49a | No Golden dependency |

The earlier [integration audit](../handoffs/develop-audit.md) traces CPU, hybrid and QSA ancestry through the initial develop checkpoint. That checkpoint contains the earlier accepted single-session decode and grouped arithmetic. The following QSA branch integrated wide prefill, stable MoE grouping, explicit residency choices and demand, eager and late transfer policies. Wave 5 added long positions, transaction-safe RAM backing, budget competition and opt-in MMA. Patch-equivalent side branches were preserved. No rejected GDN reordering or tensor indexer was enabled. E8 WIP, DSV2, speculative expert prefetch and the paused precision investigation stayed outside develop.

The attention naming change is additive. Selection remains in ChatOptions and the effective session plan. The runtime keeps exact Top-K on identical inputs. [The numerical report](NUMERICAL_ACCEPTANCE.md) and [dispatch boundaries](TENSOR_CORE_ATTENTION.md) explain why auto uses reference. Lossless cache restoration still requires exact BF16 preservation. The Golden tests pin old 384-position controls to their measured shape. The current cancellation overflow case now constructs an actual over-capacity prompt. Neither change alters inference or relaxes quality criteria.

## Independent verification

Clean Windows Release builds used MSVC 14.43, CUDA 13.2, SM120, an RTX 5070 and the core-release preset. Default and draft builds were repeated after correcting a compile-time name collision in Engine 54c1e60. The fresh standalone draft, without Golden or private research hooks, has SHA-256 55FCF88B47EC8E0D557EDBD146802F25A83015E8EBB24BCCFD7FD776729A4D88. It preloaded before the first prompt, returned native EOS after ten visible tokens on a Russian greeting and reset to zero. A separate 8,192-position long-profile smoke cancelled back to zero and continued a four-token reply for four more tokens with zero repeated prompt positions.

| Selection | Validation | Integration | Checkpoint and projection selection |
|---|---:|---:|---:|
| Draft OFF | 258 passed | 13 passed | 4 Qwen3.6 prefix tests passed |
| Draft ON | 347 passed | 13 passed | 7 Q4Integrated and 3 projection tests passed |

The selected suites include synthetic cache pressure, budget and rollback cases. The full collection of checkpoint-dependent models was not exercised. Golden includes separate tests for slot races, hidden changes, partial initialization, paired compatibility, relocation, bootstrap and GPU exclusion. The gate analysis was reconstructed from raw captures and matched the committed report. The archived operator control still verified all 18 input digests, 142,432 head records and 24 positive cell medians. No new complete Racecheck, Synccheck or Memcheck pass was performed. Earlier coverage and exclusions remain documented in the historical verification records.

## Connected screen

One real 4,096-token prompt per configuration with 1,024-wide physical prefill, 8,192 context, 768 replicated expert slots and 16 output tokens. All six matched visible IDs here. The timing screen has insufficient repetitions for a general speed ranking.

| Configuration | TTFT ms | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|
| Reference GPU | 13,885.56 | 294.99 | 14.28 |
| SIMT GPU | 14,090.40 | 290.70 | 11.88 |
| Auto GPU | 14,458.71 | 283.30 | 12.14 |
| Tensor Core GPU | 14,332.34 | 285.79 | 11.94 |
| Reference dynamic RAM | 13,913.12 | 294.40 | 14.81 |
| Eight-slot async RAM with tensor requested | 28,771.41 | 142.36 | 11.12 |

Dynamic RAM recorded four residency changes and 2,556 faults. Eight fixed RAM slots produced 97,015 faults and 30,880 ordered overflow queries. Each overflow operates over the complete support. The mixed run cannot isolate MMA speed. It demonstrates the cost of a physical working set that is too small.

The first short decode comparison appeared slower than the historical recording. A same-machine, same-time comparison used the archived Wave 5 binary only as the control. Four alternating A/B/B/A blocks each used one warmup and three measured resets. The new build achieved 15.785 tok/s versus 15.745 for the control. The sign varied with order. Tokens, positions, expert hits, misses and upload counts matched. These results show no repeatable regression or meaningful speedup. They do not establish parity on all workloads.

## Publication and reproduction

Use [development workflow](DEVELOPMENT_WORKFLOW.md) for fresh builds, [the archive](EXPERIMENT_ARCHIVE.md) for source and artifact mapping and [recovery](REPOSITORY_RECOVERY.md) for bundles. The paired Golden checkout contains scripts/q4_wave55_suites.py, scripts/q4_wave55_connected.py, scripts/q4_wave55_control.py, scripts/q4_profiles_smoke.py and scripts/verify_workspace.py. The operator recipe is in Golden/docs/workspace/TENSOR_CORE_ATTENTION.md. The machine-readable results are under Golden/evidence/wave55. Golden/docs/workspace/INDEPENDENT_VERIFICATION.md gives the clean test commands, physical allocations and comparison design. Tools/pair.json identifies the exact installed develop commits. Archives/20261220-1428/final.json binds the verified remote Engine tip and both complete local bundles. These external records are produced after the commits exist.

The only publication target for develop is Engine origin. Preserve the earlier public release and upstream BF16 restrictions, including the two inherited exact-answer failures. No main update, force push, remote deletion or public release is part of this integration.
