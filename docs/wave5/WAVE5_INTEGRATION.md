# Wave 5 integration

> Historical Wave 5 snapshot. Original paths and commands describe that run. Use the [canonical workflow](../workspace/DEVELOPMENT_WORKFLOW.md) and [archive map](../workspace/EXPERIMENT_ARCHIVE.md) for current builds and archived inputs.

The local Windows pair lives in D:/Projects/w5/main/E and D:/Projects/w5/main/G on codex/q4-wave5-main. The verified Wave 4 parents are Engine fdb4e896c3290e7c87bd52ab2c5a68a4a87b5f84 and Golden 228e8db0653b1fbc35f66ad2b9bf91055f3bd2bf. Engine descends from the wide prefill line at 22d1e20. Both parents were clean. No precision checkpoint was imported. All work is local. The existing develop branches, unrelated worktrees, model shards and D:/Projects/q4w were left alone.

## Running chat

Use [interactive.cmd](../../scripts/wave5/interactive.cmd) for the integrated resident GPU path or [long.cmd](../../scripts/wave5/long.cmd) for dynamic RAM-backed QSA. The original Stage A executable remains available at [baseline.cmd](../../scripts/wave5/baseline.cmd) with its tested 4,096-position settings. The launchers wait for exclusive GPU ownership and load the weights before reading input. Model loading includes creation of a full 18.12 GB expert bank. Use a single visible console. Running both at once leaves the second waiting until the first exits.

| Profile | Total positions | Per-reply ceiling | Wide tile | KV | Backend |
|---|---:|---:|---:|---|---|
| Interactive | 4,096 | 1,024 | 128 | Resident BF16 | Reference |
| Long | 1,048,576 | 1,048,575 | 128 | Pageable BF16 with dynamic GPU replicas | Reference |

The checkpoint declares 1,048,576 text positions and default RoPE. Total capacity includes chat formatting, history, prompt, visible output and consumed EOS. There is no separate model-length parameter in this CLI. A turn must leave room for at least one generated position. The CLI fits the reply ceiling to remaining space. It rejects oversized input and preserves history. API clients retain full reservation by default and can set Q4Overrides.fit_generation. EOS IDs are 248046 and 248044. No frequency scaling or synthesized EOS is used.

Enter a single line of UTF-8 text. The template supports --reasoning-effort off, low, high or xhigh. The default is off. Ctrl+C cancels the current turn. /cancel-after 1 tests this after the next visible token. Cancellation discards provisional output and replays previously committed history, which can take substantial time in a deep conversation. /continue resumes a length-limited reply with retained logits and RNG. It refuses to override EOS. /reset clears history and cache ownership. Type exit to release the GPU.

Use --ctx and --max-new-tokens for runtime limits. Set --vram-mib, --ram-mib, --pinned-mib and --reserve-mib for resource limits in the integrated build. If the machine cannot admit the largest profile, append --ctx 65536 --max-new-tokens 65535 to the long launcher. Valued flags use last occurrence. Both normal profiles use out/final/blackwell_llm.exe. The preserved baseline predates the new allocator flags. Keep it at the tested settings.

## Implementation and evidence

1. Stage A at 94cd729 removed the 384-position application restriction, added resumable streaming and retained the native tokenizer and chat path. The original process had deferred startup. The launcher was corrected to preload, and the final CLI no longer implements deferred startup.
2. Stage B at fe91385 and 5d4c458 attached the resource ledger and elastic replicated slots. Engine e1142cb added separate Windows commit admission after driver mappings were measured. See [memory architecture](MEMORY_RESIDENCY_ARCHITECTURE.md).
3. Stages C and D at f96ab53, 38cbf61, 5f43b0f and 6bbf0c4 added pageable BF16 backing, generation checks, bounded sparse overflow, transfer events and high-position support. The indexer retains the complete top 512 groups and raw tail. The short selector uses physical masks, the long selector uses sorted support and a packed 20-bit position. See [KV offload](KV_PAGE_OFFLOAD.md) and [QSA reuse](QSA_PAGE_REUSE.md).
4. Stage E at b9eead9 introduced experimental --attention tensor. It is isolated from --attention reference. Both feed the same causal support and BF16 KV. [Tensor Core results](TENSOR_CORE_QSA_RESULTS.md) explain the failed strict gate.
5. Stage F compared separately labeled profiles. See [tradeoffs](EXPERT_KV_BUDGET_TRADEOFF.md), [long tests](LONG_GENERATION_RESULTS.md), [acceptance](WAVE5_ACCEPTANCE.md), [reproduction](WAVE5_REPRO.md) and [handoff](WAVE5_HANDOFF.md).

All paths use blackwell_llm → InferenceSession → Q4Backend → Generation → DecoderSession. The application is built with Q4 drafts enabled and research disabled. It has no Golden, oracle, Python or captured activation dependency. Original non-wide arithmetic and hybrid execution retain their kernel-specific 4,096 bound. Wide uses GPU expert execution and full BF16 payloads. The local draft still has unresolved upstream BF16 parity and answer quality issues.
