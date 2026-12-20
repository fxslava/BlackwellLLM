# Wave 5 handoff

> Historical Wave 5 snapshot. Original paths and commands describe that run. Use the [canonical workflow](../workspace/DEVELOPMENT_WORKFLOW.md) and [archive map](../workspace/EXPERIMENT_ARCHIVE.md) for current builds and archived inputs.

The integration is local on codex/q4-wave5-main in both D:/Projects/w5/main/E (Engine) and D:/Projects/w5/main/G (Golden). The original checkout, unrelated branches, checkpoint shards and paused precision investigation were excluded from the work. No development merge or remote push was performed.

## Start a session

~~~powershell
Set-Location D:/Projects/w5/main/E
.\scripts\wave5\interactive.cmd
# Type exit in chat before starting a different profile.
.\scripts\wave5\long.cmd
~~~

Both commands acquire the GPU lease before starting out/final/blackwell_llm.exe. Wait for model loading and the context line before typing. Each profile is a separate conversation. The interactive launcher uses 4,096 positions with up to 1,024 new tokens per reply. Use /continue for a length-limited reply. The long launcher uses dynamic RAM-backed pages, a 1,048,576-position logical limit and up to 1,048,575 new positions subject to remaining capacity and EOS. For a smaller host plan, append --ctx 65536 --max-new-tokens 65535. Both use BF16 reference attention. See [integration](WAVE5_INTEGRATION.md) for user controls and [reproduction](WAVE5_REPRO.md) for exact builds, tests and isolation.

## Release identities

Each frozen directory under D:/Projects/w5/main/E/out contains blackwell_llm.exe, dstorage.dll and dstoragecore.dll. The binaries are local build products. Source and evidence are committed separately. Use the paired revisions below for reproduction.

| Directory | Engine source commit | Executable SHA-256 |
|---|---|---|
| interactive | 94cd7290975926230b9ed49e359fa541d16a33ab | AF763AEBB0E45FB44CB59C4641848262FEAFBE8F5B8ECDF4A5D3E66461C2AAFB |
| cap | b9eead95c7ae5de8124e23b456060a29f0f0bcd3 | E50F215BA166B112E9017ADF3045AE1519806D376980E70040D05ECE25B750CF |
| long | 6bbf0c4ed31039d90c7541b8e7cfc3d7f24d4a65 | 80CD75C63ADA9A963C5A91D49A2C830C27CB7138E6CE989646A8E2B12A8FAB0A |
| final | e1142cbc56ec5850939d2e3bfa3107cae1b7c201 | 1DA8278BCF231598A3C278D8046E37424843F1F9F107BC1EDE08D2B88B53A985 |

The old interactive build was used for early chat and the short control. Its incremental CUDA build was unreliable above 4,096, so keep [baseline.cmd](../../scripts/wave5/baseline.cmd) at the original settings. The cap build ran the first resident 65,536-capacity test. The long directory is the historical short-matrix candidate. Its name predates the Windows commit check. The current [interactive](../../scripts/wave5/interactive.cmd) and [long](../../scripts/wave5/long.cmd) launchers are from e7711ac163683fb0290796157b3ef50d5c1701aa.

## Integration map

* Verified parents were Engine fdb4e896c3290e7c87bd52ab2c5a68a4a87b5f84 and Golden 228e8db0653b1fbc35f66ad2b9bf91055f3bd2bf. Local track worktrees under D:/Projects/w5 cover app, budget, kv, kvlong, reuse, tensor and verify. The coordinator integrated the changes in main and serialized GPU work. Independent audits use the paired Golden checkout.
* Engine fe91385243e1fc7eca15a96c4e554fcf6a9faec4 introduced [budget arbitration](MEMORY_RESIDENCY_ARCHITECTURE.md). Engine f96ab534dab302dbb4124c20d8c29d5618ef0cfd implemented [KV backing](KV_PAGE_OFFLOAD.md). Engine 5d4c458ecf5e223df5d35e8c713a7ce49a1249d0 joined the pools to the normal session API. Engine 5f43b0f0a9f3698dd8692e19016a400ce6d123fb extended high positions after selector changes at 38cbf61038462a78d2946fe615237ecfd24b6966.
* Golden 5ac4a498b0a0ebba0ceaa7760ac59847f576ec06 contains [tensor diagnostics](TENSOR_CORE_QSA_RESULTS.md). See [page replay](QSA_PAGE_REUSE.md) for historical and real traces. Golden de3ca37158db746ef6b89d9d59fb2b873a72bad4 archived the primary production matrix. Golden 2aabaf715ccee01cfd112257b5be833a2f939915 contains the [long trials](LONG_GENERATION_RESULTS.md) and b42c4b6cb0e30079382881629c1497f005f45608 contains the width sweep.
* Golden daab357213e8f2a416d37d88034e38bc633623ae contains the [complete records](../../../Golden/evidence/wave5/runs/) including [budget competition](EXPERT_KV_BUDGET_TRADEOFF.md) and startup checks.

## Decision and open work

The local draft is usable with ordered reference attention. The longest verified single reply was 4,096 tokens. The highest executed session reached 66,572 positions with controlled input. A million-position soak, full sanitizer coverage, long-context quality reference, measured transfer overlap and a CPU crossover study remain open. The performance of async prediction and dynamic policy depends on the workload. Tensor prefill changed generated tokens. Keep it experimental. Native BF16 upstream parity and two inherited answer failures still block general release. Consult [ten acceptance decisions](WAVE5_ACCEPTANCE.md) before promoting any configuration.
