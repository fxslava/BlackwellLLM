# Qwen4 memory and resource planning

These formulas describe one draft-enabled BF16 Qwen4 chat session with original GPU KV on Windows x64. They do not describe dense inference or the legacy ordered path. `--inspect` estimates a plan without loading the weights. `session.effective().q4` exposes the admitted plan. Use the numerator in each `*_bytes=planned/budget` pair for planning. Inspecting a plan does not reserve memory.

## Admission

[Configuration](../../src/core/inference_config.cpp) takes the smaller of available physical RAM and available Windows commit, leaves 8192 MiB headroom and caps the result at the requested budget or 65536 MiB, whichever is smaller. GPU admission takes the minimum of the requested VRAM budget, 9216 MiB, and CUDA free bytes after leaving 1536 MiB. The default pinned cap is 96 MiB. All CLI budget flags use MiB (1,048,576 bytes). C++ budgets use bytes. The local plan includes separate allowances of 2144 MiB host and 1024 MiB device for overhead.

The [slot planner](../../src/core/q4_tuning.h) can reduce unpinned capacity with automatic tuning. Explicit slot counts must fit. A streaming plan needs at least 513 total slots. Model creation checks RAM and commit again before preloading, verifies expert and pinned sizes, then checks the 1536 MiB device reserve. Another process can change available memory between checks. If construction fails, free resources or lower the budgeted workload and construct a fresh session.

## Allocation ledger

| Allocation | Bytes or formula | Lifetime and owner |
|---|---:|---|
| Dense BF16 model tensors | 5,650,704,640 | [TextWeights](../../src/core/q4_weights.cpp), session lifetime |
| Initial host experts | 40 × 256 × 1,769,504 = 18,119,720,960 | [ExpertCache](../../src/core/moe_storage.cpp), preload peak for either placement |
| Device expert slots | slots × 1,769,504 | One contiguous allocation, including transient banks |
| Expert scalar copies | 10,240 × 6 × 4 = 245,760 | Host-side projection factors |
| Expert pinned staging | 16 × 1,769,504 = 28,312,064 | Two reusable halves plus 224 separate pinned status bytes |
| CPU team activation transport | 9 × 2048 × 4 = 73,728 | Additional pinned bytes only for hybrid execution |
| PLE reader | Hybrid 64 MiB cap, RAM 20,480,458,752, SSD zero resident table | Hybrid admits whole tagged 136-byte slots. All modes use a fixed reader workspace |
| Owner route workspace | 98,304 | Two integer arrays and one float array for 8 × 1,024 assignments |
| PLE hashes and lookup key | 128 × max(64, W) + 129 | Use configured width for batched prefill and prompt chunk for serial execution |
| Generation host vectors | 248,320 × 8 = 1,986,560 | Planned FP32 logits and integer ranks. Sampling allocates ranks when needed |
| Initial dense upload | 16 MiB | Released before runtime staging, take the larger pinned peak |

The four measured checkpoint shards occupy 46,877,949,588 bytes on disk. Ordinary input streams read tensor ranges. The loader releases expert source descriptions and handles after preload. The [PLE reader](../../src/core/q4_ngram.h) owns its separate source and cache. There is no permanent full checkpoint mapping. The OS may keep file cache pages. Exclusive ownership reduces host expert payload as slots fill. At 1024 populated slots it saves 1,811,972,096 bytes relative to replicas. Both policies still require the complete initial host bank. See [residency](residency.md) for staging ownership.

### State and scratch

For context capacity C let P = ceil(C / 16). [PageStore](../../src/core/kv_pages.h) holds 10 × (P + 1) original pages, including one spare per attention layer for copy-on-write. Each page contains 16 rows of 512 BF16 keys and 512 BF16 values, or 32,768 bytes. [QsaCache](../../src/core/q4_cache.h) adds 16P + 4 device bytes and 16P × 10 × 64 + 4 pinned bytes for descriptors and status. Host page metadata separately accounts for bindings, slots and pending transactions. With C = 384 the device KV subtotal is 8,192,388 bytes. KV payload stays on the GPU.

[DecoderState](../../src/core/q4_state.h) stores FP32 state. The live and provisional copies each hold 30 × (32 × 128 × 128 + 3 × 8192) GDN state and convolution words, 10 × 3 × 128 raw indexer tail words and 2 × 9 × 8192 PLE words. Completed indexer groups add 10 × floor(C / 4) × 128 words once. At C = 384 these total 133,429,248 device bytes. Commit swaps the provisional state into service. A cancelled transaction discards the provisional changes.

For configured width W, [DecoderSession](../../src/core/q4_session.h) uses 2048 × max(64,W) bytes on each of host pinned and device sides for PLE rows. Scratch is 8 MiB plus 40,960 FP32 words per configured row when W exceeds eight. Two 8192-wide activation planes, two 2048-wide vectors and four injection values take 20,484 words per active row. Hyper-connection and expert temporaries reuse the remaining arena across layers. The planner avoids double-counting the mixer scratch. Short tails do not shrink these allocations. Serial and small modes keep the original workspace.

| Configured W | Device workspace bytes | Total pinned bytes | Planned device bytes |
|---:|---:|---:|---:|
| 1 or 8 | 8,519,680 | 28,689,124 | 8,686,559,876 |
| 128 | 29,622,272 | 28,820,196 | 8,707,662,468 |
| 256 | 50,855,936 | 29,082,340 | 8,728,896,132 |
| 512 | 93,323,264 | 29,606,628 | 8,771,363,460 |
| 1024 | 178,257,920 | 30,655,204 | 8,856,298,116 |

Calculated for GPU-only execution at C = 384, 1024 expert slots and the device allowance above. W caps an execution tile. The 384 positions here are a worked example. For managed RAM and larger contexts see [scaling](../qwen4/scaling.md).

### Allocation lifetime

The [planner](../../src/core/inference_config.cpp) charges the route arrays, hash rows and lookup key to host workspace. At W = 1,024 these add 229,505 bytes. The asynchronous reader drains before reuse on all exits. The key is consumed immediately and the migration callback is borrowed only for the synchronous invocation. Queued kernels retain the device records through the bank event. The [allocation audit](../qwen4/allocations.md) separates startup, lazy KV backing, steady tasks and teardown. The initial pinned upload has a different lifetime from the bank ring.

## Interpreting historical Wave 4 process measurements

On the RTX 5070 host, the pre-integration CPU-first CLI control at C = 384 with 1024 slots planned 20,466,311,620 host, 8,686,559,876 device and 28,762,852 pinned bytes. Windows peak process working set measured 18.42 GB and peak process commit 26.27 GB in that run. NVML reported 9.89 GB peak system GPU use from a 2.15 GB baseline. The integrated 128-row GPU replica CLI plan reported 20,466,214,436 host, 8,707,662,468 device and 28,820,196 pinned bytes. It measured 18.42 GB working set, 26.27 GB commit and 9.92 GB system GPU peak from 2.07 GB baseline. The separate private 4096-token eager study reached 18.39 GB working set, 26.65 GB commit and 9.46 GB system GPU use. These GB values are decimal.

The working set counts resident process pages. Commit counts virtual memory backed by the system commit limit, including driver/runtime effects. It cannot establish actual disk paging. Peak GPU includes other WDDM clients. Sampling every 25 ms can miss short spikes. The planner's allowances are conservative estimates of overhead, not enforced process-wide quotas. The observed process commit exceeded the planned host total. Keep headroom for runtime allocations and other users.

The session owns its resources through teardown. Reset drains the expert cache and invalidates history while retaining session allocations. There is no cross-session reservation service. A future unified manager would need to coordinate changing machine-wide budgets, distinguish reserve from high-water use and honor the same last-consumer and rollback dependencies.
