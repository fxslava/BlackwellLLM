# Wave 11 · GPU idle and asynchronous decode

**Keep mapped11 opt-in.** Across three plain runs, median throughput reached 32.77, 28.67, 23.13 and 21.94 tok/s at 128, 4,096, 8,192 and 16,384 prompt tokens. The same-binary comparison gained 9.9% at 128 and 12.1% at 16K. The 35–40 tok/s short-context target remains unmet. No speculative execution, arithmetic change or default switch was introduced.

## Plain connected generation

One RTX 5070 12 GB, Ryzen 5 7500F, 64 GiB RAM. Batch one, one connected Qwen4-35B-A3B-NVFP4 process per arm, four code prompts with reset, 128 generated IDs per turn and 16,544 capacity. These rates are CLI decode totals including the initial selection. They exclude loading and prompt processing. Only the final ID dump is enabled. There are no per-token diagnostic callbacks, profiler or prefill counters in plain runs.

| Plain comparison | 128 | 4K | 8K | 16K |
|---|---:|---:|---:|---:|
| Frozen Query · rounds 1–2, tok/s | 28.97 | 25.54 | 19.78 | 19.05 |
| Final build Query · rounds 4–5, tok/s | 29.75 | 26.13 | 20.50 | 19.56 |
| Final build mapped11 · rounds 4–5, tok/s | 32.71 | 28.67 | 23.12 | 21.94 |
| Matched throughput gain | 9.9% | 9.7% | 12.8% | 12.1% |
| Final Query ms/token | 33.613 | 38.271 | 48.780 | 51.136 |
| Final mapped11 ms/token | 30.571 | 34.887 | 43.256 | 45.598 |

The table reports medians. The final comparison uses opposite orders in rounds 4 and 5. Both arms use the same executable and identical inputs. The later Query control itself ran faster than frozen Query. Use the matched gain. Small differences from individual screening runs remain preliminary. This design does not supply confidence intervals.

### Individual screens and physical timing

The plain columns below are round 1 only. The profile columns are means over 12 selection-to-selection steps of a separate 14-ID short run with context capacity 4,096. GPU idle is the complement of the physical activity union. Overlap is simultaneous resident grouped kernels and expert H2D. Kernels count physical executions, including graph nodes. Blocking counts host API calls.

| Arm | 128 | 4K | 8K | 16K | Step ms | Idle ms | Overlap ms | Kernels | Blocking |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lru | 27.81 | 24.39 | 19.29 | 18.28 | 40.209 | 17.900 | 0.000 | 1865.5 | 93 |
| query | 29.09 | 25.54 | 19.53 | 19.03 | 38.300 | 16.157 | 0.000 | 1865.5 | 93 |
| defer | 29.29 | 26.03 | 21.35 | 19.68 | 37.095 | 15.050 | 0.000 | 1865.5 | 54 |
| merge | 29.85 | 26.31 | 20.57 | 19.57 | 37.386 | 15.227 | 0.000 | 1865.5 | 93 |
| split | 30.58 | 26.47 | 20.97 | 19.83 | 38.160 | 16.282 | 0.640 | 2038.4 | 93 |
| route | 29.70 | 26.03 | 20.50 | 19.51 | 36.480 | 14.240 | 0.000 | 1865.5 | 93 |
| fast11 | 29.82 | 26.35 | 21.72 | 20.64 | 36.586 | 14.526 | 0.000 | 1865.5 | 54 |
| combo | 30.67 | 27.03 | 21.94 | 20.89 | 35.619 | 13.695 | 0.677 | 2038.4 | 54 |
| graph | 29.61 | 25.95 | 20.41 | 19.39 | 38.835 | 16.561 | 0.000 | 1865.5 | 93 |
| shared | 29.85 | 26.24 | 20.73 | 19.72 | 36.385 | 14.141 | 0.000 | 1865.5 | 93 |
| shared11 | 29.87 | 26.24 | 21.72 | 20.65 | 36.579 | 14.270 | 0.000 | 1865.5 | 54 |
| all11 | 30.67 | 27.04 | 22.14 | 20.85 | 35.787 | 13.872 | 0.659 | 2038.4 | 54 |
| mapped | 30.84 | 27.04 | 21.12 | 20.10 | 35.140 | 12.864 | 0.000 | 1865.5 | 93 |
| mapped11 | 32.85 | 28.71 | 23.14 | 21.96 | 32.789 | 11.005 | 0.805 | 2038.4 | 54 |

LRU round 1 also had an unusually slow prefill. Round 2 reached 28.92 / 25.45 / 20.08 / 19.16 tok/s. Isolated route, merge and graph effects are small relative to control drift. The graph did not improve profiled latency. Early shared issue gained only 0.094 ms in the route profile comparison and created no physical shared overlap in that capture. The pinned route alone reduced mean Top-8-to-host visibility from 36.339 to 30.392 µs across all layers and Top-8-to-first-physical-upload from 89.635 to 76.268 µs across layers with misses. Those are single captures.

Across all profiles, 1,325 records were delivered directly in 12 interior steps, 195.383 MB/step and 65.49% hits. Fresh Query achieved 27.37 GB/s during active transfers and 5.10 GB/s over the step. The per-layer miss counts match across the 480 layers. The mapped11 profile overlaps 0.805 ms in 304 of 415 mixed layers. The final-upload-to-missing-reader delay still averages 84.440 µs. Its idle portion fell to 46.622 µs. The 5.511 ms shorter profiled step includes a 5.152 ms reduction in idle. Do not equate that gain to the overlap interval alone.

Independent callback checks give at most 0.0103 ms absolute mean bias per capture and 0.295 ms worst single-step difference. The mapped11 mean bias was −0.000211 ms. The callback and profiler clocks describe the instrumented run. Use the plain rates for decisions.

### Candidate settings

Start with the standard model path and a capacity sufficient for the prompt plus output. These are the options exercised for the candidate.

~~~text
--execution gpu --ctx 16544 --max-new-tokens 128 --prefill-width 1024 --prefill-mode wide
--slots 1024 --attention-backend reference --expert-transfer late --residency fixed
--kv ram --kv-slots 2048 --kv-transfer async --expert-storage pinned --pinned-mib 17408
--early-demand --reclaim-banks --group-decode --protection 0 --query-demand
--mapped-status --async-route --defer-status --skip-merge-clear --split-decode
~~~

Omit the last line to return to Query. This is a research setting for the tested memory budget and GPU. Plain mapped11 admits 18,152,053,956 pinned bytes, 64 more than Query. Mapped status reuses the existing row. On this host the candidate needs 1.94 ms less per token to reach 35 tok/s.

### Wide prefill and ID checks

The matched final-build 12,288-position gate averaged **579.17 tok/s** for mapped11 and **578.95 tok/s** for Query (+0.04%, two runs each). The difference is smaller than the spread of either pair. Across all three mapped11 passes the median was 578.49 tok/s. The separate fresh frozen Query run reached 582.46 tok/s and the earlier Wave 10 report recorded 564.18 tok/s across two runs. Wide prefill is preserved within the observed variation. No speedup claim follows from these small samples.

All ten prefill processes matched the frozen input SHA, [3793, 13], EOS, position 12,291, 217,436,651,520 stream bytes, 190,526,034,688 useful bytes and all other expected counters. All 84 plain turns (10,752 IDs) matched the corresponding Wave 9 digests. All scoped runs produced the same 14 IDs. These checks cover one code trajectory. All 15 connected lifecycle processes shared the same transcript digest.

## What holds up the next token

The connected path is CPU selection from the previous logits, token state setup and embedding, then 40 dependent residual updates. Each layer runs hyper-connection input mixing, GDN or full attention with KV service, the router and a single Top-8 row download. The CPU checks the IDs and scores, sorts by expert ID, reserves hits and selects victims. Nonblocking transfer queues the direct expert uploads. The legacy stream handles shared projections and score conversion. Nonblocking expert compute consumes the required record generations and inputs. It produces one ordered weighted scatter, followed by a gated merge and residual update. The transaction joins before publication. Logits and the next CPU selection close the loop. The per-step boundary for replay is entry into the 993,280-byte selection D2H through entry into the next one.

### Wave 10 inactivity, measured again

I reprocessed the archived Query recording and captured fresh LRU and Query controls before changing the schedule. The old 38.188 ms step contains **15.779 ms** without a kernel, copy or clear from this process. Of this, 1.204 ms preceded any future GPU API in the window, 0.001 ms followed issue of a different future operation, 1.499 ms occurred inside the next operation's API and 13.075 ms occurred after it returned. These are disjoint host-clock classes. Inactivity after return can include stream predecessors, driver packet release, engine arbitration, interference and profiler overhead. No per-packet WDDM release or independent contention counter was available. An unresolved interval cannot be uniquely assigned to one of them.

| First job after each idle interval | Archived Query ms | Fresh Query ms | Dependency or interpretation |
|---|---:|---:|---|
| Output clear | 3.033 | 3.116 | After grouped status join. Removing the clear moves the bubble to merge. |
| Score cast | 2.155 | 2.695 | Same producer FIFO after route download. No explicit wait on uploads. |
| Expert upload | 1.878 | 2.133 | Host route, victim choice and last-reader generation before replacement. |
| GDN | 1.693 | 1.157 | Recurrent and projection chain on the legacy stream. |
| Status D2H | 1.377 | 1.316 | Six grouped kernels and ordered scatter precede the copy on compute. |
| Route D2H | 1.098 | 1.125 | Top-8 row must exist before CPU routing. |
| Hyper-connection read | 0.992 | 1.025 | Next input depends on the previous residual. |
| KV descriptor H2D | 0.684 | 0.738 | Index visibility, CPU lookup, packing and transfer. |
| Other operations and boundaries | 2.869 | 2.852 | Complete transition and owner tables in Golden. |

The table measures **delay before work**. Execution costs are separate. In fresh Query, 82 clears themselves occupied 0.033 ms. The precise transitions account for 3.113 ms from status to result clear, 2.244 ms from expert H2D to cast, 2.102 ms from route to H2D and 1.316 ms from scatter to status. See Golden evidence/wave11/release.json for adjacent operations and residuals. The same interval can be visible inside a blocking host call, so adding host blocked time to these totals double counts it.

**93 blocking calls.** Forty route copies, PLE status and logits account for 42 synchronous copies. Ten full-attention layers join KV metadata events. Forty grouped stream synchronizations and the final transaction stream synchronization account for 41. The APIs span 25.682 ms per fresh Query step including active work. The separate 471.417 stream waits comprise 320 leases, 110.417 overwrite protections, 40 input fences and one PLE ticket. Their aggregate API time was 0.459 ms. Of 3,840 rank waits, 1,315 were issued before the matched predecessor completed. Matched overwrite predecessors had finished, but 704 generations were unset and 110 fell outside the trace. That observation does not justify removing last-reader protection. See the [synchronization audit](wave11-sync.md).

**1,865.5 launches.** Hyper-connection reads account for 565, GDN 420, grouped experts 240, shared experts 200, normal attention scopes 167.5, KV service 20, joins 80, router 80, cast and merge 80, PLE eight, embeddings four and logits one. The fractional mean comes from context-dependent attention work. Launch API time was 6.871 ms. The grouped graph reduces host kernel submissions by 240 and adds 40 graph launches plus 240 argument refreshes. The GPU executes the same six kernels per layer. In the graph capture direct launch service took 6.165 ms, updates 1.031 ms and graph launches 0.649 ms. The node-level recording exposes both the launch stream and internal graph stream. See [graph experiment](wave11-graph.md).

### The final upload and the first reader

For every layer with misses, take the latest physical expert H2D end and the first bank_scales entry that reads a newly delivered record. Kernel entry is observable. The first memory instruction within a kernel is not. There were 431 qualifying layers and 49 all-hit layers per capture. The archived Query mean was **79.329 µs**, fresh LRU 71.955 µs and fresh Query 93.382 µs (median 69.953, p95 129.666). The earlier estimate of about 165 µs does not hold for this definition. Averaging the archived delay separately over every upload would instead give 187.489 µs and overweight multi-miss layers.

The fresh Query mean resolves into 62.479 µs from final upload to score cast, 27.758 µs through shared work and status clear, and 3.145 µs to reader entry. The shared input fence covers this work. The grouped launch entered the host API on average 159.173 µs **before** the last upload ended. Its reader waited on the input fence and all eight leases. This is a genuine dependency of that schedule.

A separate check intersected physical uploads with the interval from the later of launch return and the last visible stream/event prerequisite to actual kernel entry. In all 431 Query miss layers, the cast was already submitted with no observed remaining predecessor before the final transfer ended. Across these layers 7.080 ms per step of active transfer intersected this wait. No cast ran during those transfers. Shared projections were behind the cast. This excludes late cast submission and an explicit upload-to-cast event as general explanations. The transfer and grouped compute streams already use cudaStreamNonBlocking. Legacy stream execution does not supply an implicit barrier to these streams. Host route visibility is essential and synchronous routing can interrupt issue. Simply pinning that row and using an event did not produce routed overlap.

## Interventions and safety

All switches default off. They require grouped GPU decode. The controls retain the original arithmetic, expert sorting, wide prefill and attention paths. A one-row prefill tail may take the single-row path.

* **route** replaces the synchronous 64-byte ID/score copy with a producer-stream async copy into one additional budgeted pinned row and a visibility event. The host still needs the row. **shared** adds early issue of score rounding and shared projections after this snapshot and before the host join. The visibility event comes before these kernels. It covers only the copy. A real observation callback preserves the original issue order.
* **split** submits resident projections on the nonblocking compute stream after issuing the miss burst. A completed route download proves the activation input is ready. Resident work waits only on its own prior generations. It writes its own rows. The remaining ranks wait on the input fence and upload generations. Both phases share the invalid flag and use one scatter in the original order. Unmixed layers retain one group. There are 415 mixed layers in 480. Five extra kernels per mixed layer add 172.917 launches per step. In split alone, physical overlap appeared in 287 of 415 mixed layers. The first resident reader must never be treated as the reader of a new upload.
* **defer** removes 39 nonterminal host stream joins and adds 39 device waits. The final compute event covers scatter and any status download. The legacy continuation waits on it. Mappings, generation handles and hit statistics remain private. The next route joins and checks the pending row before any new lease. The final layer stays joined. Cancellation or invalid state drains and discards provisional work. Immediate groups can publish immutable tags after stream completion before checking status, then cancel on failure. Transaction output remains gated.
* **merge** omits the native grouped result clear. Merge assigns the complete output. It does not read the previous result. This leaves ordered scatter and BF16 boundaries unchanged. **fast11** combines defer and merge. **combo** adds split. **all11** adds pinned route to combo. **shared11** combines shared with fast11.
* **graph** uses an explicitly instantiated six-node grouped graph patched at each invocation. Its launch remains behind input and lease waits. It cannot be combined with split.
* **mapped** uses the device address of the existing pinned 224-byte status block. The host zeros the row after the previous join. Only the GPU may write it during the group. Invalid inputs set the sticky word. There is no host polling, valid-path flag traffic from the kernels, device clear or per-group status DMA. The same completion events still gate host inspection. Failure to acquire a mapping aborts setup. **mapped11** adds this to all11. See the [independent review](wave11-review.md) for boundaries and failure modes.

### What changed on the candidate

The mapped11 trace had 54 blocking calls per step, comprising two synchronous copies, 40 route and ten KV event joins, one final grouped join and one transaction join. Stream waits increased to 510.417. Direct host launches increased to 2,038.417 while API launch service measured 6.837 ms. Clearing fell from 82 to two calls. There were no per-layer 224-byte readbacks. Inactivity split into 1.054 ms before any future launch API, 0.008 ms after some other issue, 0.260 ms inside the next API and 9.683 ms after its return. The latter had no remaining observable in-window stream or event predecessor in the idle interval. The corresponding 13.109 ms for Query is also unresolved below the API boundary.

## Critical path and further work

Across all 14 captures, 168 interior steps and 2,393,404 nodes passed 5,376 reverse checks. Every path reproduces its selection interval by construction. The independent progress-clock comparison below checks the boundary choice. A fixed-delay critical chain can run through a fitted device start residual while another engine is transferring data. Thus its residual cost can exceed physical GPU idle.

| Mean winning chain contribution, ms | Query | mapped11 |
|---|---:|---:|
| Device start residual | 20.676 | 15.691 |
| GDN | 4.542 | 4.549 |
| Hyper-connection read | 3.196 | 3.167 |
| Grouped experts | 2.471 | 1.316 |
| Logits | 1.667 | 1.665 |
| Normal attention scope | 1.332 | 1.312 |
| Between host calls | 1.129 | 1.437 |
| Other services and joins | 3.287 | 3.652 |
| **Total** | **38.300** | **32.789** |

By layer, the same totals average 1.010 → 0.866 ms per full attention layer and 0.864 → 0.730 ms per recurrent layer, including MoE. Outside the 40 layers the chain accounts for 2.279 → 2.230 ms. These are profiled short-context results. At long contexts only the matched plain measurements support conclusions.

### Ranked experiments after Wave 11

Each number below is **modeled ms saved from the 32.789 ms mapped11 profile**, with a fresh Max-Plus solve. Fixed retains fitted release residuals. Batch adds the last eligible later host API before long device gaps as a possible prerequisite. Order instead preserves a same-layer final transfer completion observed inside a release gap. These are alternative assumptions. Effects interact and cannot be summed.

| Intervention | Fixed | Batch | Order |
|---|---:|---:|---:|
| 2× QSA and GDN kernel service | 3.049 | 3.056 | — |
| Halve launch service plus GDN and hyper-connection read release delays | 1.698 | 3.985 | — |
| Remove host gaps | 1.436 | 2.890 | — |
| 2× GPU expert service | 0.658 | 0.649 | 0.658 |
| Halve host launch service alone | 0.333 | 2.659 | — |
| 2× PCIe service above a 1 µs floor | 0.018 | 0.018 | 3.486 |
| Remove expert DMA service | 0.000 | 0.000 | 4.857 |
| Combined host-gap removal, 2× experts, QSA, GDN, staging and link | 5.169 | 6.624 | 7.713 |

1. Target GDN and hyper-connection reads first. Together they account for 985 launches. Try one stable subregion with immutable graph nodes or a fusion preserving each BF16 boundary. Use the actual grouped graph result as a warning about per-layer rebinding costs. Halving launch service alone has much less robust value.
2. Investigate cast and shared release using packet-level scheduling evidence. Halving setup release delay saves 2.387 or 1.016 ms in the two primary models. The PCIe sensitivity changes radically with the assumed cause. Check simultaneous copy-engine activity and compute admission before investing in bandwidth. Early shared issue alone did not create physical overlap.
3. Shorten route visibility and full-attention metadata waits with explicit generation ownership. Even with mapped status and deferral, 40 route and ten KV host decisions remain. Halving synchronization tails alone recovers only 0.212 ms in the fixed model. Preserve overwrite and rollback fences.
4. Retest the candidate over independent prompts, longer sustained sessions, cancellation inside a pending GPU group and quality gates before promotion. Measure plain throughput again after each change. No extrapolation from profiled 128-token windows to 16K or to unprofiled combined throughput is justified.

The combined replay projects about 36.2 to 39.9 tok/s **on the profiled graph**. This assumes several independent twofold improvements. Only the plain runs establish achieved throughput. This projection does not establish a hardware ceiling. The 35–40 tok/s target requires 28.57–25.00 ms per token.

## Reproduction and limits

The paired local branch is experimental/wave11-async-execution. The frozen Engine d99a944 and Golden 65dd403 refs are unchanged. The slot owner serialized all GPU processes through the queue and precision mutex. Five isolated child pairs covered reconstruction, synchronization, two-phase execution, graph dispatch and independent review. GPU work ran only under the parent.

Build fresh ordinary and research trees with PowerShell 7 from Engine. Set $build to a fresh per-revision directory inside the assigned build root. Set $g to the paired Golden checkout. Use the existing toolchain and local dependencies. The recorded builds used MSVC 14.43.34808, CUDA 13.2, sm_120 and Nsight Systems 2026.2.1. Reuse an approved local dependency cache with the corresponding FETCHCONTENT_SOURCE_DIR entries if building offline.

~~~powershell
$env:VCToolsVersion = '14.43.34808'
foreach ($mode in 'OFF','ON') {
    cmake --preset core-release -B "$build/$mode" -DCMAKE_CUDA_ARCHITECTURES=120-real -DBLACKWELL_Q4_DRAFTS=ON "-DBLACKWELL_QSA_RESEARCH=$mode" -DUSE_SILERO_VAD=OFF "-DBLACKWELL_GOLDEN_DIR=$g"
    if ($LASTEXITCODE) {throw 'configure'}
    cmake --build "$build/$mode" --config Release --target blackwell_llm --parallel 3
    if ($LASTEXITCODE) {throw 'compile'}
}
cmake --build "$build/OFF" --config Release --target validation_tests --parallel 3
$exe = "$build/OFF/src/apps/Release/blackwell_llm.exe"
$traceExe = "$build/ON/src/apps/Release/blackwell_llm.exe"
~~~

Validation uses the Q4*:*Moe*:*MoE* filter with private redirected streams under the same lease. Golden evidence/wave11/README.md supplies commands for the connected runner, Nsight extraction, comparative timeline and offline replay. See tests.json for build hashes and test names. Q and QT were the frozen ordinary and research binaries. R/RT used 7d1f777, G/GT bd4a79b, H/HT 49d2831 and M/MT a33971f. The intervening e73787f extended the H negative tests without changing runtime sources. Later changes are documentation and evidence. A failed profiler launcher import before model startup produced no recording. The fix is included and only successful captures are analyzed.

The final build passed 130 selected tests. New coverage includes poisoned scratch, pinned route snapshot reuse, changed graph addresses and ranks, malformed resident and incoming scales through real GPU status, pending-tag rejection, cancellation and cold retry. The 28 offline unit tests passed. The lifecycle runs reject insufficient pin, RAM and VRAM budgets, admit a fresh retry, cancel at position 144 and repeat positions 136, 144, 269 after reset. The fixture verifies continued generation and identical transcripts. It does not inject a fatal device error into a live generation transaction. No broad quality reassessment was run. The inherited upstream parity question and 5/7 answer gate remain open.
