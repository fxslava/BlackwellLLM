# Wave 12 Â· Native CUDA graphs for single-session decode

**Mask 31 reached 38.00 tok/s at 128 prompt tokens**, inside the 35–40 research target, compared with 32.01 for the same-binary mapped11 control. Both runs also beat the historical 32.77 tok/s. All 4608 plain IDs matched. This is a result for a single connected Qwen4-35B-A3B-NVFP4 session on one RTX 5070. Keep the feature opt-in.

## Plain connected results

Each ordinary run used the same executable with 16,544 capacity, the frozen code corpus and 128 generated IDs per turn. The CLI reports initial selection and all decode work, excluding model load and prefill. Only the final token dump was enabled. Each process reset between lengths. The matched pair ran eager first in round one, graph first in round two. Other regions were screened once.

| Arm, tok/s | 128 | 4096 | 8192 | 16384 |
|---|---:|---:|---:|---:|
| mapped11 round 1 | 31.50 | 27.96 | 22.63 | 21.56 |
| mapped11 round 2 | 32.52 | 28.53 | 23.16 | 21.70 |
| hc12 | 35.23 | 30.57 | 23.85 | 22.52 |
| shared12 | 33.17 | 29.10 | 23.15 | 21.72 |
| experts12 | 32.96 | 28.85 | 23.34 | 22.12 |
| attention12 | 32.87 | 28.71 | 23.36 | 22.07 |
| all12 | 36.46 | 31.24 | 24.36 | 23.12 |
| fast12 round 1 | 38.07 | 32.52 | 25.22 | 23.81 |
| fast12 round 2 | 37.93 | 32.52 | 25.39 | 23.87 |
| **fast12 mean** | **38.00** | **32.52** | **25.305** | **23.84** |
| Gain over paired eager mean | 18.7% | 15.1% | 10.5% | 10.2% |

The first control had unusually slow wide prefill at 4K, 8K and 16K (359, 442 and 442 tok/s). It remains in the comparison. Even against the faster second control, second-round gains were 16.6%, 14.0%, 9.6% and 10.0%. The samples do not provide confidence intervals. The first plain control also overlapped a short CPU-only offline analysis during process startup. No competing model or GPU experiments ran.

## Preparation cost

Ordinary round-one setup measurements include the split expert variants where enabled. Upload includes synchronization before the first request. The table gives host elapsed service per stage. The cost of the surrounding model load is excluded.

| Arm | Executables | Nodes bound | Capture ms | Instantiate ms | Upload ms | Free VRAM decrease MiB |
|---|---:|---:|---:|---:|---:|---:|
| hc12 | 82 | 2032 | 2.937 | 6.144 | 2.406 | 10 |
| shared12 | 80 | 320 | 1.355 | 2.337 | 0.540 | 6 |
| experts12 | 15 | 68 | 0.711 | 0.343 | 0.143 | 0 |
| attention12 | 90 | 1350 | 2.891 | 4.580 | 2.188 | 12 |
| all12 | 227 | 3830 | 6.531 | 13.036 | 5.743 | 30 |
| fast12 | 227 | 3830 | 6.387 | 13.393 | 5.284 | 30 |

Mask 31 took 25.064 and 25.515 ms in summed setup stages across the two rounds. The main host handle table object occupies 7152 bytes. The session reuses staging and pinned rows. Additional explicit device storage is 448 bytes for the binding. The driver also consumes memory. Both ordinary runs measured a 30 MiB decrease in device-wide free bytes around preparation. This is a coarse measurement affected by allocator granularity, lazy loading and desktop activity. Zero observed change for experts12 does not mean zero storage. Pinned admission stayed unchanged. Setup timing and memory readings are in Golden summary.json under each trial.

## Reproduction

Build the paired experimental/wave12-cuda-graphs sources as in [Wave 11](wave11.md#reproduction-and-limits). The runtime for the final measurements is Engine 7743330. Use the ordinary build for rates, the research build for NVTX and Nsight Systems node tracing. The paired Golden evidence/wave12/README.md supplies the commands and replay checks.

Use this configuration on a host with sufficient committed memory, pinned storage and VRAM. All changes remain opt-in in the Q4 draft build. Omitting the final switch selects the same-binary mapped11 eager control.

~~~text
--execution gpu --ctx 16544 --max-new-tokens 128 --prefill-width 1024 --prefill-mode wide
--slots 1024 --attention-backend reference --expert-transfer late --residency fixed
--kv ram --kv-slots 2048 --kv-transfer async --expert-storage pinned --pinned-mib 17408
--early-demand --reclaim-banks --group-decode --protection 0 --query-demand
--mapped-status --async-route --defer-status --skip-merge-clear --split-decode
--native-graphs 31
~~~

| Mask bit | Capture and dispatch | Isolated trial |
|---:|---|---|
| 1 | Hyper-connections, recurrent blocks, delayed merge and residual, final mixer and logits | hc12 |
| 2 | Top-8 router and the separate BF16 score cast and shared projections | shared12 |
| 4 | Split expert tails, including the terminal scatter | experts12 |
| 8 | Full attention and KV append, then sparse attention and output projection | attention12 |
| 16 | Mirror the final Top-8 row to pinned memory in the router. Requires bit 2 | fast12 versus all12 |

Mask 15 combines the four graph regions. Mask 31 adds the mapped route. The historical six-node experiment remains separately selectable with its original restrictions. The graph plan rejects dynamic budgeting, early shared issue, compressed or dense KV, tensor attention, hybrid schedules and incomplete mapped11 prerequisites. Prefill, including a one-token prefill tail, and calls with tensor observation callbacks follow eager execution.

## Dependency and lifetime model

A selection interval starts at the synchronous logits readback and ends at entry to the next readback. The CPU selects the next ID, starts PLE staging, copies committed state to its private shadow and issues the embedding. The following dependencies determine how much can be submitted at once.

1. With bits 1 and 2, each recurrent graph runs the preceding layer's merge and residual, HC read, all 14 GDN kernels, HC join, MLP HC read and the router. Layer zero starts at its first HC. At layer one the preceding residual runs separately before the PLE ticket wait. The embedding uses the selected ID, and PLE retains its dynamic row, producer wait and status readback. The final graph consumes layer 39, the five-kernel output mixer and vocabulary projection.
2. On full-attention layers the CPU prefetches and reserves the append position. A graph projects Q, K, V and index inputs, normalizes, rotates, ranks and appends BF16 KV into the fixed ring. Position travels in four spare bytes of the existing single-row PLE staging allocation and upload. The producer's event precedes the first indexer. A pooled variant publishes a key every fourth position. Long sessions switch to radix selection at position 4096. The CPU still downloads support IDs, checks generations, leases pages and updates the device table. The sparse attention graph waits behind that upload and any fault events. An oversubscribed page union retains ordered eager overflow and projection. Both branches rejoin before the post-attention HC and router.
3. Top-8 results must be visible to the CPU before validation, sorting, cache decisions and DMA. The optional mirror copies the final ID and FP32 score bits to the existing pinned row inside the single-warp router, including the invalid-row sentinel. The producer records the same visibility event. The host waits before reading the row. The original scores remain on device for rounding. A separate shared graph runs in the original input-fence sequence.
4. The nonblocking expert stream waits on resident generations before the first subset and on the shared-input event and missing generations before the terminal subset. Direct uploads, overwrite protection and the original eight reader records remain. The existing scales kernel publishes a single per-phase binding into 448 allocated device bytes. It carries the leased record addresses, factors, scratch, mapped status and original permutation. The same FIFO consumes it before the next overwrite. Seven resident variants have four nodes each. Eight terminal variants have five including one ordered scatter. Unmixed batches use the terminal variant alone. This removes Wave 11's 240 node updates per token without adding a descriptor copy or publisher kernel.
5. The expert completion event gates the producer's next residual. Invalid-only stores share the existing mapped status row across both phases. The next route joins and checks the pending group before any new lease. The final group joins immediately. Page sealing, state commit and CPU selection retain their fences.

Generation owns the dense table and borrows one fixed decoder workspace, cache and immutable weight set. Setup captures on a private nonblocking stream for each of the two transactional addresses, instantiates and uploads before the first request. Independent nodes share one handle across planes. Native expert handles and their binding live in the expert batch. The startup checks for reserve and process commit run after graph preparation. A failed capture ends capture, unwinds the definition and previously built handles and restores the original plane. Runtime selects the actual pending address, independent of position, and rejects unknown addresses or missing handles.

Replay uses the legacy producer FIFO or the existing nonblocking expert FIFO. Reset retains storage and executable bindings. Cancellation and exceptions drain producer, transfer and expert work, cancel provisional leases and restore committed history using its original prefill/decode boundaries. A failed drain prevents reuse. A change to immutable storage, device or plan requires rebuilding the owner. No session or graph sharing across engine threads is supported.

## Physical measurements and critical path

An RTX 5070 under WDDM ran one connected process at a time through the workspace mutex. For every diagnostic arm, Nsight Systems recorded 14 visible IDs with a 128-token prompt and 4096 capacity. Twelve interior selection intervals contribute to the means. The frozen Wave 11 profile was first replayed independently at 32.789 ms with 11.005 ms inactive, including 9.683 ms after API return. The following measurements come from a fresh matched build. Instrumented times are separate from the ordinary throughput trials.

| Arm | Step ms | Idle ms | Idle after return ms | Direct launches | Graph launches | Direct API ms | Graph API ms | Blocking ms | Resident overlap ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mapped11 | 32.778 | 11.156 | 9.763 | 2038.42 | 0 | 7.046 | 0 | 20.693 | 0.803 |
| hc12 | 30.398 | 8.622 | 7.260 | 932.42 | 52 | 3.401 | 0.794 | 22.222 | 0.797 |
| shared12 | 32.349 | 10.546 | 9.213 | 1718.42 | 80 | 5.859 | 0.695 | 21.212 | 0.792 |
| experts12 | 32.261 | 10.539 | 9.217 | 1700.08 | 74.58 | 5.902 | 0.422 | 21.313 | 0.882 |
| attention12 | 32.832 | 11.010 | 9.671 | 1850.92 | 20 | 6.363 | 0.256 | 21.410 | 0.785 |
| all12 | 29.518 | 7.553 | 6.260 | 86.58 | 186.58 | 0.701 | 1.766 | 23.814 | 0.871 |
| fast12 | 28.152 | 6.405 | 5.065 | 86.58 | 186.58 | 0.741 | 1.803 | 22.379 | 0.861 |

Every arm executed 2038.42 physical kernels per token, including 565 HC reads, 80 HC joins, 420 GDN, 200 shared and 80 router kernels. Mask 31 covers 1951.83 with graphs. Four embeddings, eight PLE kernels and 74.58 binding producers remain direct. Direct and graph submissions total 273.17 per token, down 86.6%. Copies and event APIs are accounted separately. The profiler found zero graph updates, zero update time and no recurring capture, allocation or upload on the engine thread. Launch service fell from 7.046 to 2.543 ms. All arms retained 54 blocking calls and 510.42 stream waits. Wait API service was 0.415 ms eager and 0.421 ms with mask 31. Blocking spans useful work as well as gaps. Adding it to GPU inactivity would double count time.

The first four bits together saved 3.260 ms in this profile. Eliminating the 40 small route copies saved another 1.366 ms with the same graph launch count. All captures preserved 1325 direct expert uploads and identical per-layer miss counts across 480 layers, 415 of them mixed. In mask 31 the final expert upload to first missing reader averaged 76.568 microseconds in 431 layers with misses. Overlap is the physical intersection of resident kernels and expert H2D. An earlier resident reader does not consume any missing record.

### Max-Plus reconstruction

The reconstruction expands serial graph nodes on the launching FIFO and associates delayed residuals with the preceding layer. Each start follows the maximum of host issue, FIFO, explicit generation and applicable DMA dependencies plus a fitted release delay. A reverse pass independently tests reachability and scenario costs. Seven traces supplied 84 intervals, 1,035,472 DAG nodes and 2688 reverse checks. The worst interval disagreement with the independent progress clock was 0.105 ms. The raw graphs and per-arm profiles are in Golden.

| Winning chain ms | mapped11 | all12 | fast12 |
|---|---:|---:|---:|
| Device start delay | 15.571 | 12.562 | 11.161 |
| GDN | 4.550 | 4.629 | 4.691 |
| HC read | 3.174 | 3.237 | 3.220 |
| Logits | 1.615 | 1.716 | 1.616 |
| Host gaps | 1.517 | 1.327 | 1.368 |
| Expert kernels | 1.324 | 1.345 | 1.347 |
| Normal attention | 1.318 | 1.311 | 1.312 |
| Shared expert | 0.758 | 0.742 | 0.745 |
| Host launch service on chain | 0.679 | 0.457 | 0.462 |

These are selected contributions. Fitted delays can run concurrently with DMA, so their sum can exceed physical idle. The largest remaining inactive intervals in fast12 preceded expert uploads (2.017 ms) and score conversion (1.643 ms). The recording cannot uniquely attribute a delay after API return to a particular driver or hardware mechanism. The strongest isolated result came from HC/GDN. Attention alone was effectively flat under instrumentation. These single captures do not establish significance for small effects.

## Correctness, recovery and wide prefill

All 36 plain turns matched their corresponding frozen output digests and the same-binary eager IDs. All seven scoped recordings matched the same 14 IDs. The mapped11, all12 and fast12 lifecycle processes produced the same transcript digest. Each continued from position 136 to 144, cancelled a new turn after three visible IDs, returned to position 144, retried to 269, reset and reproduced positions 136, 144 and 269. Pin, RAM and VRAM rejection and admission on retry were also exercised.

The ordinary validation binary passed 133 selected tests across 38 suites. Coverage includes partial capture unwind and retry, unknown planes and missing handles, repeated replay, mixed hit and miss subsets, changed permutations, invalid scales, pending group cancellation, poisoned scratch, mirrored valid and nonfinite router rows and bytewise attention index and KV ring comparisons at pooling, wrap and rank boundaries. The 34 offline tests passed. This covers one connected code trajectory with synthetic operator tests. A fatal device fault during connected generation was not injected. Broad model quality, other devices, other drivers and all larger capacities remain unverified.

The dedicated 12,288-position prefill gate returned [3793, 13] then EOS at position 12,291 on all four runs. The input hash, 217,436,651,520 streamed bytes, 190,526,034,688 useful bytes and all other frozen counters matched. Eager measured 579.69 and 582.74 tok/s. Mask 31 measured 581.91 and 584.32. The 0.33% difference in means is within the observed variation. This supports preservation of wide prefill.

## Time to first token

The diagnostic grid enables prefill statistics separately from the plain trials. TTFT starts after chat encoding and ends at initial selection. It includes prompt processing and excludes model and graph load. First decode measures the subsequent first single-row forward. Each entry is one observation.

| Prompt tokens | Eager TTFT ms | Mask 31 TTFT ms | Eager first decode ms | Mask 31 first decode ms |
|---:|---:|---:|---:|---:|
| 128 | 684.589 | 684.043 | 46.043 | 41.601 |
| 4096 | 6883.287 | 6889.991 | 50.922 | 47.118 |
| 8192 | 13970.060 | 13946.348 | 63.321 | 58.838 |
| 16384 | 28331.148 | 28243.876 | 80.637 | 75.413 |

The TTFT differences are small and change sign. The measured gain comes primarily after the initial selection. All eight diagnostic grid turns also matched the eager IDs.
