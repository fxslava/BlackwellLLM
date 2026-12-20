# Expert copy submission and router readback

## Wave 7 attribution

Use the [quiet profile](wave7.md) only. The [offline report](../../scripts/q4_dma_attribution.py) observes the winning release edges from q4_gaps.py and intersects the issuing API portion with the owner's 32,768-byte pageable device-to-host copies. The 960 reads correspond to two validated router arrays per 1,024-row layer. Durations are seconds.

| Release residual | In issuing API | After API | Total |
|---|---:|---:|---:|
| Expert H2D | 5.613502 | 6.613351 | 12.226853 |
| KV and descriptors | 0.007765 | 0.265048 | 0.272813 |
| Total | 5.621266 | 6.878399 | 12.499666 |

Submission was the last prerequisite for 12.298069 s, preceding stream or copy lane work for 0.199263 s and event waits for 0.002334 s. These classify the same total. During the expert portion **5.535289 s inside the issuing API** and 1.341740 s after return coincided with router readback. The latter is observational. Inclusive owner synchronization contains useful GPU work and cannot be added to the chain.

All 15,360 expert source bursts were pinned. Their APIs totaled 7.009889 s across all branches. Just 356 calls of at least 1 ms consumed 6.881091 s, of which 6.815015 s coincided with a router read. Of the 356, 329 occurred at zero-based burst indices 14–18. At submission 7,670 calls still had the previous burst pending, and zero had a pending transfer from two bursts earlier within a bank. This agrees with double-buffer reuse fences. The trace cannot establish global queue saturation. It contains no CPU context-switch or WDDM packet history, so driver internals, OS preemption and hardware queue latency cannot be individually identified. The post-return interval includes driver batching and contention by construction.

## Controlled intervention

The [probe](../../scripts/q4_dma_lock.cu) launches a single-thread backlog on the legacy stream to hold the route result for about 14 ms. Two milliseconds after rendezvous a second thread submits one 14,156,032-byte H2D on a nonblocking stream. The owner reads 32 KiB of IDs. The probe verifies both buffers on every run. One warmup and 13 shuffled rounds on RTX 5070, CUDA 13.2, Windows WDDM. Medians in microseconds. Completion and owner time start at rendezvous. Issue time measures the worker's cudaMemcpyAsync call.

| Mode | Owner D2H and wait | Issue | Worker complete | Owner |
|---|---|---:|---:|---:|
| 0 | Pageable blocking | 12059.8 | 14585.6 | 14041.3 |
| 1 | Pinned blocking | 12064.2 | 14589.1 | 14051.6 |
| 2 | Pageable async then stream sync | 12056.4 | 14583.2 | 14051.5 |
| 3 | Pinned async then stream sync | 9.9 | 2531.0 | 14028.1 |
| 4 | Pinned async then event sync | 9.1 | 2527.8 | 14035.2 |
| 5 | Stream sync before pageable blocking | 11.7 | 2532.0 | 14029.6 |
| 6 | Event sync before pageable blocking | 10.3 | 2538.4 | 14054.4 |
| 7 | As 5, pageable worker source | 1225.6 | 3302.4 | 14060.0 |

Moving the wait out of the copy removes the cross-thread stall on this machine even with an empty H2D queue. Pinning the owner destination alone or changing only the API to async retained the stall. The controlled result supports a stream drain immediately before the first router read, or asynchronous pinned readback with an explicit completion fence. Both must still wait before CPU validation. Keep the existing bank lifetime events. Do not equate 5.535 s with recoverable wall time because a new branch may win.

## Reproduce

From Engine use the archived quietTrace folder as $trace. The attribution assumes exactly 32 eight-record bursts per layer and identifies the original pageable route reads by shape. A different burst size requires a different classifier.

~~~powershell
python -B scripts/q4_dma_attribution.py "$trace/turn.sqlite" "$trace/replay.json"
nvcc -O3 -std=c++20 -arch=sm_120 -Xcompiler=/utf-8,/MD,/Zc:preprocessor scripts/q4_dma_lock.cu -o "$build/probe.exe"
~~~

Run the executable through the [GPU lease](../workspace/GPU_LEASE_PROTOCOL.md) and redirect stdout. Private S01 evidence under w8/dma includes stalls.json and controlled.csv. The initial sleep-based timing run had variable wakeups. The reported run uses a spin deadline, with every request at 2,000 µs to timer precision.
