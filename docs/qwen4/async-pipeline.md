# Wave 8 asynchronous staging controls

[Pipeline fixture](../../scripts/q4_pipeline_probe.cu) · [Overlap reader](../../scripts/q4_pipeline_probe.py) · [Wave 7](wave7.md)

**Keep the single upload worker and two pinned halves.** A second submitter failed to beat the best single-worker schedule here. In the [connected comparison](wave8.md#controlled-alternatives) neither the stream query nor the third slot improved 12K time. These isolated results cannot predict decoder throughput.

## Conditions and measurements

Windows WDDM, RTX 5070, CUDA 13.2, Release SM120. Each timed interval starts at the owner handoff and ends after the current compute and the next upload drain. The current synthetic layer executes two passes over 32 real Q4 BankGroup launches with eight experts and 32 assigned rows per expert. The next layer copies all 256 records, 452,993,024 bytes. These are separate device banks. The fixture uses contiguous synthetic host bytes with one memcpy per expert. Model loading, routing, verification and teardown are excluded. The same owner issues a 4 MiB H2D at the compute midpoint on a high-priority stream. Its dependency on the current group, copy and consumer wait approximate an urgent KV request. CUDA priorities do not guarantee DMA preemption.

Medians in ms over seven shuffled repetitions per mode after a warmup. Compute and urgent times use CUDA events. Compute includes the urgent dependency. Recycle includes waiting for the descriptor and its completion event. Do not add columns. Other CPU activity and WDDM introduce substantial variation. For example, the middle 50% of single 8×3 wall times was 47.64–57.79 ms versus 48.25–51.47 for the query variant.

| Pipeline | Wall | Compute | Urgent | Pack | Recycle |
|---|---:|---:|---:|---:|---:|
| Compute and urgent only | 23.433 | 23.329 | 0.198 | 0 | 0 |
| Upload then compute | 65.294 | 23.296 | 0.193 | 32.244 | 7.860 |
| Single 8×2 | 57.504 | 24.007 | 0.194 | 38.588 | 17.886 |
| Single 8×3 | 48.563 | 24.092 | 0.188 | 33.019 | 13.957 |
| Single 16×2 | 49.036 | 24.137 | 0.190 | 32.177 | 15.383 |
| Split 8×2 | 53.666 | 24.009 | 0.187 | 26.874 | 25.959 |
| Split 8×3 | 49.970 | 24.160 | 0.196 | 31.630 | 16.982 |
| Split 16×2 | 53.651 | 23.930 | 0.193 | 28.301 | 22.417 |
| Adaptive 8×2→3 | 49.423 | 24.357 | 0.206 | 33.074 | 14.441 |
| Single 8×2 plus query | 50.027 | 24.175 | 0.193 | 38.510 | 10.439 |

Adaptive lookahead starts two bursts deep and admits the third slot if the oldest event is incomplete. All seven trials grew. The urgent maximum reached 0.691 ms here versus 0.211 for compute alone. Do not infer preserved tail latency from median timings.

A separate short Nsight Systems capture matched 320 kernel intervals and the complete payload for each measured upload variant. Intersections below are measured milliseconds from one repetition. The middle two columns can overlap each other. Packing uses worker NVTX intervals. Compute includes only device kernels. Urgent DMA is excluded.

| Pipeline | Bank DMA | DMA ∩ compute | DMA ∩ pack |
|---|---:|---:|---:|
| Serial | 16.396 | 0 | 7.989 |
| Single 8×2 | 16.381 | 4.933 | 7.976 |
| Single 8×3 | 16.611 | 6.026 | 10.659 |
| Single 16×2 | 16.429 | 6.672 | 7.553 |
| Split 8×2 | 15.709 | 4.524 | 0 |
| Split 8×3 | 16.398 | 5.413 | 7.480 |
| Split 16×2 | 15.746 | 4.776 | 0 |
| Adaptive | 16.816 | 5.382 | 10.854 |
| Query | 17.199 | 7.599 | 16.203 |

The split implementation uses two persistent threads, three fixed descriptors and per-slot semaphores. The submitter publishes a new event generation before returning the descriptor to the packer. The packer synchronizes that event before writing. This prevents premature reuse. The single-worker case combines both roles and retains the event fence. The query control merely calls cudaStreamQuery after enqueue. The experiment reserves 32 records of pinned staging plus 4 MiB for the urgent transfer. It checks every next-bank and urgent byte, final group output and invalid status after each trial. Connected cancellation and cross-layer last-use ordering require separate tests.

## Reproduction

Build from a private external directory in the VS 2022 x64 developer prompt with MSVC 14.43. Run each executable under the [GPU lease](../workspace/GPU_LEASE_PROTOCOL.md#direct-tests). Capture ordinary stdout as runs.csv. Use fresh output names.

~~~cmd
nvcc -O3 -std=c++20 -arch=sm_120 --use_fast_math -Xcompiler=/utf-8,/MD,/Zc:preprocessor,/EHsc "%ENGINE%\scripts\q4_pipeline_probe.cu" "%ENGINE%\src\kernels\q4_gemm.cu" -o pipe.exe
pipe.exe
nsys profile --trace=cuda,nvtx --cuda-flush-interval=2000 --sample=none --cpuctxsw=none --export=sqlite -o probe pipe.exe profile
python -B "%ENGINE%\scripts\q4_pipeline_probe.py" runs.csv probe.sqlite
~~~

Private evidence under Evidence/S01/e7fd084d2e314889be04a5f26cb4b402/w8/pipe contains both logs, executable hashes, capture, SQLite and report.txt.
