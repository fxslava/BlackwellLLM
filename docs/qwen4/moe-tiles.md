# Ordered expert projections and arithmetic experiments

Develop uses [ordered register tiles](../../src/kernels/q4_bank.inl) for grouped, streamed wide execution. Up to eight immutable records share five kernel launches for scale preparation, input quantization, paired gate and up projections, intermediate quantization and down projection. The owner ends a group before its packed rows would exceed the physical tile. Each warp covers eight rows by two columns, handles the last partial group and retains the original ordered FP32 dot, shuffle tree and BF16 boundary. [Ordered scatter](../../src/core/q4_wide_moe.inl) follows on the same stream. A sticky status joins once per streamed layer. Demand migration keeps the per-batch fence because its slots may be reused earlier. Single-token decode retains its specialized path.

See the [Wave 7 ablation](wave7.md) and [Wave 8 connected measurements](wave8.md). Tensor Core MoE and alternate projection arithmetic are confined to standalone research fixtures. The numerical differences below preclude transparent substitution.

## Synthetic projection study

The existing native ModelOpt path already quantizes activations in groups of 16.
Synthetic inputs here are directly generated E2M1 codes and positive E4M3 local
scales with seed 193. Their product is exactly representable in BF16.
All methods use those same inputs. No activation quantizer was added.
The reference is the existing single-output warp reduction with its BF16 result.
All six register tiles matched every output bit across M of 4, 9, 16, 32, 37,
64, 127 and 256 and both K dimensions. The 8×2 warp tile reuses each decoded
weight across eight rows and each aligned float2 activation across two columns.
Do not assume it wins for tiny groups or supports arbitrary alignment.

## Measured projection latency

CUDA event medians in µs over seven batches of 24 repeated launches on the same buffers.
K is 2048 for gate and up, 512 for down. N × K is always 1,048,576.
Hot paths exclude conversion or scale layout preparation. BF16 all includes decoding
both operands. Each Tensor Core path includes returning the BF16 result as float.

| Kernel | M4 gate | M37 gate | M37 down | M256 gate | Changed M37 gate / down |
|---|---:|---:|---:|---:|---:|
| Pre-Wave 7 native dispatch |12.81|41.42|39.47|218.86|0 / 0|
| Ordered 4×1 |10.29|27.12|29.09|158.85|0 / 0|
| Ordered 4×4 |19.92|23.75|23.50|119.28|0 / 0|
| Ordered 8×2 |14.88|19.24|22.48|98.43|0 / 0|
| Ordered 8×4 |14.98|25.37|21.52|89.99|0 / 0|
| BF16 cuBLAS all |22.94|23.36|20.82|27.16|6 / 8|
| BF16 cuBLAS hot |14.72|16.30|25.51|18.38|6 / 8|
| Block-scaled FP4 cuBLASLt hot |17.73|16.44|14.91|17.80|7 / 7|

BF16 and FP4 relative L2 errors at M37 gate were 6.80e-5 and 9.65e-5.
Accumulation changes can propagate through SwiGLU, subsequent routing and logits.
The attention acceptance contract cannot authorize MoE changes. A fused W4A16 MMA
with asynchronous shared-memory staging would avoid materialization but still
needs independent acceptance. It was not benchmarked. Fusing gate and up can
share a grid, but each projection must preserve its own activation scale.
The [connected candidate](wave7.md) batches variable sizes with the ordered tile and preserves the original aggregation order.

## Measured roofline points

Separate Nsight Compute 2026.1.1 capture, M37 gate, only the indicated main kernel.
Useful FLOPs = 2MNK. Intensity divides by measured DRAM bytes. Throughput divides
by profiler duration, including launch effects under profiling. Peak percentages
use elapsed cycles. Clock and cache conditions differ from warm event timings.

| Kernel | ns | DRAM bytes | FLOP/B | TFLOP/s | DRAM % | Tensor pipe % | Tensor instructions |
|---|---:|---:|---:|---:|---:|---:|---:|
| native4 |67712|1381120|56.18|1.15|3.08|0|0|
| 8×2 |36736|1323776|58.62|2.11|5.45|0|0|
| BF16 GEMM |7360|2304512|33.67|10.54|47.52|30.18|32768|
| FP4 GEMM |11072|777728|99.77|7.01|10.67|4.95|16384|

The FP4 grid has only four blocks. BF16 split-K also needs reduction, finish
and optionally decode kernels. Native4 and 8×2 generated 22.04 and 17.59 MB
of L2 traffic. Neither saturates DRAM. These isolated points do not establish
connected occupancy or sustained bandwidth.

## Connected baseline

Wave 6.1 Nsight Systems prefill, exclusive kernel sums by CPU submission range
in ms. Router 112.05, shared expert 723.16, score cast 0.47, gather and scatter
325.81, E4M3 scale decode 216.93, scale validation 206.49, activation quantization
497.43, SwiGLU 81.27, fused E2M1 decode and scalar GEMM 994.87, fused four-row GEMM
11,440.37. Weight decode is inside the dot loop. No separate weight latency was inferred.

## Reproduction

Build in a private directory with MSVC 14.43 and CUDA 13.2. Run both executables
through the workspace GPU lease. Use the absolute Engine source path.

~~~powershell
nvcc -O3 -std=c++20 -arch=sm_120 --use_fast_math -Xcompiler=/utf-8,/MD,/Zc:preprocessor -lcublas -lcublasLt "$Engine/benchmarks/q4_moe_tiles.cu" -o bench3.exe
.\bench3.exe
ncu --csv --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum,sm__inst_executed_pipe_tensor.sum,lts__t_bytes.sum .\bench3.exe profile
~~~

Output columns are M, K, kernel, µs, changed output count, relative L2, useful TFLOP/s.
Raw evidence in Evidence/S01/e7fd084d2e314889be04a5f26cb4b402/moe includes
run3.log, prof3.log, their exit metadata, timing.py and timing.log. Discard prof2.log
due to failed profiler teardown. Explicit cleanup passed on the final capture.
