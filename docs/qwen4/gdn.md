# Ordered Gated DeltaNet in Q4 prefill

[Integrated critical path](wave8.md#primary-nsight-profile-and-max-plus-reconstruction) · [Session architecture](README.md) · [Synthetic recurrence](../../research/perf/bench_q4_ordered.cu) · [Projection sweep](../../research/perf/bench_q4_panels.cu)

Develop uses [ordered_columns](../../src/kernels/ssm_kernels.cu) for multi-row slices and [native_panel](../../src/kernels/bf16_linear.cu) for eligible BF16 projections. The connected [lifecycle comparison](wave8.md#verification-and-reproduction) checks convolution history and every recurrent layer at four commit boundaries. The chunk solver and alternate cuBLAS arithmetic remain isolated controls.

## Wave 6.1 connected baseline

The [Wave 6.1 capture](critical-path.md#measured-12288-position-critical-path) contains 5,760 GDN slices of 64 rows. Match owner CUDA API entries inside QSA.gdn to kernel correlation IDs and sum device durations by name and grid. The 9,274.153 ms subtotal includes QKV projection 2,767.871 ms, Z projection 1,377.335, small A/B projections 68.669, weight promotion 18.264, causal convolution 130.127, sigmoid 3.410, split and normalize 47.306, recurrence 3,562.062, gated normalization 26.562 and output projection 1,272.546. The recurrence alone issued 368,640 launches. These figures exclude gaps between kernels.

## Ordered recurrence

Each warp now owns 32 independent value columns of a single head. The four warps per head can run on separate SMs. Across each slice, a lane carries a 128-element column locally in FP32, traversing rows in sequence. The kernel reads and writes the external state once per slice. The single-row launcher still uses the scalar reference. The SM120 Release compiler reports 255 registers and some spills for the ordered variant. Local carry does not guarantee spill-free execution.

For each element the original SM120 release PTX rounds decay × state before the key dot FMA. The write rounds correction × key, then fuses decay × state with that rounded product. Explicit multiply and FMA intrinsics pin those boundaries. Reusing the earlier rounded decay at write time would change the result. The failed historical register implementation remains isolated at 931dfdb.

The standalone fixture starts from nonzero synthetic FP32 state and compares all output elements and all 524,288 state elements after each of five consecutive slices of lengths 1, 64, 3, 63 and 1. Both ordered variants matched the original single-token launches byte for byte. The independent log-decay chunk solver changed 3,682 outputs and 65,477 state elements on the very first row. Keep that algorithm outside the strict path.

| Mode | Recurrence | 2 rows µs | 8 | 32 | 64 | Decision |
|---|---|---:|---:|---:|---:|---|
| 0 | Original per-row launches | 22.05 | 92.13 | 379.85 | 753.08 | Reference |
| 1 | Ordered local columns | 7.29 | 14.90 | 46.78 | 89.21 | Fastest strict |
| 2 | Ordered shared columns | 9.05 | 18.88 | 61.80 | 117.49 | Slower |
| 3 | Log-decay chunk solver | 44.00 | 74.70 | 267.84 | 699.10 | Reject |

## Native projection panels

Measured CUDA-event medians in microseconds on the RTX 5070. Each column uses 64 rows, with (output width, inner width) of (8192, 2048), (4096, 2048) and (2048, 4096) respectively. The synthetic input and weights are exactly representable BF16 values. Native panels load FP32 activations, preserve the per-lane FMA order and warp shuffle tree, and round once at output. The larger tile applies to aligned 64–1024 row batches in multiples of eight, output widths 2048–8192 divisible by 32 and inner widths 2048 or 4096. Other eligible shapes retain the smaller panel.

| Mode | Rows × columns per warp | QKV | Z | Output | Bitwise |
|---|---|---:|---:|---:|---|
| 0 | 4 × 2 | 510.89 | 218.48 | 207.74 | Reference |
| 1 | 8 × 4 | 348.53 | 171.39 | 181.70 | Pass |
| 2 | 4 × 4 | 331.18 | 168.08 | 160.34 | Pass |
| 3 | 8 × 8 | 234.31 | 120.94 | 119.06 | Pass |
| 4 | 4 × 8 | 359.85 | 190.43 | 187.09 | Pass |
| 5 | cuBLAS BF16 tensor-op request | 39.68 | 27.07 | 25.65 | Fail |

The 8 × 8 path sustained 9.17, 8.88 and 9.02 TFLOP/s counting two operations per multiply-add. The cuBLAS control used prepacked BF16 operands and output, FP32 accumulation and the default tensor-op algorithm. Timings omit conversion and packing. The control changed 187,584, 313 and 51,195 output elements respectively with maximum absolute errors 1, 0.5 and 2. Keep it outside the session. These are isolated rates and the API request alone cannot establish hardware tensor utilization.

## Reproduction

From an external build directory in a VS 2022 x64 developer prompt (MSVC 14.43, CUDA 13.2), point ENGINE at the slot checkout. Build each standalone fixture as one translation unit. Run each executable through the [direct test lease](../workspace/GPU_LEASE_PROTOCOL.md#direct-tests) with a fresh private log.

~~~bat
nvcc -arch=sm_120 -O3 --use_fast_math -std=c++20 -Xcompiler=/utf-8,/MD,/Zc:preprocessor -DBLACKWELL_Q4_DRAFTS -I"%ENGINE%/src" "%ENGINE%/research/perf/bench_q4_ordered.cu" -o ordered.exe
nvcc -arch=sm_120 -O3 --use_fast_math -std=c++20 -Xcompiler=/utf-8,/MD,/Zc:preprocessor -DBLACKWELL_Q4_DRAFTS -I"%ENGINE%/src" "%ENGINE%/research/perf/bench_q4_panels.cu" -lcublas -o panels.exe
~~~

Both fixtures rotate variant order, discard three rounds and report quartiles over 17 timed rounds of 12 calls. Timings include submission stalls observable between CUDA events. A nonzero exit indicates a CUDA error or failed strict variant. Experimental controls report differences without gating the executable. Archive keys within S01 wave7 are gdn/group.log, gdn/ordered3.log and gdn/panels4.log. Use connected measurements for end-to-end decisions.
