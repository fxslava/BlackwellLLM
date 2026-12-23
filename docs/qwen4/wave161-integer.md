# Wave 16.1 integer CPU expert method

## Provenance

The CPU measurements cover a C++ arithmetic port for one activation and up to eight experts. The reference is [Magnitude at 7f984480](https://github.com/magnitudedev/magnitude/tree/7f984480c106209c931dda3147b29d2a6db31754) under [Apache 2.0](https://github.com/magnitudedev/magnitude/blob/7f984480c106209c931dda3147b29d2a6db31754/LICENSE). The implementation uses Blackwell's fixed record layout, its own SIMD loops and its own worker pool.

* [Expert execution](https://github.com/magnitudedev/magnitude/blob/7f984480c106209c931dda3147b29d2a6db31754/inference/engine/executor/src/experts/site.rs) partitions work into groups. The port follows `expand_whole_groups` by giving one worker a whole 32-neuron group, including activation and quantization for down.
* [Projection](https://github.com/magnitudedev/magnitude/blob/7f984480c106209c931dda3147b29d2a6db31754/inference/engine/kernels/kernels/cpu/lib/projection/projection.rs) and [Q8 quantization](https://github.com/magnitudedev/magnitude/blob/7f984480c106209c931dda3147b29d2a6db31754/inference/seismic/native-cpu/src/quant.rs) define the arithmetic pattern. Magnitude uses exact quotient rounding with ties away from zero. The port multiplies by a floating reciprocal and rounds to nearest even. It clamps a nonzero step to at least the minimum normal FP32 value. No claim of bit equivalence follows.
* [Compute scheduling](https://github.com/magnitudedev/magnitude/blob/7f984480c106209c931dda3147b29d2a6db31754/inference/engine/executor/src/experts/compute.rs) uses a worker to notice a request and issue it to peers. The port takes one host publisher, so a separate mapped-descriptor harness must account for GPU notification time. The spin option polls throughout the team's lifetime, including idle intervals.
* [Site qualification](https://github.com/magnitudedev/magnitude/blob/7f984480c106209c931dda3147b29d2a6db31754/inference/engine/executor/src/native/qualification/site.rs) forms a reference over the stored weights with FP64 dot sums. [Numerical profiles](https://github.com/magnitudedev/magnitude/blob/7f984480c106209c931dda3147b29d2a6db31754/inference/engine/executor/src/native/tuning/precision.rs) control CPU eligibility independently. Wave 16.1 uses its own fixed gates and held-out checks. Token agreement is a separate observation.

## Record and arithmetic

Every record has 1,769,496 bytes. The three matrices are down, gate and up, with all packed weights first, all E4M3 block scales next and then three pairs of FP32 input and weight scales. Both scalars pass record validation. Q8 uses its own activation step and only the weight scalar enters the product.

For each group of 32 floats the activation step is the absolute maximum divided by 127. A zero group has zero step and zero codes. A nonfinite input invalidates the batch. The caller must use round-to-nearest-even with gradual underflow, as for the existing CPU reference. One input quantization serves the whole batch. Down receives each expert's independently requantized FP32 SwiGLU product.

For each 16-element weight block let `q` be the signed activation codes and `w` the signed E2M1 values. The SIMD shuffle table maps nibbles to unsigned bytes `u = 2*w + 12`. Even and odd input codes follow the low and high nibbles. VPDPBUSD multiplies these unsigned weights by signed activations. AVX2 and AVX-512BW form pairs with VPMADDUBSW and widen with VPMADDWD. The largest possible sum of two pairs is 12,192, inside signed 16-bit range. The full block sum and correction use INT32.

```
dot16 = sum(u*q) - 12*sum(q)
contribution = float(dot16) * (e4m3_scale * (0.5 * q8_step))
output = weight_global * fp32_sum(contributions)
```

The VNNI and AVX-512BW variants use the same FP32 reduction tree. AVX2 has a different reduction order. Scale bytes outside 1 through 126 poison the result and the caller discards every row on failure. The persistent team uses one release publication, one countdown barrier between fused expand and down, and one completion countdown. The next generation can only be issued after consumption. Workers process fixed contiguous output ranges. The affinity mode binds workers to distinct available physical cores in the current Windows processor group.

## Measurement protocol

Build the standalone probe in an MSVC x64 developer shell, writing outputs in the session build directory.

```powershell
cl /std:c++20 /EHsc /O2 /fp:precise /I "$engine/src/core" "$engine/src/core/q4_integer.cpp" "$engine/benchmarks/q4_integer_bench.cpp" /Fe:integer.exe
./integer.exe $data vnni 0 0 0 100 $quality > $csv
```

The arguments after the input file are mode, worker count, affinity, spin, repetitions and an optional private output path. Modes are `avx2`, `avx512`, `vnni`, `packed` and `auto`. Auto uses ISA availability. Choosing a measured winner requires naming its mode. A count of zero creates no threads. A positive count uses persistent threads. With the draft flag enabled, the engine uses the existing Wave 16 dispatcher and up to four CPU misses. Select a nonpacked mode with `BW161_INTEGER` in addition to `BW16_CPU`, `BW16_WORKERS`, `BW16_AFFINITY` and optional `BW161_SPIN=1`. Leaving `BW161_INTEGER` unset preserves Wave 16 exact arithmetic.

Each input group holds one 2,048-element FP32 activation followed by eight raw records without alignment padding. The quality dump is contiguous FP32 in group, expert, output-channel order. The probe reads the file into memory before measuring. Eight warmups precede each count. It measures the first 1 through 8 records from one repeated group, then rotates through all groups. Forty unique groups cover about 67.5 MiB for one record per group and 540 MiB for eight. Rotation stresses cache capacity but does not force cache eviction or reproduce PCIe contention by itself.

Total time includes validation, input quantization, publication, worker execution and consumption. Execution spans the earliest worker start to the latest finish and includes down requantization and any interworker wait. Quantization reports only the shared input conversion. Dispatch includes validation plus publication and time to first worker, excluding input quantization. Completion includes the consuming thread's time from the final worker stop through collection. A delayed call to wait can inflate this interval in integrated runs. Standalone wait follows dispatch immediately.

Offline packing expands weights and E4M3 scales to 3,932,160 bytes per record. The probe reports construction time per expert separately as `pack_us`. A first-use estimate adds that charge for each new record to the measured packed total. A full 40 × 256 bank would need another 37.5 GiB. Packed mode is limited to the bounded harness. The integrated path decodes the original compact pinned weights as it reads them.

## Initial isolated screen

The initial probe with `q4_integer.cpp` blob `f4f3123` used 100 measured inline calls per cell. The table gives median total microseconds in ascending expert count. This screen predates stricter invalid-scale checks in blob `0f46c23`. Use the later run for final selection.

| Mode | Groups | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVX2 | 1 | 80.6 | 161.9 | 242.9 | 270.5 | 340.1 | 405.7 | 483.9 | 546.8 |
| AVX-512BW | 1 | 71.6 | 143.5 | 215.6 | 287.6 | 362.4 | 436.8 | 506.1 | 578.8 |
| VNNI | 1 | 70.0 | 139.1 | 210.0 | 278.6 | 346.2 | 424.1 | 490.5 | 596.9 |
| Packed VNNI | 1 | 48.3 | 77.4 | 116.0 | 160.6 | 254.3 | 341.4 | 448.0 | 530.2 |
| AVX2 | 40 | 85.5 | 170.1 | 254.5 | 341.0 | 433.1 | 514.9 | 599.1 | 693.1 |
| AVX-512BW | 40 | 99.1 | 193.4 | 287.9 | 356.9 | 497.1 | 591.9 | 697.1 | 720.5 |
| VNNI | 40 | 110.9 | 200.9 | 310.4 | 433.8 | 555.8 | 663.2 | 761.5 | 847.0 |
| Packed VNNI | 40 | 96.8 | 244.1 | 308.2 | 398.6 | 604.6 | 613.0 | 710.0 | 806.9 |

The additional offline packing charge averaged 1,428.1 µs per expert. The three 512-bit variants produced identical output bytes on the 320 sampled experts. For the one-record repeated case packed VNNI saved 21.7 µs against VNNI. Recovering the packing charge there would require about 66 reuses assuming the same cache behavior. That assumption fails in the rotating case. Cache state, clock variation and the serial ordering of modes limit conclusions from this first screen.
