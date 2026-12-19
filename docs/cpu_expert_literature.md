# SIMD design review for Qwen4 routed experts

This is a design survey for batch one, separate from the benchmark record.
No external source was copied or linked. Upstream links follow the cited
projects. Recheck the exact revision, notices and third-party files before
redistributing any future code taken from them.

| Source and licensing | Technique and applicability |
|---|---|
| [GGML x86 quantized kernels](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/x86/quants.c), [MIT](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) | Nibble unpacking, byte shuffles and packed integer dot helpers illustrate how to keep decoding in registers. GGML Q4×Q8 blocks have different activation and scale contracts. Reuse the instructions, preserve the native record and block order. |
| [KTransformers CPU placement](https://www.ktransformers.net/en/docs/hardware-platforms/cpu-gpu-requirements), [Apache 2.0](https://github.com/kvcache-ai/ktransformers/blob/main/LICENSE) | Budget CPU workers and expert placement together. Start with one pool on the single shared L3. Multiple NUMA domains, AMX and separate CPU weights would add assumptions this machine or storage contract cannot satisfy. |
| [FBGEMM paper](https://arxiv.org/abs/2101.05615), [BSD](https://github.com/pytorch/FBGEMM/blob/main/LICENSE) | Fuse activation preparation and output operations to amortize memory traffic. Batch one limits the reuse available from packing. A new copy of every expert would violate exclusive residency. |
| [Intel oneDNN dispatcher](https://oneapi-src.github.io/oneDNN/dev_guide_cpu_dispatcher_control.html), [Apache 2.0 with separate third-party terms](https://github.com/uxlfoundation/oneDNN#license) | Provide an ISA ceiling for tests and choose a supported kernel once per projection or job. Keep scalar code and dispatch in baseline translation units. Require both processor capability and OS register state. |
| [AMD AOCL BLAS](https://github.com/amd/blis#readme), [file-specific BSD 3-clause or MIT for AMD contributions](https://github.com/amd/blis/blob/master/LICENSE) | Tune vector width and blocking by problem size. Benchmark both 512×2048 and 2048×512. A dense BLAS call after full FP32 expansion changes the bandwidth problem. |
| [T-MAC paper](https://arxiv.org/abs/2407.00088) | Bit-plane lookup avoids many low-bit multiplies. Here a small fixed mapping covers the nonlinear E2M1 alphabet. Activation-dependent sums and bit-plane layouts require separate accuracy, setup and storage evidence. Paper consulted for ideas only. |

## Candidate kernels and decision criteria

* Read eight bytes per sixteen consecutive K values and one E4M3FN scale.
  Split low-even and high-odd nibbles by mask and shift. Replicate the
  16-code table in each 128-bit shuffle lane. Twice the magnitudes are
  0, 1, 2, 3, 4, 6, 8, 12. An integer table loses negative zero, so preserve
  its sign where exact decoding is exposed, or use floating-point bit patterns.
  A register permutation of a 16-float table is another AVX-512 option.
* Decode positive E4M3FN bytes with a small resident FP32 table. Reject
  invalid scales. Form local times global in FP32 before applying each
  E2M1 value. Quantize and restore inputs once per distinct input scale.
  Keep separate vector accumulators across K and reduce once per output.
  Compare one row with two or four interleaved rows for latency hiding.
  Excess accumulators compete with decoding registers and can spill.
* Use contiguous row partitions, separate scratch per expert and a barrier
  before down quantization. Fuse SwiGLU locally while both rows are hot.
  The two weight and scale streams are independent even with identical
  input scales. Begin with hardware prefetch. Add bounded lookahead only
  if cold runs improve without degrading concurrent DMA.
* On this Ryzen compare AVX2/FMA with gated AVX-512. VNNI is an experimental
  follow-up. A dot of two doubled E2M1 groups fits easily in an integer
  (16 × 12 × 12 = 2304 maximum magnitude). A signed/unsigned instruction
  requires sign transfer or correction. Moving scale multiplication past
  that sum alters FP32 rounding and can change down quantization. Do not
  substitute this algebra without the independent full-chain tests.
* A projection consumes 589,824 bytes plus two FP32 scalars. Three projections
  read 1,769,496 payload bytes and execute 6,291,456 useful dot FLOPs with
  two FLOPs per multiply-add. Report those as effective rates. Repeated
  experts may be fully served by L3. Separate hot, capacity-exceeding,
  decode-only and concurrent-copy runs before attributing a bottleneck.
