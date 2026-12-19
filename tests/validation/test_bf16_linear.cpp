// BF16 GEMV correctness (the Llama logits / lm_head projection path) against
// an FP64-accumulated CPU reference.
#include <gtest/gtest.h>

#include "common/bf16_reference.h"

using test_utils::Bf16Problem;
using test_utils::Bf16Device;
using test_utils::make_bf16_problem;
using test_utils::max_rel_error;

class Bf16Validation : public test_utils::CudaTest {};

TEST_F(Bf16Validation, GemvMatchesReference) {
    const Bf16Problem p = make_bf16_problem(256, 4096, 61);
    Bf16Device dev(p);
    const float max_rel = max_rel_error(dev.run(p), p.ref, 1e-2f);
    EXPECT_LE(max_rel, 1e-3f) << "BF16 GEMV mismatch, max_rel=" << max_rel;
}

// K=14336 mirrors a hidden-state-sized reduction over the MLP intermediate
// width; longer accumulation chains expose FP32 ordering drift.
TEST_F(Bf16Validation, DeepReductionK14336) {
    const Bf16Problem p = make_bf16_problem(64, 14336, 62);
    Bf16Device dev(p);
    const float max_rel = max_rel_error(dev.run(p), p.ref, 1e-2f);
    EXPECT_LE(max_rel, 1e-3f) << "BF16 GEMV mismatch, max_rel=" << max_rel;
}

#ifdef BLACKWELL_Q4_DRAFTS
using Q4CudaProjection = test_utils::CudaStreamTest;

TEST_F(Q4CudaProjection, KeepsPartialSumsWideAndRoundsOnceAcrossBatchShapes) {
    // All terms are exact BF16. The first two share one lane and land at
    // a midpoint. Rounding that partial sum would erase the last term's effect.
    constexpr size_t width = 8192;
    constexpr size_t count = 28;
    std::vector<__nv_bfloat16> weights(width, __float2bfloat16(1.0f));
    std::vector<float> input(count * width);
    std::vector<float> wide(count), rounded(count);
    for (size_t t = 0; t < count; ++t) {
        const float sign = t % 2 ? -1.0f : 1.0f;
        const float tail = t % 4 < 2 ? 1.0f / 65536 : 0.0f;
        input[t * width] = sign;
        input[t * width + 32] = sign / 256;
        input[t * width + width - 1] = sign * tail;
        wide[t] = sign * (1.0f + 1.0f / 256 + tail);
        rounded[t] = sign * (tail ? 1.0f + 1.0f / 128 : 1.0f);
    }
    CudaVector<__nv_bfloat16> w(width);
    CudaVector<float> x(input.size());
    w.upload(weights);
    x.upload(input);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (const size_t rows : {size_t{1}, size_t{8}, count}) {
        CudaVector<float> y(rows);
        for (const bool native : {false, true}) {
            launch_bf16_gemv_batched(w.d_ptr, x, y, 1, width, rows, stream, native);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> actual(rows);
            y.download(actual);
            for (size_t t = 0; t < rows; ++t)
                EXPECT_EQ(actual[t], native ? rounded[t] : wide[t]) << rows << "/" << t;
        }
    }
}
#endif
