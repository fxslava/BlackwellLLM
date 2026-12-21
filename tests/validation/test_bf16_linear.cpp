// BF16 GEMV correctness (the Llama logits / lm_head projection path) against
// an FP64-accumulated CPU reference.
#include <gtest/gtest.h>
#include <limits>

#include "common/bf16_reference.h"

using test_utils::Bf16Problem;
using test_utils::Bf16Device;
using test_utils::make_bf16_problem;
using test_utils::max_rel_error;

#ifdef BLACKWELL_Q4_DRAFTS
class Q4CheckedGreedy : public test_utils::CudaTest {};

TEST_F(Q4CheckedGreedy, FirstTieAndAnyNonfinite) {
    std::vector<float> logits(248320,-7.f);
    CudaVector<float> x(logits.size()), packet(2);
    auto check = [&](uint32_t expected, uint32_t invalid = 0) {
        x.upload(logits);
        ASSERT_EQ(cudaSuccess, launch_q4_checked_greedy(x.d_ptr,packet.d_ptr));
        uint32_t result[2];
        ASSERT_EQ(cudaSuccess,cudaMemcpy(result,packet.d_ptr,sizeof(result),cudaMemcpyDeviceToHost));
        EXPECT_EQ(expected,result[0]);
        EXPECT_EQ(invalid,result[1]);
    };
    check(0);
    logits.back() = -2.f;
    check(248319);
    logits[1023] = -0.f;
    logits[1024] = 0.f;
    check(1023);
    logits[4096] = logits[31] = 4.f;
    check(31);
    for (float v : {std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity(),
                   -std::numeric_limits<float>::infinity()}) {
        logits.back() = v;
        check(248319,1);
    }
}
#endif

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
