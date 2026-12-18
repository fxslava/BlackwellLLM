#include "blackwell/config.h"
#include "common/cuda_test_utils.h"
#include "kernels/dsv2_yarn.cuh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

using blackwell::dsv2::make_yarn;
using blackwell::dsv2::rotate;

ModelConfig lite() {
    ModelConfig c{};
    c.num_attention_heads = 16;
    c.head_dim = 192;
    c.rotary_dim = 64;
    c.rope_theta = 10000;
    c.mla = {512, 128, 128, 40, 32, 1, 0.707f, 0.707f, 4096};
    return c;
}

// Independent Lite constants. The analytic cut points are 10.4722 and
// 22.5134, hence the inclusive transition extends from pair 10 to pair 23.
double frequency(int i) {
    const double r = std::clamp((i - 10) / 13.0, 0.0, 1.0);
    return std::pow(10.0, -i / 8.0) * (1 - r + r / 40);
}

TEST(Dsv2YarnCpu, CorrectionRampAndSeparateAttentionScale) {
    auto c = lite();
    const auto yarn = make_yarn(c);
    EXPECT_FLOAT_EQ(yarn.amplitude, 1.0f);
    EXPECT_NEAR(yarn.attention_scale, 0.11472138679292612, 1e-7);
    for (int i = 0; i < 32; ++i)
        EXPECT_NEAR(yarn.inv_freq[i] / frequency(i), 1.0, 2e-6) << i;

    c.mla.mscale = 1.0f;
    c.mla.mscale_all_dim = 0.0f;
    const auto unequal = make_yarn(c);
    EXPECT_NEAR(unequal.amplitude, 1.0 + 0.1 * std::log(40.0), 1e-7);
    EXPECT_NEAR(unequal.attention_scale, 1.0 / std::sqrt(192.0), 1e-7);

    c.mla.yarn_factor = 1.0f;
    const auto identity = make_yarn(c);
    EXPECT_FLOAT_EQ(identity.amplitude, 1.0f);
    EXPECT_NEAR(identity.attention_scale, 1.0 / std::sqrt(192.0), 1e-7);
    for (int i = 0; i < 32; ++i)
        EXPECT_NEAR(identity.inv_freq[i] * std::pow(10.0, i / 8.0), 1.0, 2e-6) << i;
}

TEST(Dsv2YarnCpu, RejectsInvalidGeometryAndParameters) {
    auto c = lite();
    c.rotary_dim = 32;
    EXPECT_THROW(make_yarn(c), std::invalid_argument);
    c = lite();
    c.mla.kv_rank = 576;
    EXPECT_THROW(make_yarn(c), std::invalid_argument);
    c = lite();
    c.mla.beta_slow = 0;
    EXPECT_THROW(make_yarn(c), std::invalid_argument);
    c = lite();
    c.mla.yarn_factor = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(make_yarn(c), std::invalid_argument);
    c = lite();
    c.rope_theta = 1;
    EXPECT_THROW(make_yarn(c), std::invalid_argument);
}

using Dsv2Yarn = test_utils::CudaTest;

TEST_F(Dsv2Yarn, FusedHalfSplitSuffixAndSharedKeyAtAbsolutePositions) {
    constexpr size_t rows = 3;
    const auto q = test_utils::random_uniform(rows * 16 * 192, 37);
    const auto kv = test_utils::random_uniform(rows * 576, 71);
    const std::vector<float> guard((rows + 2) * 64, -1234.0f);
    CudaVector<float> dq(q.size()), dkv(kv.size()), dk(guard.size());
    for (const size_t start : {0u, 125u, 4095u}) {
        SCOPED_TRACE(start);
        auto c = lite();
        if (start == 125) c.mla.mscale_all_dim = 0.0f;
        const double amplitude = start == 125 ? 1 + 0.0707 * std::log(40.0) : 1;
        dq.upload(q);
        dkv.upload(kv);
        dk.upload(guard);
        rotate(make_yarn(c), dq, dkv, dk.d_ptr + 64, start, rows, start + rows);
        std::vector<float> qr, kr, untouched;
        dq.download(qr);
        dk.download(kr);
        dkv.download(untouched);
        EXPECT_EQ(untouched, kv);
        for (size_t j = 0; j < 64; ++j) {
            EXPECT_EQ(kr[j], guard[j]);
            EXPECT_EQ(kr[(rows + 1) * 64 + j], guard[j]);
        }
        for (size_t t = 0; t < rows; ++t) {
            for (size_t h = 0; h <= 16; ++h) {
                const bool key = h == 16;
                const size_t base = (t * 16 + h) * 192;
                if (!key) {
                    for (size_t j = 0; j < 128; ++j) ASSERT_EQ(qr[base+j], q[base+j]);
                }
                const float* src = key ? kv.data() + t * 576 + 512 : q.data() + base + 128;
                const float* dst = key ? kr.data() + (t + 1) * 64 : qr.data() + base + 128;
                for (int i = 0; i < 32; ++i) {
                    // Mirror the FP32 frequency and angle boundaries, then
                    // evaluate both components independently in FP64.
                    const double a = float(start + t) * float(frequency(i));
                    const double x = src[2*i], y = src[2*i+1];
                    const double cs = amplitude * std::cos(a), sn = amplitude * std::sin(a);
                    ASSERT_NEAR(dst[i], x * cs - y * sn, 2e-6) << t << "/" << h << "/" << i;
                    ASSERT_NEAR(dst[i+32], y * cs + x * sn, 2e-6) << t << "/" << h << "/" << i;
                }
            }
        }
    }
}

TEST_F(Dsv2Yarn, InvalidRangesCannotMutateQOrCache) {
    const auto yarn = make_yarn(lite());
    const auto q = test_utils::random_uniform(16 * 192, 90);
    const auto k = test_utils::random_uniform(64, 91);
    CudaVector<float> dq(q.size()), dkv(576), dk(k.size());
    dq.upload(q);
    dk.upload(k);
    const size_t huge = (std::numeric_limits<size_t>::max)();
    EXPECT_THROW(rotate(yarn, dq, dkv, dk, 0, 1, 0), std::invalid_argument);
    EXPECT_THROW(rotate(yarn, dq, dkv, dk, 0, 0, 128), std::invalid_argument);
    EXPECT_THROW(rotate(yarn, dq, dkv, dk, 128, 1, 128), std::invalid_argument);
    EXPECT_THROW(rotate(yarn, dq, dkv, dk, 127, 2, 128), std::invalid_argument);
    EXPECT_THROW(rotate(yarn, dq, dkv, dk, huge, 2, 128), std::invalid_argument);
    EXPECT_THROW(rotate(yarn, dq, dkv, dk, 1, huge, 128), std::invalid_argument);
    EXPECT_THROW(rotate(yarn, dq.d_ptr + 1, dkv, dk, 0, 1, 128), std::invalid_argument);
    std::vector<float> result;
    dq.download(result);
    EXPECT_EQ(result, q);
    dk.download(result);
    EXPECT_EQ(result, k);
}

} // namespace
