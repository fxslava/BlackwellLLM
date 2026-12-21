// RMSNorm kernels vs the CPU reference: the fused residual-add variant used
// between transformer sublayers and the direct variant used for the final
// pre-logits normalization. The kernels implement HF/BF16 parity semantics:
// weights are read as bf16 and the residual stream / outputs are snapped to
// the bf16 grid (see rmsnorm.cu), so the reference replicates the rounding
// exactly and the comparison can stay far below one bf16 ulp.
#include <gtest/gtest.h>
#include <cstring>
#include <vector>
#include <cuda_bf16.h>

#include "common/cuda_test_utils.h"
#include "common/cpu_reference.h"
#include "kernels/rmsnorm.cuh"

namespace {

class RmsnormValidation : public test_utils::CudaTest {};

constexpr float kEps = 1e-5f;

// The only inexact step the reference does not replicate bit-for-bit is the
// order of the double sum-of-squares reduction; 1e-4 sits far below one bf16
// ulp of the O(1) outputs while absorbing that difference.
constexpr float kTolerance = 1e-4f;

std::vector<__nv_bfloat16> bf16_weights(size_t n, unsigned seed) {
    const std::vector<float> w = test_utils::random_uniform(n, seed, 0.9f, 1.1f);
    std::vector<__nv_bfloat16> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = __float2bfloat16(w[i]);
    return out;
}

}  // namespace

TEST_F(RmsnormValidation, FusedResidualAddNorm) {
    const size_t seq_len = 4;
    const size_t hidden_dim = 4096;

    const std::vector<float> h_x =
        test_utils::random_uniform(seq_len * hidden_dim, 91, -0.6f, 0.6f);
    const std::vector<float> h_residual =
        test_utils::random_uniform(seq_len * hidden_dim, 92, -0.5f, 1.5f);
    const std::vector<__nv_bfloat16> h_weight = bf16_weights(hidden_dim, 93);

    std::vector<float> ref_x = h_x;
    std::vector<float> ref_residual = h_residual;
    cpu_rmsnorm_residual(ref_x.data(), ref_residual.data(), h_weight.data(),
                         seq_len, hidden_dim, kEps);

    CudaVector<float> d_x(h_x.size());                  d_x.upload(h_x);
    CudaVector<float> d_residual(h_residual.size());    d_residual.upload(h_residual);
    CudaVector<__nv_bfloat16> d_weight(h_weight.size()); d_weight.upload(h_weight);

    launch_rmsnorm_residual_kernel(d_x, d_residual, d_weight, seq_len, hidden_dim, kEps);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> gpu_x(h_x.size());               d_x.download(gpu_x);
    std::vector<float> gpu_residual(h_residual.size()); d_residual.download(gpu_residual);

    test_utils::expect_allclose(ref_residual, gpu_residual, kTolerance, "residual stream");
    test_utils::expect_allclose(ref_x, gpu_x, kTolerance, "normalized output");
}

TEST_F(RmsnormValidation, DirectNormPreservesInput) {
    const size_t seq_len = 1;
    const size_t hidden_dim = 4096;

    const std::vector<float> h_input =
        test_utils::random_uniform(hidden_dim, 94, -0.5f, 0.5f);
    const std::vector<__nv_bfloat16> h_weight = bf16_weights(hidden_dim, 95);

    std::vector<float> ref_output(hidden_dim, 0.0f);
    cpu_rmsnorm_direct(h_input.data(), ref_output.data(), h_weight.data(),
                       seq_len, hidden_dim, kEps);

    CudaVector<float> d_input(hidden_dim);              d_input.upload(h_input);
    CudaVector<__nv_bfloat16> d_weight(hidden_dim);     d_weight.upload(h_weight);
    CudaVector<float> d_output(hidden_dim);
    test_utils::poison(d_output);

    launch_rmsnorm_kernel(d_input, d_output, d_weight, seq_len, hidden_dim, kEps);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> gpu_output(hidden_dim);
    d_output.download(gpu_output);
    test_utils::expect_allclose(ref_output, gpu_output, kTolerance, "normalized output");

    // The direct variant reads the input; it must never write it.
    std::vector<float> input_after(hidden_dim);
    d_input.download(input_after);
    ASSERT_EQ(h_input, input_after) << "kernel overwrote its input buffer";
}

#ifdef BLACKWELL_Q4_DRAFTS
// (c5858c5, q4-synthetic-v1)
#include "kernels/q4_mix.cuh"
#include "kernels/q4_ple.cuh"
#include "kernels/ssm_kernels.cuh"

namespace {
using namespace blackwell::qwen4;
using Q4CudaNorm = test_utils::CudaTest;
using Q4CudaHc = test_utils::CudaStreamTest;

TEST_F(Q4CudaHc, PerHeadSigmoidAndLegacySiluGateAfterNormalization) {
    constexpr int heads = 32, width = 128, n = heads * width;
    std::vector<float> input(n), gate(n), gamma(width);
    for (int i = 0; i < n; ++i) {
        // The small final head distinguishes Q4's 1e-6 from the legacy epsilon.
        const float scale = i >= n - width ? 1.f / 1024 : i < width ? .25f : -1.f;
        input[i] = scale * (1 + i % 4);
        gate[i] = float(i % 5 - 2);
    }
    for (int j = 0; j < width; ++j) gamma[j] = .5f + .25f * (j % 3);
    CudaVector<float> x(n), z(n), w(width), sigmoid(n), silu(n), native(n);
    x.upload(input);
    z.upload(gate);
    w.upload(gamma);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    blackwell::ssm::launch_sigmoid_rmsnorm_per_head(
        x.d_ptr, z.d_ptr, w.d_ptr, sigmoid.d_ptr, heads, width, kEps, stream);
    blackwell::ssm::launch_gated_rmsnorm_per_head(
        x.d_ptr, z.d_ptr, w.d_ptr, silu.d_ptr, heads, width, kEps, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    blackwell::ssm::launch_q4_gdn_norm(x.d_ptr, z.d_ptr, w.d_ptr, native.d_ptr, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<float> current, legacy, rounded;
    native.download(rounded);
    sigmoid.download(current);
    silu.download(legacy);
    for (int h = 0; h < heads; ++h) {
        double sum = 0;
        for (int j = 0; j < width; ++j) {
            double v = input[h * width + j];
            sum += v * v;
        }
        for (int j = 0; j < width; ++j) {
            const int i = h * width + j;
            const double norm = input[i] * gamma[j] / std::sqrt(sum / width + kEps);
            const double expected = norm / (1 + std::exp(-double(gate[i])));
            EXPECT_NEAR(current[i], expected, 2e-6) << i;
            EXPECT_NEAR(legacy[i], expected * gate[i], 2e-6) << i;
            auto bf = [](float v) { return __bfloat162float(__float2bfloat16_rn(v)); };
            const float q = bf(input[i] / float(std::sqrt(sum / width + 1.e-6)));
            EXPECT_EQ(rounded[i], bf(bf(q * gamma[j]) / (1.f + std::exp(-gate[i])))) << i;
        }
    }
}

TEST_F(Q4CudaHc, FusedProjectionsBitExactWithAndWithoutInjection) {
    constexpr int h = 2048, d = 4*h, r = 256;
    CudaVector<__nv_bfloat16> norm(d), down(r*d), up(d*r), inject(4*d);
    CudaVector<float> x(d), z(d), low(r), high(d), mixed(h), gates(4);
    auto weights = [](size_t count, unsigned seed) {
        const auto values = test_utils::random_uniform(count, seed, -.04f, .04f);
        std::vector<__nv_bfloat16> result(count);
        for (size_t i = 0; i < count; ++i) result[i] = __float2bfloat16_rn(values[i]);
        return result;
    };
    x.upload(test_utils::random_uniform(d, 1));
    norm.upload(weights(d, 2));
    down.upload(weights(r*d, 3));
    up.upload(weights(d*r, 4));
    inject.upload(weights(4*d, 5));
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

    HcRead op{1,h,r, {x,d}, {norm,d}, {down,r*d}, {up,d*r}, {inject,4*d},
              {z,d}, {low,r}, {high,d}, {mixed,h}, {gates,4}};
    for (bool with_injection : {true,false}) {
        SCOPED_TRACE(with_injection);
        if (!with_injection) {
            op.inject = {};
            op.injection = {};
        }
        ASSERT_EQ(launch_hc_read(op, stream, true), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        std::vector<float> expected_low, expected_gates, expected_mixed;
        low.download(expected_low);
        gates.download(expected_gates);
        mixed.download(expected_mixed);
        for (auto* buf : {&low, &gates, &high, &mixed})
            ASSERT_EQ(cudaMemsetAsync(buf->d_ptr, 0xff, buf->num_elements*sizeof(float), stream),
                      cudaSuccess);
        ASSERT_EQ(launch_hc_read(op, stream, true, true), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        std::vector<float> actual;
        low.download(actual);
        EXPECT_EQ(0, std::memcmp(expected_low.data(), actual.data(), r*sizeof(float)));
        mixed.download(actual);
        EXPECT_EQ(0, std::memcmp(expected_mixed.data(), actual.data(), h*sizeof(float)));
        if (with_injection) {
            gates.download(actual);
            EXPECT_EQ(0, std::memcmp(expected_gates.data(), actual.data(), 4*sizeof(float)));
        }
    }
}

TEST_F(Q4CudaHc, GroupNormalizationGatesJoinAndCollapse) {
    // Two rows, width three, rank one. Each stream has a distinct norm.
    constexpr int n = 24;
    std::vector<float> input(n);
    std::vector<__nv_bfloat16> norm(12), up(12), down(12), inject(48);
    for (int i = 0; i < 12; ++i) {
        input[i] = float(i / 3 + 1);
        norm[i] = __float2bfloat16(float(i / 3) * .5f);
        up[i] = __float2bfloat16(float(i % 3 - 1));
        down[i] = __float2bfloat16(i == 0 ? 2.f : 0.f);
    }
    for (int s = 0; s < 4; ++s) inject[12*s + 3*s] = __float2bfloat16(-1.f);
    CudaVector<__nv_bfloat16> w(12), a(12), b(12), c(48);
    CudaVector<float> x(n), z(n), low(2), high(n), mix(6), gates(8), y(n);
    x.upload(input);
    w.upload(norm);
    a.upload(down);
    b.upload(up);
    c.upload(inject);
    HcRead op{2,3,1, {x,n}, {w,12}, {a,12}, {b,12}, {c,48}, {z,n}, {low,2},
              {high,n}, {mix,6}, {gates,8}};
    auto invalid = op;
    invalid.injection = {};
    EXPECT_EQ(launch_hc_read(invalid, stream), cudaErrorInvalidValue);
    invalid = op;
    invalid.z.data = x.d_ptr + 1;
    EXPECT_EQ(launch_hc_read(invalid, stream), cudaErrorInvalidValue);
    EXPECT_EQ(launch_hc_join({x,n},{mix,6},{gates,8},{x,n},2,3,stream), cudaErrorInvalidValue);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    ASSERT_EQ(launch_hc_read(op, stream), cudaSuccess);
    ASSERT_EQ(launch_hc_join({x,n},{mix,6},{gates,8},{y,n},2,3,stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<float> actual, mixed, injection;
    y.download(actual);
    mix.download(mixed);
    gates.download(injection);
    auto sigmoid = [](double v) { return 1 / (1 + std::exp(-v)); };
    for (int t = 0; t < 2; ++t) {
        double normalized[4]{}, mean = 0;
        for (int s = 0; s < 4; ++s) {
            double v = input[t*12 + s*3];
            normalized[s] = v * (1 + .5*s) / std::sqrt(v*v + 1e-6);
            mean += normalized[s] / 4;
            EXPECT_NEAR(injection[4*t+s], 2*sigmoid(-normalized[s]/4), 2e-6);
        }
        double u = normalized[0] / 2;
        for (int h = 0; h < 3; ++h) {
            double expected = mean * sigmoid((h-1)*u*sigmoid(u));
            EXPECT_NEAR(mixed[3*t+h], expected, 2e-6);
            for (int s = 0; s < 4; ++s) {
                int i = t*12 + s*3 + h;
                EXPECT_NEAR(actual[i], input[i] + 2*sigmoid(-normalized[s]/4)*expected, 3e-6);
            }
        }
    }
    // Native HC rounds gate products before the FP32 mean and rounds the
    // injected update separately from the residual addition.
    ASSERT_EQ(launch_hc_read(op, stream, true), cudaSuccess);
    ASSERT_EQ(launch_hc_join({x,n},{mix,6},{gates,8},{y,n},2,3,stream,true), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<float> native_mix, normalized;
    z.download(normalized);
    mix.download(native_mix);
    gates.download(injection);
    y.download(actual);
    auto bf = [](double v) { return __bfloat162float(__float2bfloat16(float(v))); };
    const float hidden = bf(.5 * sigmoid(.5));
    for (int h = 0; h < 3; ++h) {
        const float gate = bf(sigmoid((h-1)*hidden));
        float sum = 0;
        for (int s = 0; s < 4; ++s) sum += bf(gate * (1 + .5*s));
        const float expected = bf(sum / 4);
        EXPECT_EQ(native_mix[h], expected);
        EXPECT_EQ(native_mix[3+h], 0.f);
        for (int s = 0; s < 4; ++s) {
            const int i = s*3 + h;
            const double scale = 1 + .5*s;
            const float factor = 2 * bf(sigmoid(-scale / 4));
            EXPECT_EQ(normalized[i], scale);
            EXPECT_EQ(injection[s], factor);
            EXPECT_EQ(actual[i], bf(input[i] + bf(factor * expected)));
            EXPECT_EQ(actual[12+i], 0.f);
        }
    }

    // Check an FP8 PLE value at the exact BF16 midpoint before key/value GEMV.
    CudaVector<uint8_t> rows(2048);
    CudaVector<float> embedding(2048);
    CudaVector<int> flag(1);
    ASSERT_EQ(cudaMemsetAsync(rows.d_ptr, 0x38, 2048, stream), cudaSuccess);
    ASSERT_EQ(launch_ple_decode({rows,2048}, {embedding,2048}, 1.00390625f,
                                {flag,1}, stream, true), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<int> ple_status;
    flag.download(ple_status);
    ASSERT_EQ(ple_status[0], 0);
    embedding.download(actual);
    EXPECT_EQ(actual, std::vector<float>(2048, 1.f));

    op.inject = {};
    op.injection = {};
    ASSERT_EQ(cudaMemsetAsync(mix.d_ptr, 0xff, 6*sizeof(float), stream), cudaSuccess);
    ASSERT_EQ(launch_hc_read(op, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    mix.download(actual);
    EXPECT_EQ(actual, mixed);
    x.download(actual);
    EXPECT_EQ(actual, input);
}

TEST(Q4CpuNorm, RejectsInvalidExtentsAndOverlapsBeforeLaunch) {
    float x[33], y[32], matrix[16];
    __nv_bfloat16 weights[8];
    EXPECT_EQ(launch_norm({x,32}, {x + 1,32}, {weights,8}, 4,8,kEps,true), cudaErrorInvalidValue);
    EXPECT_EQ(launch_norm({x,32}, {y,32}, {weights,7}, 4,8,kEps,true), cudaErrorInvalidValue);
    EXPECT_EQ(launch_norm({x,32}, {y,32}, {weights,8}, 4,8,0,false), cudaErrorInvalidValue);
    EXPECT_EQ(launch_norm({x,32}, {y,32}, {reinterpret_cast<__nv_bfloat16*>(x),8},
                          4,8,kEps,false), cudaErrorInvalidValue);
    EXPECT_EQ(launch_stream_mix({x,32}, {matrix,16}, {x,32}, 1,8), cudaErrorInvalidValue);
    EXPECT_EQ(launch_stream_mix({x,32}, {matrix,16}, {x + 1,32}, 1,8), cudaErrorInvalidValue);
    EXPECT_EQ(launch_stream_mix({x,32}, {y,16}, {y,32}, 1,8), cudaErrorInvalidValue);
}

TEST_F(Q4CudaNorm, ExactInPlaceMatchesDisjointAndRespectsOffset) {
    for (int width : {256, 513}) {
        const size_t n = 2u * width;
        const auto input = test_utils::random_uniform(n, 137);
        CudaVector<float> x(n), y(n);
        CudaVector<__nv_bfloat16> w(width);
        w.upload(std::vector<__nv_bfloat16>(width, __float2bfloat16(1.0f)));
        std::vector<float> plain, direct, inplace;
        for (bool offset : {false,true}) {
            x.upload(input);
            ASSERT_EQ(launch_norm({x.d_ptr,n}, {y.d_ptr,n}, {w.d_ptr,w.num_elements},
                                  2,width,kEps,offset), cudaSuccess);
            y.download(direct);
            x.download(inplace);
            ASSERT_EQ(inplace, input);
            ASSERT_EQ(launch_norm({x.d_ptr,n}, {x.d_ptr,n}, {w.d_ptr,w.num_elements},
                                  2,width,kEps,offset), cudaSuccess);
            x.download(inplace);
            ASSERT_EQ(inplace, direct);
            ASSERT_NE(direct[0], 0.0f);
            if (!offset) plain = direct;
            else for (size_t i = 0; i < n; ++i) EXPECT_EQ(direct[i], 2.0f * plain[i]);
        }
    }
}

TEST_F(Q4CudaNorm, ExplicitMixPreservesAllFourSourceStreams) {
    constexpr int width = 257;
    constexpr size_t n = 2 * 4 * width;
    CudaVector<float> x(n), y(n), matrix(16);
    matrix.upload({0,0,1,0, 1,0,0,0, 0,1,0,1, 0,0,0,-1});
    const auto input = test_utils::random_uniform(n, 199);
    x.upload(input);
    ASSERT_EQ(launch_stream_mix({x.d_ptr,n}, {matrix.d_ptr,16}, {y.d_ptr,n}, 2,width),
              cudaSuccess);
    std::vector<float> out, after;
    y.download(out);
    x.download(after);
    ASSERT_EQ(input, after);
    for (int t = 0; t < 2; ++t)
        for (int h = 0; h < width; ++h) {
            const int i = t * 4 * width + h;
            EXPECT_EQ(out[i], input[i+2*width]);
            EXPECT_EQ(out[i+width], input[i]);
            EXPECT_EQ(out[i+2*width], input[i+width] + input[i+3*width]);
            EXPECT_EQ(out[i+3*width], -input[i+3*width]);
        }
}
} // namespace
#endif
