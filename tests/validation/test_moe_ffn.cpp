#include <gtest/gtest.h>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "common/cuda_test_utils.h"
#include "common/moe_fixture.h"
#include "moe_ffn.h"
#include "moe_storage.h"

namespace {

using blackwell::moe::ExpertCache;
using blackwell::moe::Ffn;

constexpr size_t H = 16, I = 8, E = 5, K = 2, N = 5;
constexpr float gate_coeff[E] = {2, 1, -1, -2, 0};

ModelConfig config() {
    ModelConfig cfg{};
    cfg.weight_prefix = "model.language_model.";
    cfg.hidden_dim = H;
    cfg.head_dim = H;
    cfg.num_attention_heads = 1;
    cfg.num_key_value_heads = 1;
    cfg.num_layers = 1;
    cfg.moe = {E, K, I, H}; // Shared width deliberately differs from routed.
    return cfg;
}

TEST(MoeFfnCpu, ScratchPlanningAndInvalidGeometry) {
    auto cfg = config();
    EXPECT_EQ(Ffn::scratch_bytes(cfg, N), N * (6 * H + 1 + E + 3 * K) * sizeof(float));
    EXPECT_THROW(Ffn::scratch_bytes(cfg, 0), std::invalid_argument);
    EXPECT_THROW(Ffn::scratch_bytes(cfg, 65536), std::invalid_argument);
    cfg.moe.top_k = E + 1;
    EXPECT_THROW(Ffn::scratch_bytes(cfg, N), std::invalid_argument);
    cfg.moe.top_k = K;
    cfg.moe.shared_intermediate_dim = 0;
    EXPECT_THROW(Ffn::scratch_bytes(cfg, N), std::invalid_argument);
}

// All coefficients here are exactly representable in BF16.
uint16_t bf16(float x) {
    return static_cast<uint16_t>(std::bit_cast<uint32_t>(x) >> 16);
}

void write_weights(test_utils::MoeFixtureFile& resident, test_utils::MoeFixtureFile& banks) {
    const std::string base = "model.language_model.layers.0.mlp.";
    std::vector<uint16_t> gate(E * H), gate_up(E * 2 * I * H), down(E * H * I);
    for (size_t e = 0; e < E; ++e) {
        gate[e * H] = bf16(gate_coeff[e]);
        for (size_t i = 0; i < I; ++i) {
            gate_up[(e * 2 * I + i) * H + i] = bf16(static_cast<float>(e + 1) / 4);
            gate_up[(e * 2 * I + I + i) * H + I + i] = bf16(-0.5f);
        }
        for (size_t j = 0; j < H; ++j)
            down[(e * H + j) * I + j % I] = bf16(static_cast<float>(e + 2) / 2);
    }
    banks.add(base + "experts.gate_up_proj", {E, 2 * I, H}, gate_up);
    banks.add(base + "experts.down_proj", {E, H, I}, down);
    banks.write();

    std::vector<uint16_t> identity(H * H), shared_gate(H);
    for (size_t j = 0; j < H; ++j) identity[j * H + j] = bf16(1);
    shared_gate[0] = bf16(-1);
    resident.add(base + "gate.weight", {E, H}, gate);
    for (const auto* proj : {"gate_proj", "up_proj", "down_proj"})
        resident.add(base + "shared_expert." + proj + ".weight", {H, H}, identity);
    resident.add(base + "shared_expert_gate.weight", {1, H}, shared_gate);
    resident.write();
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }

// For positive x[0] the two winners are 0 and 1, for negative 3 and 2,
// and zero exercises the tie break. Expert 4 is never selected.
void check_result(const Ffn& ffn, const std::vector<float>& x, const std::vector<float>& y) {
    std::vector<float> routed(N * H), shared(N * H);
    ASSERT_EQ(cudaMemcpy(routed.data(), ffn.routed(), N * H * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(shared.data(), ffn.shared(), N * H * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    for (size_t t = 0; t < N; ++t) {
        SCOPED_TRACE(t);
        const double a = x[t * H];
        const double first = 1.0 / (1.0 + std::exp(-std::abs(a)));
        for (size_t j = 0; j < H; ++j) {
            SCOPED_TRACE(j);
            const size_t dst = t * H + j, src = t * H + j % I;
            const auto expert = [&](double id) {
                return silu(x[src] * (id + 1) / 4) * (-0.5 * x[src + I]) * ((id + 2) / 2);
            };
            const double r = first * expert(a < 0 ? 3 : 0) + (1 - first) * expert(a < 0 ? 2 : 1);
            const double s = silu(x[dst]) * x[dst] / (1 + std::exp(a));
            EXPECT_NEAR(routed[dst], r, 2e-6);
            EXPECT_NEAR(shared[dst], s, 2e-6);
            EXPECT_NEAR(y[dst], 0.75 + r + s, 3e-6);
        }
    }
}

class MoeFfn : public test_utils::CudaTest {};

TEST_F(MoeFfn, GroupedDispatchMatchesScalarReferenceAndSingleRows) {
    auto cfg = config();
    test_utils::MoeFixtureFile resident, banks;
    write_weights(resident, banks);
    SafetensorsLoader loader(resident.path.string()), experts(banks.path.string());
    VRAMArena arena(resident.path.string(), loader, cfg, N);
    Ffn ffn(cfg, N);
    auto x = test_utils::random_uniform(N * H, 421u);
    x[0] = 1;
    x[H] = -1;
    x[2 * H] = 0;
    x[3 * H] = 0.5f;
    x[4 * H] = -0.75f;
    CudaVector<float> in(x.size()), residual(x.size());
    const std::vector<float> initial(x.size(), 0.75f);
    in.upload(x);
    residual.upload(initial);

    ExpertCache cache(cfg, experts, 1);
    ffn.forward(arena, cache, 0, N, in, residual);
    std::vector<float> batched;
    residual.download(batched);
    check_result(ffn, x, batched);
    EXPECT_EQ(cache.stats().misses, 4u);
    EXPECT_EQ(cache.stats().evictions, 3u);
    EXPECT_EQ(cache.stats().hits, 0u);

    // Re-resolve resident pointers after wakeup. A warm cache must give
    // exactly the same per-row order as the one-slot grouped run.
    arena.hibernate();
    arena.wakeup();
    ExpertCache warm(cfg, experts);
    residual.upload(initial);
    for (size_t t = 0; t < N; ++t)
        ffn.forward(arena, warm, 0, 1, in.d_ptr + t * H, residual.d_ptr + t * H);
    std::vector<float> sequential;
    residual.download(sequential);
    EXPECT_EQ(sequential, batched);
    EXPECT_EQ(warm.stats().misses, 4u);
    EXPECT_EQ(warm.stats().hits, N * K - 4);

    // An invalid final token must abort before any expert is borrowed or
    // any residual is changed, including the preceding valid rows.
    x[(N - 1) * H] = std::numeric_limits<float>::quiet_NaN();
    in.upload(x);
    residual.upload(initial);
    EXPECT_THROW(ffn.forward(arena, cache, 0, N, in, residual), std::runtime_error);
    EXPECT_THROW(ffn.forward(arena, cache, 0, N + 1, in, residual), std::invalid_argument);
    EXPECT_EQ(cache.stats().misses, 4u);
    EXPECT_EQ(cache.stats().hits, 0u);
    residual.download(sequential);
    EXPECT_EQ(sequential, initial);
}

} // namespace

#ifdef BLACKWELL_Q4_DRAFTS
#include "kernels/q4_gemm.cuh"
#include "kernels/q4_portable.cuh"

namespace {
// (c5858c5, q4-synthetic-v1)
using blackwell::qwen4::E2m1Gemm;
using blackwell::qwen4::launch_e2m1_gemm;

TEST(Q4CpuGemm, RejectsInvalidViewsBeforeEnqueue) {
    float x[16]{}, scale{}, y{};
    uint8_t packed[8]{};
    int status{};
    const E2m1Gemm op{1, 1, 16, 1, 1, {x, sizeof(x)}, {packed, sizeof(packed)},
                       {&scale, sizeof(scale)}, {&y, sizeof(y)}, {&status, sizeof(status)}};
    auto reject = [&](auto change) {
        auto bad = op;
        change(bad);
        EXPECT_EQ(launch_e2m1_gemm(bad, nullptr), cudaErrorInvalidValue);
    };
    reject([](auto& b) { b.k = 15; });
    reject([](auto& b) { b.n = 0; });
    reject([](auto& b) { b.m = -1; });
    reject([](auto& b) { --b.weights.bytes; });
    reject([](auto& b) { b.invalid_scale.data = nullptr; });
    reject([](auto& b) { b.global_scale = std::numeric_limits<float>::infinity(); });
    reject([](auto& b) { b.input_scale = std::numeric_limits<float>::quiet_NaN(); });
    reject([&](auto& b) { b.y.data = x + 15; });
    reject([](auto& b) { b.y.data = reinterpret_cast<float*>(UINTPTR_MAX - 3); });
    reject([&](auto& b) {
        b.x.data = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(x) + 1);
    });
}

using Q4CudaGemm = test_utils::CudaTest;
using Q4CudaActivation = test_utils::CudaStreamTest;
using blackwell::qwen4::Nvfp4Activation;

TEST(Q4CpuGemm, RejectsActivationTailScaleAndOverlap) {
    float x[16]{}, y[16]{};
    uint8_t packed[8]{}, scale{};
    int status{};
    const Nvfp4Activation op{1, 16, 1, {x,sizeof(x)}, {packed,8}, {&scale,1},
                             {y,sizeof(y)}, {&status,sizeof(status)}};
    auto reject = [&](auto change) {
        auto bad = op;
        change(bad);
        EXPECT_EQ(launch_nvfp4_activation(bad, nullptr), cudaErrorInvalidValue);
    };
    reject([](auto& b) { b.k = 15; });
    reject([](auto& b) { b.input_scale = std::numeric_limits<float>::min(); });
    reject([](auto& b) { b.input_scale = (std::numeric_limits<float>::max)(); });
    reject([](auto& b) { b.input_scale = std::numeric_limits<float>::quiet_NaN(); });
    reject([](auto& b) { b.scales.data = b.packed.data + 7; });
    reject([](auto& b) { b.invalid.bytes = 3; });
    reject([&](auto& b) { b.restored.data = x; });
}

TEST_F(Q4CudaActivation, EvenTiesSignedZeroScaleLimitsAndRetry) {
    // At scale 1, the first seven values are all E2M1 midpoints.
    std::vector<float> input{.25f,.75f,1.25f,1.75f,2.5f,3.5f,5,-0.f,
                             -.25f,-.75f,-1.25f,-1.75f,-2.5f,-3.5f,-5,6};
    input.resize(64);
    input[16] = 10000;
    input[48] = std::numeric_limits<float>::denorm_min();
    CudaVector<float> x(64), restored(64);
    CudaVector<uint8_t> packed(32), scales(4);
    CudaVector<int> flag(1);
    Nvfp4Activation op{2,32,1, {x.d_ptr,256}, {packed.d_ptr,32}, {scales.d_ptr,4},
                       {restored.d_ptr,256}, {flag.d_ptr,4}};
    std::vector<int> status;
    std::vector<uint8_t> bytes;
    for (float last : {std::numeric_limits<float>::infinity(), 0.f}) {
        input.back() = last;
        x.upload(input);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        ASSERT_EQ(launch_nvfp4_activation(op, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        flag.download(status);
        ASSERT_EQ(status[0], last == 0 ? 0 : 1);
    }
    scales.download(bytes);
    EXPECT_EQ(bytes, (std::vector<uint8_t>{0x38,0x7e,0x38,0x38}));
    packed.download(bytes);
    bytes.resize(8);
    EXPECT_EQ(bytes, (std::vector<uint8_t>{0x20,0x42,0x64,0x86,0xa8,0xca,0xec,0x7e}));
    std::vector<float> got;
    restored.download(got);
    EXPECT_EQ(got[16], 448.f * 6);
    EXPECT_TRUE(std::signbit(got[7]));
    op.input_scale = 1.f / 16;
    ASSERT_EQ(launch_nvfp4_activation(op, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    scales.download(bytes);
    EXPECT_EQ(bytes.back(), 1);
}

TEST_F(Q4CudaGemm, PortablePanelAndWideAccumulatorRounding) {
    namespace portable = blackwell::qwen4::portable;
    // A flat sum would retain the final unit. The second 256-wide panel
    // starts from zero and rounds it away before combining the partials.
    constexpr int k = 512, n = 256;
    CudaVector<__nv_bfloat16> matrix(n*k);
    CudaVector<float> x(k), y(n);
    matrix.upload(std::vector<__nv_bfloat16>(n*k, __float2bfloat16(1.f)));
    std::vector<float> row(k), got;
    row[0] = -16777216.f;
    row[256] = 16777216.f;
    row[257] = 1.f;
    x.upload(row);
    portable::project(matrix.d_ptr, x.d_ptr, y.d_ptr, n, k);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    y.download(got);
    EXPECT_EQ(got, std::vector<float>(n,0));

    // E2M1 code 2 is +1. One lane accumulates both large terms with a
    // unit between them. The optional FP64 dot must retain that unit.
    row.assign(k,0.f);
    row[0] = 16777216.f;
    row[1] = 1.f;
    row[64] = -16777216.f;
    x.upload(row);
    CudaVector<uint8_t> packed(k/2);
    packed.upload(std::vector<uint8_t>(k/2,0x22));
    CudaVector<float> scales(k/16), result(1);
    CudaVector<int> flag(1);
    scales.upload(std::vector<float>(k/16,1.f));
    E2m1Gemm op{1,1,k,1,1,{x.d_ptr,k*sizeof(float)},{packed.d_ptr,k/2},
        {scales.d_ptr,k/16*sizeof(float)},{result.d_ptr,sizeof(float)},{flag.d_ptr,sizeof(int)}};
    for (bool wide : {false,true}) {
        ASSERT_EQ(launch_e2m1_gemm(op,nullptr,wide),cudaSuccess);
        std::vector<int> status;
        flag.download(status);
        ASSERT_EQ(status[0],0);
        result.download(got);
        EXPECT_EQ(got[0],wide ? 1.f : 0.f);
    }
    blackwell::qwen4::SelectedAttention invalid{};
    invalid.tokens = 1;
    invalid.start = 4;
    invalid.capacity = 64;
    EXPECT_THROW(portable::attend(invalid,nullptr),std::invalid_argument);
}

TEST_F(Q4CudaGemm, PackedPairsTwoGroupsAndScaleFailureRecovery) {
    // X selects one code from each group. The final row needs FP32 accumulation.
    constexpr int rows = 17, width = 32;
    std::vector<float> x(rows * width);
    for (int i = 0; i < 16; ++i) {
        x[i * width + i] = 1;
        x[i * width + i + 16] = 1;
    }
    x[16 * width + 2] = 1;
    x[16 * width + 18] = 1.0f / 8192;
    std::vector<uint8_t> weights(32);
    for (int i = 0; i < 32; ++i)
        weights[i] = static_cast<uint8_t>(0x10 + 0x22 * (i % 8));

    CudaVector<float> in(x.size()), scales(4), out(rows * 2);
    CudaVector<uint8_t> packed(weights.size());
    CudaVector<int> status(1);
    in.upload(x);
    packed.upload(weights);
    const std::vector<float> sentinel(rows * 2, -111);
    out.upload(sentinel);
    E2m1Gemm op{rows, 2, width, 2, 0.25f, {in.d_ptr, x.size() * sizeof(float)},
                {packed.d_ptr, weights.size()}, {scales.d_ptr, 4 * sizeof(float)},
                {out.d_ptr, sentinel.size() * sizeof(float)}, {status.d_ptr, sizeof(int)}};
    std::vector<float> y;
    std::vector<int> invalid;
    for (float last : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(), 4.0f}) {
        scales.upload({1, 2, 3, last});
        ASSERT_EQ(launch_e2m1_gemm(op, nullptr), cudaSuccess);
        status.download(invalid);
        out.download(y);
        if (last == 4) {
            ASSERT_EQ(invalid[0], 0);
        } else {
            EXPECT_EQ(invalid[0], 1);
            EXPECT_EQ(y, sentinel);
        }
    }
    constexpr float codes[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6};
    for (int i = 0; i < 16; ++i) {
        EXPECT_EQ(y[2 * i], 1.5f * codes[i]);
        EXPECT_EQ(y[2 * i + 1], 3.5f * codes[i]);
    }
    EXPECT_EQ(y[32], 0.5f + 1.0f / 8192);
    EXPECT_EQ(y[33], 1.5f + 2.0f / 8192);
}

} // namespace
#endif
