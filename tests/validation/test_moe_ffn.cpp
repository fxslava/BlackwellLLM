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
#include "kernels/q4_activation.h"
#include "q4_cpu.h"

namespace {
// (c5858c5, q4-synthetic-v1)
using blackwell::qwen4::E2m1Gemm;
using blackwell::qwen4::launch_e2m1_gemm;
namespace cpu = blackwell::qwen4::cpu;
using cpu::Isa;
constexpr float codes[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};

TEST(Q4CpuGemm, DispatchRequiresOperatingSystemAndInstructionSupport) {
    EXPECT_EQ(cpu::select_isa(Isa::automatic, false, false), Isa::scalar);
    EXPECT_EQ(cpu::select_isa(Isa::avx2, false, false), Isa::scalar);
    EXPECT_EQ(cpu::select_isa(Isa::avx512, false, true), Isa::scalar);
    EXPECT_EQ(cpu::select_isa(Isa::avx512, true, false), Isa::scalar);
    EXPECT_EQ(cpu::select_isa(Isa::automatic, true, false), Isa::avx2);
    EXPECT_EQ(cpu::select_isa(Isa::automatic, true, true), Isa::avx512);
    EXPECT_EQ(cpu::select_isa(Isa::scalar, true, true), Isa::scalar);
    EXPECT_EQ(cpu::resolve(Isa::scalar), Isa::scalar);
    EXPECT_EQ(cpu::resolve(), cpu::select_isa(Isa::automatic,
              cpu::resolve(Isa::avx2) == Isa::avx2, cpu::resolve(Isa::avx512) == Isa::avx512));
}

TEST(Q4CpuGemm, OrderedMatchesAdjacentPairWarpAndShuffleTree) {
    EXPECT_EQ(cpu::select_isa(Isa::ordered, true, false), Isa::scalar);
    EXPECT_EQ(cpu::select_isa(Isa::ordered, true, true), Isa::ordered);
    EXPECT_EQ(cpu::select_isa(Isa::native, true, false), Isa::scalar);
    EXPECT_EQ(cpu::select_isa(Isa::native, true, true), Isa::native);
    constexpr float global = .713f;
    for (size_t k : {64u,512u,2048u}) {
        std::vector<uint8_t> w(3*k/2), s(3*k/16);
        std::vector<float> x(k);
        float result[3]{};
        for (size_t j = 0; j < w.size(); ++j) w[j] = uint8_t(137*j + j/19);
        for (size_t j = 0; j < s.size(); ++j) s[j] = uint8_t(0x31 + j%16);
        for (size_t j = 0; j < k; ++j) x[j] = (float((j*23)%113) - 53) / 17.f;
        if (cpu::resolve(Isa::ordered) != Isa::ordered) {
            EXPECT_THROW(cpu::gemv(w,s,global,x,result,Isa::ordered), std::runtime_error);
            return;
        }
        cpu::gemv(w,s,global,x,result,Isa::ordered);
        float wide[3]{};
        cpu::gemv(w,s,global,x,wide,Isa::ordered,true);
        for (size_t r = 0; r < 3; ++r) {
            float lane[32]{};
            double sum = 0;
            for (size_t j = 0; j < k; ++j) {
                const auto block = s[(r*k+j)/16];
                const float local = std::ldexp(float(8+block%8), block/8-10);
                const int code = (w[(r*k+j)/2] >> (4*(j%2))) & 15;
                const float weight = codes[code]*(local*global);
                sum += double(weight)*x[j];
                auto& v = lane[(j/2)%32];
                v = std::fma(weight, x[j], v);
            }
            for (int step = 16; step; step /= 2)
                for (int j = 0; j < step; ++j) lane[j] += lane[j+step];
            EXPECT_EQ(lane[0],result[r]);
            EXPECT_EQ(float(sum),wide[r]);
        }
    }
}

TEST(Q4CpuGemm, OffsetPlanesAllCodesBlockOrderAndRowTail) {
    // Three 16-value blocks, with a different scale in each. Offset all
    // planes by one element to defeat accidental SIMD alignment assumptions.
    alignas(64) uint8_t bytes[1 + 5*24]{}, scales[1 + 5*3]{};
    alignas(64) float inputs[1 + 48]{}, out[7]{};
    auto x = std::span(inputs).subspan(1);
    auto y = std::span(out).subspan(1, 5);
    auto w = std::span(bytes).subspan(1);
    auto s = std::span(scales).subspan(1);
    for (size_t j = 0; j < w.size(); ++j)
        w[j] = static_cast<uint8_t>(0x10 + 0x22 * (j % 8));
    out[0] = out[6] = -999;
    for (Isa isa : {Isa::scalar, Isa::automatic, Isa::avx2, Isa::avx512}) {
        for (int v = 1; v <= 126; ++v) {
            std::fill(s.begin(), s.end(), static_cast<uint8_t>(v));
            const float scale = std::ldexp(float(v < 8 ? v : 8 + v % 8),
                                           v < 8 ? -9 : v / 8 - 10);
            s[0] = 0x38;
            s[1] = 0x40;
            for (int i = 0; i < 16; ++i) {
                x[i] = 1;
                x[i + 16] = .5f;
                x[i + 32] = .25f;
                cpu::gemv(w, s, .5f, x, y, isa);
                ASSERT_EQ(y[0], codes[i] * (1 + scale / 8));
                for (size_t j = 1; j < y.size(); ++j)
                    ASSERT_EQ(y[j], codes[i] * .875f * scale);
                x[i] = x[i+16] = x[i+32] = 0;
            }
        }
    }
    EXPECT_EQ(out[0], -999);
    EXPECT_EQ(out[6], -999);
}

TEST(Q4CpuGemm, RejectsInvalidPlaneScaleTailAndAlias) {
    uint8_t w[8]{}, s[] = {0x38};
    float x[16]{}, y[1]{};
    EXPECT_THROW(cpu::gemv(w,s,1,std::span(x).first(15),y), std::invalid_argument);
    EXPECT_THROW(cpu::gemv(std::span(w).first(7),s,1,x,y), std::invalid_argument);
    EXPECT_THROW(cpu::gemv(w,{},1,x,y), std::invalid_argument);
    EXPECT_THROW(cpu::gemv(w,s,1,x,{}), std::invalid_argument);
    EXPECT_THROW(cpu::gemv(w,s,1,x,std::span(x).last(1)), std::invalid_argument);
    EXPECT_THROW(cpu::gemv(w,s,-1,x,y), std::invalid_argument);
    for (int value : {0, 0x7f, 0x80, 0xb8, 0xff}) {
        s[0] = static_cast<uint8_t>(value);
        EXPECT_THROW(cpu::gemv(w,s,1,x,y), std::invalid_argument);
    }
    s[0] = 0x38;
    x[0] = std::numeric_limits<float>::infinity();
    EXPECT_THROW(cpu::gemv(w,s,1,x,y), std::invalid_argument);
}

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

std::vector<float> activation_boundaries() {
    // At scale 1, the first seven values are all E2M1 midpoints.
    std::vector<float> input{.25f,.75f,1.25f,1.75f,2.5f,3.5f,5,-0.f,
                             -.25f,-.75f,-1.25f,-1.75f,-2.5f,-3.5f,-5,6};
    input.resize(64);
    input[16] = 10000;
    input[48] = std::numeric_limits<float>::denorm_min();
    return input;
}

TEST(Q4CpuGemm, ActivationEvenTiesSignedZeroScaleLimitsAndRetry) {
    auto input = activation_boundaries();
    std::vector<uint8_t> packed(32), scales(4);
    std::vector<float> restored(64);
    cpu::quantize(input, 1, restored, packed, scales);
    EXPECT_EQ(scales, (std::vector<uint8_t>{0x38,0x7e,0x38,0x38}));
    EXPECT_EQ(std::vector<uint8_t>(packed.begin(), packed.begin()+8),
              (std::vector<uint8_t>{0x20,0x42,0x64,0x86,0xa8,0xca,0xec,0x7e}));
    EXPECT_TRUE(std::signbit(restored[7]));
    EXPECT_EQ(restored[16], 448.f * 6);
    auto values = std::span(input);
    EXPECT_THROW(cpu::quantize(values.first(32), 1, values.subspan(16, 32)),
                 std::invalid_argument);
    EXPECT_THROW(cpu::quantize(input, std::numeric_limits<float>::min(), restored),
                 std::invalid_argument);
    input[63] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(cpu::quantize(input, 1, restored), std::invalid_argument);
    input[63] = 0;
    cpu::quantize(input, 1.f / 16, restored, packed, scales);
    EXPECT_EQ(scales.back(), 1);
}

TEST(Q4CpuGemm, CompleteExpertSharedAndDistinctActivationScales) {
    using Record = blackwell::qwen4::Nvfp4Record;
    std::vector<uint8_t> record(Record::raw);
    std::array<float, 2048> x{6};
    EXPECT_THROW(cpu::expert(std::span(record).first(Record::raw-1), x), std::invalid_argument);
    for (bool shared : {true, false}) {
        test_utils::fill_cpu_expert(record, shared);
        const float up = shared ? 6.f : 2.625f;
        const float product = (-1.5f / (1 + std::exp(1.5f))) * up;
        // The down quantizer rounds abs(product)/6 to 0.28125 or
        // 0.1171875, then restores -6 times that scale. Weights are +/-3.
        const float down = shared ? -5.0625f : -2.109375f;
        if (cpu::resolve(Isa::native) == Isa::native) {
            const auto native = cpu::expert(record, x, Isa::native);
            const float act = __bfloat162float(__float2bfloat16(-1.5f / (1 + std::exp(1.5f))));
            EXPECT_EQ(native.gate[0], -1.5f);
            EXPECT_EQ(native.up[0], up);
            EXPECT_EQ(native.product[0], __bfloat162float(__float2bfloat16(act * up)));
            EXPECT_EQ(native.down[0], down);

            // Both synthetic records have identical weights. Only the up
            // activation scale changes, and W4A16 must ignore that field.
            const auto bypass = cpu::expert_w4a16(record, x);
            const float p = __bfloat162float(__float2bfloat16(act * 6.f));
            const float d = __bfloat162float(__float2bfloat16(p * 3.f));
            EXPECT_EQ(bypass.gate[0], -1.5f);
            EXPECT_EQ(bypass.up[0], 6.f);
            EXPECT_EQ(bypass.product[0], p);
            EXPECT_EQ(bypass.down[0], d);
            EXPECT_EQ(bypass.down[1], -d);
        }
        for (bool fused : {true, false}) {
            const auto result = cpu::expert(record, x, fused ? Isa::automatic : Isa::scalar, fused);
            for (size_t j = 0; j < result.gate.size(); ++j) {
                ASSERT_EQ(result.gate[j], -1.5f);
                ASSERT_EQ(result.up[j], up);
                ASSERT_FLOAT_EQ(result.product[j], product);
            }
            for (size_t j = 0; j < result.down.size(); ++j)
                ASSERT_EQ(result.down[j], j % 2 ? -down : down);
        }
    }
}

TEST(Q4CpuGemm, CollectorPairsScoresAndUsesExpertOrder) {
    std::array<float, 2048> a{}, b{}, c{};
    a.fill(0x1p26f);
    b.fill(-0x1p26f);
    c.fill(2);
    // Adding the unit contribution first would lose it to round-to-even.
    cpu::Contribution rows[] = {{9,.5f,c}, {1,.25f,a}, {4,.25f,b}};
    const auto joined = cpu::combine(rows);
    for (float v : joined) ASSERT_EQ(v, 1);
    std::swap(rows[0], rows[2]);
    EXPECT_EQ(cpu::combine(rows), joined);
    EXPECT_EQ(cpu::combine(std::span(rows).last(1))[0], 1);
    rows[0].id = 9;
    EXPECT_THROW(cpu::combine(rows), std::invalid_argument);
    rows[0] = {4, -1, b};
    EXPECT_THROW(cpu::combine(rows), std::invalid_argument);
    rows[0] = {4, .25f, std::span(b).first(2047)};
    EXPECT_THROW(cpu::combine(rows), std::invalid_argument);
}

TEST_F(Q4CudaActivation, RoutedProductAndDownQuantizerAgreeOnNonblockingStream) {
    constexpr size_t n = 512;
    std::vector<float> gate(n), up(n), host(n), expected(n), actual;
    std::vector<uint8_t> expected_codes(n/2), scales(n/16), bytes;
    CudaVector<float> g(n), u(n), mid(n), restored(n);
    CudaVector<uint8_t> packed(n/2), local(n/16);
    CudaVector<int> flag(1);
    for (bool native : {false,true}) {
        for (size_t i = 0; i < n; ++i) {
            gate[i] = (int(i) - 256) / 31.f;
            up[i] = (int(i*47 % 89) - 44) / 11.f;
            if (native) {
                gate[i] = __bfloat162float(__float2bfloat16(gate[i]));
                up[i] = __bfloat162float(__float2bfloat16(up[i]));
                host[i] = blackwell::qwen4::activation::native_swiglu(gate[i],up[i]);
            } else host[i] = blackwell::qwen4::activation::swiglu(gate[i],up[i]);
        }
        cpu::quantize(host,.013f,expected,expected_codes,scales,native);
        g.upload(gate);
        u.upload(up);
        ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
        blackwell::qwen4::portable::swiglu(g.d_ptr,u.d_ptr,mid.d_ptr,true,stream,native);
        ASSERT_EQ(blackwell::qwen4::launch_nvfp4_activation({1,512,.013f,{mid.d_ptr,n*4},{packed.d_ptr,n/2},
            {local.d_ptr,n/16},{restored.d_ptr,n*4},{flag.d_ptr,4}},stream,native),cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
        std::vector<int> status;
        flag.download(status);
        ASSERT_EQ(status[0],0);
        mid.download(actual);
        EXPECT_EQ(actual,host);
        local.download(bytes);
        EXPECT_EQ(bytes,scales);
        packed.download(bytes);
        EXPECT_EQ(bytes,expected_codes);
        restored.download(actual);
        EXPECT_EQ(actual,expected);
    }
    // BF16 rounds each weighted contribution, then rounds the running
    // sum before the next expert. Check that the selected rank is used.
    CudaVector<float> row(2048), routed(2048), scores(8);
    CudaVector<int> rank(1);
    row.upload(std::vector<float>(2048, 1.125f));
    routed.upload(std::vector<float>(2048, .5f));
    std::vector<float> probs(8, .1f);
    probs[5] = .3f;
    scores.upload(probs);
    rank.upload(std::vector<int>{5});
    namespace port = blackwell::qwen4::portable;
    port::round_scores(scores.d_ptr);
    ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
    auto bf = [](float x) { return __bfloat162float(__float2bfloat16_rn(x)); };
    float reference = .5f;
    for (int i = 0; i < 2; ++i) {
        port::scatter_bf16(row.d_ptr,rank.d_ptr,scores.d_ptr,routed.d_ptr,stream);
        reference = bf(reference + bf(1.125f * bf(.3f)));
    }
    ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
    routed.download(actual);
    EXPECT_EQ(actual,std::vector<float>(2048,reference));
}

TEST_F(Q4CudaActivation, EvenTiesSignedZeroScaleLimitsAndRetry) {
    auto input = activation_boundaries();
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
    // Native applies the product of the tensor scales after the local
    // FP32 dot. These two exact halfway cases round to opposite neighbors.
    op.input_scale = .5f;
    op.global_scale = .25f;
    ASSERT_EQ(launch_e2m1_gemm(op,nullptr,true,true),cudaErrorInvalidValue);
    row.assign(k,0.f);
    for (float value : {8.03125f,8.09375f}) {
        row[0] = value;
        x.upload(row);
        ASSERT_EQ(launch_e2m1_gemm(op,nullptr,false,true),cudaSuccess);
        std::vector<int> status;
        flag.download(status);
        ASSERT_EQ(status[0],0);
        result.download(got);
        EXPECT_EQ(got[0],value == 8.03125f ? 1.f : 1.015625f);
        if (cpu::resolve(Isa::native) == Isa::native) {
            float host[1]{};
            cpu::gemv(std::vector<uint8_t>(k/2,0x22),std::vector<uint8_t>(k/16,0x38),
                      op.input_scale * op.global_scale,row,host,Isa::native);
            EXPECT_EQ(host[0],got[0]);
        }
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
    for (int i = 0; i < 16; ++i) {
        EXPECT_EQ(y[2 * i], 1.5f * codes[i]);
        EXPECT_EQ(y[2 * i + 1], 3.5f * codes[i]);
    }
    EXPECT_EQ(y[32], 0.5f + 1.0f / 8192);
    EXPECT_EQ(y[33], 1.5f + 2.0f / 8192);
}

} // namespace
#endif
