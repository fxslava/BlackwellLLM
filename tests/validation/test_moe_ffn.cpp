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

TEST_F(MoeFfn, SplitE4M3ScalesSurviveEvictionWithoutRenormalizing) {
    auto c = config();
    c.moe.layout = ModelConfig::MoeConfig::Layout::SplitE4M3Tensorwise;
    c.moe.normalize_topk = c.moe.gated_shared = false;
    c.moe.dense_prefix = 1;
    c.num_layers = 2;
    test_utils::MoeFixtureFile resident, banks;
    const auto base = c.weight_prefix + "layers.1.mlp.";
    resident.add(base + "gate.weight", {E, H}, std::vector<uint16_t>(E * H));
    for (const char* proj : {"gate","up","down"}) {
        const auto key = std::string(proj) + "_proj.weight";
        std::vector<uint16_t> identity(H * H);
        for (size_t j = 0; j < H; ++j) identity[j * H + j] = bf16(1);
        resident.add(base + "shared_experts." + key, {H,H}, identity);
        for (size_t id = 0; id < E; ++id) {
            const auto name = base + "experts." + std::to_string(id) + "." + key;
            const bool down = key[0] == 'd';
            const float scale = down ? 0.125f : key[0] == 'u' ? 0.5f : float(id + 1) / H;
            // Each uint16 holds two E4M3 values of +1 (0x38) or -1 (0xb8).
            banks.add(name, {down ? H : I, down ? I : H},
                      std::vector<uint16_t>(H * I / 2, key[0] == 'u' ? 0xb8b8 : 0x3838), "F8_E4M3");
            banks.add(name + "_scale_inv", {1,1}, {0, bf16(scale)}, "F32");
        }
    }
    resident.write();
    banks.write();
    SafetensorsLoader loader(resident.path.string()), experts(banks.path.string());
    VRAMArena arena(resident.path.string(), loader, c, 2);
    ExpertCache cache(c, experts, 1, ExpertCache::host_bytes(c));
    EXPECT_THROW((void)cache.acquire(0, 0), std::invalid_argument);
    Ffn ffn(c, 2);
    CudaVector<float> x(2*H), y(2*H);
    x.upload(std::vector<float>(2*H, 1));
    for (int pass = 0; pass < 3; ++pass) {
        y.upload(std::vector<float>(2*H, 0));
        ffn.forward(arena, cache, 1, 2, x, y);
        std::vector<float> result;
        y.download(result);
        const double ref = silu(1) - 8 * (silu(1) + silu(2)) / E;
        for (float v : result) EXPECT_NEAR(v, ref, 2e-6);
    }
    EXPECT_EQ(cache.stats().writebacks, 5u);
}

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
