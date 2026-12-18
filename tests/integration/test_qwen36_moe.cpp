// Migrated from the hybrid suite at 88f1291. Hidden states only.
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#include "common.h"
#include "common/engine_test_harness.h"
#include "kernels/bf16_linear.cuh"
#include "kernels/moe_router.cuh"
#include "blackwell/engine.h"
#include "blackwell/config.h"
#include "engine_impl.h"
#include "moe_slice.h"
#include "moe_ffn.h"

namespace {
using engine_test::env_or;

// A depth is opt-in. If requested, missing or malformed weights/dumps fail.
// The CPU oracle supplies post-attention rows. This isolates projection and
// routing parity from the end-to-end decoder comparison.
class QwenMoePrefix : public ::testing::TestWithParam<int> {
protected:
    int depth = 0;
    std::string dir, root;
    ModelConfig cfg{};
    std::vector<int> tokens;

    void SetUp() override {
        depth = GetParam();
        dir = env_or(("BLACKWELL_MOE_DUMPS_" + std::to_string(depth)).c_str(), "");
        if (dir.empty()) GTEST_SKIP() << "Generate and select the " << depth << "-layer fixture";
        root = env_or("BLACKWELL_MOE_MODEL", env_or("BLACKWELL_MODELS_DIR", "F:/AI/models")
                                 + "/Qwen3.6-35B-A3B");
        cfg = ConfigLoader::load_from_json(root + "/config.json");
        ASSERT_TRUE(cfg.moe.enabled());
        ASSERT_LE(static_cast<size_t>(depth), cfg.num_layers);
        tokens = engine_test::load_golden_i32(dir + "/tokens.bin");
        const size_t n = tokens.size(), h = cfg.hidden_dim;
        const size_t e = cfg.moe.num_experts, k = cfg.moe.top_k;
        ASSERT_GE(n, 2u);
        ASSERT_LE(n, 128u);
        ASSERT_LE(e, blackwell::moe::kMaxRouterExperts);
        std::ifstream manifest(dir + "/meta.json");
        ASSERT_TRUE(manifest.good()) << "Missing or incomplete MoE reference in " << dir;
        const auto meta = nlohmann::json::parse(manifest);
        ASSERT_EQ(meta.at("layers"), depth);
        ASSERT_EQ(meta.at("hidden"), h);
        ASSERT_EQ(meta.at("num_experts"), e);
        ASSERT_EQ(meta.at("top_k"), k);
        ASSERT_EQ(meta.at("weights"), "BF16");
        ASSERT_EQ(meta.at("compute"), "CPU FP32");
        ASSERT_EQ(meta.at("prefill_tokens"), n - 1);
        ASSERT_EQ(meta.at("token_ids").get<std::vector<int>>(), tokens);
        ASSERT_EQ(meta.at("layer_types").size(), static_cast<size_t>(depth));
        for (int i = 0; i < depth; ++i)
            ASSERT_EQ(meta.at("layer_types").at(i),
                      cfg.layer_types.at(i) == AttnKind::Full ? "full_attention" : "linear_attention");
    }
};

TEST_P(QwenMoePrefix, RealGateAndTopK) {
    const size_t n = tokens.size(), h = cfg.hidden_dim;
    const size_t e = cfg.moe.num_experts, k = cfg.moe.top_k;
    const auto gate_name = [&](int i) {
        return cfg.weight_prefix + "layers." + std::to_string(i) + ".mlp.gate.weight";
    };
    SafetensorsLoader::Selection keys;
    for (int i = 0; i < depth; ++i) keys.insert(gate_name(i));
    SafetensorsLoader gates(root + "/model.safetensors.index.json", keys);
    ASSERT_EQ(gates.list_tensors().size(), keys.size());

    for (int i = 0; i < depth; ++i) {
        SCOPED_TRACE(i);
        const auto& gate = gates.get_tensor(gate_name(i));
        ASSERT_EQ(gate.dtype, "BF16");
        ASSERT_EQ(gate.shape, (std::vector<size_t>{e, h}));
        ASSERT_EQ(gate.byte_size, e * h * sizeof(uint16_t));
        std::vector<uint16_t> weights(e * h);
        std::ifstream file(gate.file_path, std::ios::binary);
        ASSERT_TRUE(file.seekg(gate.file_offset).read(
            reinterpret_cast<char*>(weights.data()), gate.byte_size));
        const auto base = dir + "/layer_" + std::to_string(i) + "_";
        CudaVector<uint16_t> w(e * h);
        CudaVector<float> x(n * h), logits(n * e), scores(n * k);
        CudaVector<int> ids(n * k);
        w.upload(weights);
        x.upload(engine_test::load_golden_bin(base + "input.bin", n * h));
        launch_bf16_gemv_batched(w.d_ptr, x, logits, e, h, n);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(blackwell::moe::launch_router_topk(
            logits, ids, scores, static_cast<int>(n), static_cast<int>(e), static_cast<int>(k)),
            cudaSuccess);
        std::vector<int> chosen;
        ids.download(chosen);
        EXPECT_EQ(chosen, engine_test::load_golden_i32(base + "ids.bin"));
        const auto signal = engine_test::compute_telemetry(
            engine_test::load_golden_bin(base + "logits.bin", n * e), logits.d_ptr, n * e);
        const auto prob = engine_test::compute_telemetry(
            engine_test::load_golden_bin(base + "scores.bin", n * k), scores.d_ptr, n * k);
        ASSERT_TRUE(std::isfinite(signal.rmse) && std::isfinite(prob.rmse));
        EXPECT_LT(signal.max_err, 2e-5);
        EXPECT_LT(prob.max_err, 2e-6);
        std::cout << "[MoE] layer " << i << " max error logits=" << signal.max_err
                  << " scores=" << prob.max_err << "\n";
    }
}

// Compare every captured row against the independent CPU decoder. A cosine
// check alone can miss a uniform scale error, so use relative L2 plus a peak
// bound and explicitly reject nonfinite rows.
double relative_error(const std::vector<float>& ref, const std::vector<float>& got) {
    const auto t = engine_test::compute_telemetry(ref, got);
    double norm = 0, peak = 0;
    for (double x : ref) {
        norm += x * x;
        peak = std::max(peak, std::abs(x));
    }
    const double rel = t.rmse * std::sqrt(static_cast<double>(t.size)) /
                       std::max(1e-8, std::sqrt(norm));
    EXPECT_TRUE(std::isfinite(rel));
    EXPECT_LT(rel, 1e-3);
    EXPECT_LT(t.max_err, 2e-3 * peak + 1e-6);
    return rel;
}

TEST_P(QwenMoePrefix, OffloadedDecoder) {
    using blackwell::EngineStatus;
    using blackwell::moe::DecoderSlice;
    const auto index = root + "/model.safetensors.index.json";
    const auto h = cfg.hidden_dim, k = cfg.moe.top_k;
    const size_t n = tokens.size();
    const auto layer_path = [&](size_t layer) {
        return dir + "/layer_" + std::to_string(layer) + "_";
    };
    for (const size_t slots : {16u, 1u}) {
        SCOPED_TRACE(slots);
        size_t free_before, total;
        ASSERT_EQ(cudaMemGetInfo(&free_before, &total), cudaSuccess);
        DecoderSlice slice(index, depth, slots);
        ASSERT_LE(slice.planned_bytes, 9ull << 30);
        ASSERT_EQ(slice.slots, slots) << "Planner reduced requested stress case";
        BlackwellEngine::Impl impl(std::move(slice));
        size_t free_after_init;
        ASSERT_EQ(cudaMemGetInfo(&free_after_init, &total), cudaSuccess);
        ASSERT_GE(free_after_init, 1536ull << 20);
        ASSERT_NE(impl.m_moe_cache, nullptr);
        ASSERT_NE(impl.m_moe_ffn, nullptr);
        ASSERT_EQ(impl.arena.get_max_seq_len(), DecoderSlice::context);
        ASSERT_EQ(impl.m_branch_capacity, 1);
        ASSERT_GE(impl.d_Attn_out.count(), impl.m_token_capacity * cfg.num_attention_heads * cfg.head_dim);
        // No logits, invalid token or second sequence may advance a prefix.
        EXPECT_NE(impl.run_token(tokens[0], 0, 0, true), EngineStatus::Success);
        EXPECT_NE(impl.run_token(-1, 0, 0, false), EngineStatus::Success);
        EXPECT_NE(impl.run_token(tokens[0], 0, 1, false), EngineStatus::Success);
        EXPECT_EQ(impl.m_moe_cache->stats().misses, 0u);

        for (const bool chunked : {false, true}) {
            if (chunked) impl.reset_slice();
            SCOPED_TRACE(chunked);
            const auto before = impl.m_moe_cache->stats();
            double hidden_err = 0, state_err = 0, branch_err = 0;
            std::vector<size_t> seen(depth, 0);
            impl.m_moe_probe = [&](size_t layer, size_t pos, size_t rows) {
                SCOPED_TRACE(layer);
                SCOPED_TRACE(pos);
                ASSERT_LT(layer, seen.size());
                ASSERT_EQ(pos, seen[layer]);
                ASSERT_LE(pos + rows, n);
                seen[layer] += rows;
                const auto base = layer_path(layer);
                const auto& ffn = *impl.m_moe_ffn;
                const auto ids = engine_test::load_golden_i32(base + "ids.bin");
                ASSERT_EQ(ids.size(), n * k);
                std::vector<int> actual(rows * k);
                ASSERT_EQ(cudaMemcpy(actual.data(), ffn.ids(), rows * k * sizeof(int),
                                     cudaMemcpyDeviceToHost), cudaSuccess);
                EXPECT_EQ(actual, std::vector<int>(ids.begin() + pos * k, ids.begin() + (pos + rows) * k));
                auto compare = [&](const char* suffix, const float* device, size_t width) {
                    SCOPED_TRACE(suffix);
                    const auto ref = engine_test::load_golden_bin(base + suffix, n * width);
                    const auto got = engine_test::download(device, rows * width);
                    double worst = 0;
                    for (size_t r = 0; r < rows; ++r) {
                        SCOPED_TRACE(pos + r);
                        const auto a = ref.begin() + (pos + r) * width;
                        const auto b = got.begin() + r * width;
                        worst = std::max(worst, relative_error({a, a + width}, {b, b + width}));
                    }
                    return worst;
                };
                compare("scores.bin", ffn.scores(), k);
                branch_err = std::max(branch_err, compare("shared.bin", ffn.shared(), h));
                branch_err = std::max(branch_err, compare("routed.bin", ffn.routed(), h));
                hidden_err = std::max(hidden_err, compare("hidden.bin", impl.d_X_accum, h));
            };
            for (size_t pos = 0; pos < n;) {
                const size_t rows = chunked && pos + 1 < n ?
                    std::min(n - 1 - pos, impl.m_token_capacity) : 1;
                // The last input is always a forced decode after the prompt.
                const auto status = rows == 1
                    ? impl.run_token(tokens[pos], static_cast<int>(pos), 0, false)
                    : impl.run_chunk(tokens.data() + pos, static_cast<int>(pos),
                                     static_cast<int>(rows), 0, false);
                ASSERT_EQ(status, EngineStatus::Success);
                pos += rows;
            }
            impl.m_moe_probe = {};
            const auto& geo = impl.ssm_state->geometry();
            for (int i = 0; i < depth; ++i) {
                SCOPED_TRACE(i);
                EXPECT_EQ(seen[i], n);
                auto check = [&](const char* suffix, const std::vector<float>& data) {
                    SCOPED_TRACE(suffix);
                    const auto ref = engine_test::load_golden_bin(layer_path(i) + suffix, data.size());
                    state_err = std::max(state_err, relative_error(ref, data));
                };
                if (cfg.layer_types[i] == AttnKind::Linear) {
                    const int ord = impl.m_linear_layer_index[i];
                    check("ssm.bin", engine_test::download(impl.ssm_state->rec_state(0, ord),
                                                          geo.rec_elems_per_layer()));
                    check("conv.bin", engine_test::download(impl.ssm_state->conv_state(0, ord),
                                                           geo.conv_elems_per_layer()));
                } else {
                    // Device [head,context,d] -> reference [token,head,d].
                    const size_t dim = cfg.head_dim, heads = cfg.num_key_value_heads;
                    const size_t stride = impl.m_full_kv_layer_stride;
                    auto kv = [&](const float* plane) {
                        auto live = engine_test::download(plane + impl.m_full_layer_index[i] * stride, stride);
                        std::vector<float> result(n * heads * dim);
                        for (size_t t = 0; t < n; ++t)
                            for (size_t head = 0; head < heads; ++head)
                                std::copy_n(live.data() + (head * DecoderSlice::context + t) * dim,
                                            dim, result.data() + (t * heads + head) * dim);
                        return result;
                    };
                    check("k.bin", kv(impl.d_full_k_cache.get()));
                    check("v.bin", kv(impl.d_full_v_cache.get()));
                }
            }
            const auto after = impl.m_moe_cache->stats();
            EXPECT_GT(after.evictions, before.evictions);
            EXPECT_EQ(after.bytes_read - before.bytes_read,
                      (after.misses - before.misses) * blackwell::moe::ExpertCache::bytes_per_expert(cfg));
            size_t free_now;
            ASSERT_EQ(cudaMemGetInfo(&free_now, &total), cudaSuccess);
            EXPECT_GE(free_now, 1536ull << 20);
            std::cout << "[prefix] depth=" << depth << " slots=" << slots << " chunked=" << chunked
                      << " max relative L2 hidden=" << hidden_err << " branches=" << branch_err
                      << " state=" << state_err << " misses=" << after.misses - before.misses
                      << " evictions=" << after.evictions - before.evictions
                      << " free delta MiB=" << (double(free_before) - double(free_now)) / (1 << 20) << "\n";
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Hybrid, QwenMoePrefix, ::testing::Values(4, 8),
    [](const ::testing::TestParamInfo<int>& p) { return "Layers" + std::to_string(p.param); });

} // namespace

#ifdef BLACKWELL_Q4_DRAFTS
#include "kernels/q4_gemm.cuh"

namespace {
// Synthetic private ABI only. Each parameter selects a different layer seed,
// expert slice and projection shape. No assertion about a checkpoint format.
struct ProjectionCase { int layer, first_expert, count, m, n, k; };
class Q4Projection : public ::testing::TestWithParam<ProjectionCase> {};

TEST_P(Q4Projection, IndependentDequantizedDotProducts) {
    const auto [layer, first, count, m, n, k] = GetParam();
    for (int expert = first; expert < first + count; ++expert) {
        SCOPED_TRACE(expert);
        std::vector<uint8_t> packed(n*k/2);
        std::vector<float> x(m*k), scales(n*k/16);
        // Dyadic operands keep this bounded oracle exactly representable.
        uint32_t seed = 997u * (layer + 1) + expert;
        auto next = [&] { seed = seed * 1664525u + 1013904223u; return seed >> 24; };
        for (auto& b : packed) b = static_cast<uint8_t>(next());
        for (auto& a : x) a = (int(next()) - 128) / 64.f;
        for (auto& s : scales) s = (1 + next() % 8) / 4.f;
        CudaVector<float> dx(x.size()), ds(scales.size()), dy(m*n);
        CudaVector<uint8_t> dw(packed.size());
        CudaVector<int> flag(1);
        dx.upload(x);
        dw.upload(packed);
        ds.upload(scales);
        const blackwell::qwen4::E2m1Gemm op{
            m,n,k,0.5f,0.25f, {dx.d_ptr,x.size()*sizeof(float)}, {dw.d_ptr,packed.size()},
            {ds.d_ptr,scales.size()*sizeof(float)}, {dy.d_ptr,size_t(m*n)*sizeof(float)},
            {flag.d_ptr,sizeof(int)}};
        ASSERT_EQ(blackwell::qwen4::launch_e2m1_gemm(op, nullptr), cudaSuccess);
        std::vector<int> status;
        flag.download(status);
        ASSERT_EQ(status.at(0), 0);
        std::vector<float> got;
        dy.download(got);
        for (int j = 0; j < n; ++j) {
            std::vector<double> w(k);
            for (int h = 0; h < k; ++h) {
                const int code = (packed[j*(k/2)+h/2] >> (4*(h%2))) & 15;
                const int exp = (code >> 1) & 3;
                const double frac = (code & 1) * 0.5;
                const double mag = exp ? std::ldexp(1.0 + frac, exp-1) : frac;
                w[h] = (code < 8 ? mag : -mag) * scales[j*(k/16)+h/16] * 0.25;
            }
            for (int i = 0; i < m; ++i) {
                double dot = 0;
                for (int h = 0; h < k; ++h) dot += x[i*k+h] * 0.5 * w[h];
                ASSERT_EQ(got.at(i*n+j), float(dot)) << i << "," << j;
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Synthetic, Q4Projection, ::testing::Values(
    ProjectionCase{0,0,1,1,3,16}, ProjectionCase{1,7,2,5,17,48},
    ProjectionCase{3,254,2,3,9,512}));
} // namespace
#endif
#ifdef BLACKWELL_Q4_DRAFTS
#include <cuda_fp8.h>

namespace {
// Offline only. check_q4.py verifies pinned raw ranges and generates an
// independent, temporary FP32 oracle for one expert. No model initialization.
template<class T>
std::vector<T> q4_slice(const std::string& path, int projection, size_t count) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto bytes = static_cast<std::streamoff>(count * sizeof(T));
    if (in.tellg() != 3 * bytes)
        throw std::runtime_error("Wrong Q4 fixture length: " + path);
    std::vector<T> data(count);
    if (!in.seekg(projection * bytes).read(reinterpret_cast<char*>(data.data()), bytes))
        throw std::runtime_error("Short Q4 fixture: " + path);
    return data;
}

class Q4RealWeights : public ::testing::TestWithParam<int> {};

TEST_P(Q4RealWeights, EveryPackedPairAndBlock) {
    const auto prefix = env_or("BLACKWELL_Q4_SLICE", "");
    const auto oracle = env_or("BLACKWELL_Q4_ORACLE", "");
    if (prefix.empty() && oracle.empty()) GTEST_SKIP() << "Select a verified slice via check_q4.py";
    ASSERT_FALSE(prefix.empty());
    ASSERT_FALSE(oracle.empty());
    const int projection = GetParam(); // down, gate, up
    const int k = projection == 0 ? 512 : 2048;
    const int n = projection == 0 ? 2048 : 512;
    const auto pairs = q4_slice<uint8_t>(prefix + "-packed.bin", projection, n*k/2);
    const auto raw = q4_slice<uint8_t>(prefix + "-scales.bin", projection, n*k/16);
    const auto scalars = q4_slice<float>(prefix + "-scalars.bin", projection, 2);
    const auto expected = q4_slice<float>(oracle, projection, n*k);
    for (float s : scalars) ASSERT_TRUE(std::isfinite(s) && s > 0);
    std::vector<float> scales(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        __nv_fp8_e4m3 e;
        e.__x = raw[i];
        scales[i] = static_cast<float>(e);
        ASSERT_TRUE(std::isfinite(scales[i]) && scales[i] > 0);
    }

    // X is a tile of the identity. Y exposes every dequantized weight
    // directly, without cancellation between neighboring input columns.
    constexpr int tile = 32;
    CudaVector<uint8_t> weights(pairs.size());
    CudaVector<float> blocks(scales.size()), x(tile*k), y(tile*n);
    CudaVector<int> status(1);
    weights.upload(pairs);
    blocks.upload(scales);
    std::vector<float> basis(tile*k), got;
    std::vector<int> invalid;
    for (int col = 0; col <= k; col += tile) {
        // The extra tile is an activation-scale probe, not an activation quantizer.
        const int base = col == k ? 0 : col;
        const float input = col == k ? scalars[0] : 1.0f;
        std::fill(basis.begin(), basis.end(), 0.0f);
        for (int t = 0; t < tile; ++t) basis[t*k + base + t] = 1.0f;
        x.upload(basis);
        const blackwell::qwen4::E2m1Gemm op{
            tile,n,k,input,scalars[1], {x.d_ptr,basis.size()*sizeof(float)},
            {weights.d_ptr,pairs.size()}, {blocks.d_ptr,scales.size()*sizeof(float)},
            {y.d_ptr,size_t(tile*n)*sizeof(float)}, {status.d_ptr,sizeof(int)}};
        ASSERT_EQ(blackwell::qwen4::launch_e2m1_gemm(op, nullptr), cudaSuccess);
        status.download(invalid);
        ASSERT_EQ(invalid.at(0), 0);
        y.download(got);
        for (int t = 0; t < tile; ++t)
            for (int row = 0; row < n; ++row) {
                const float want = expected[row*k + base + t] * input;
                ASSERT_EQ(got[t*n+row], want) << "row=" << row << " column=" << base+t
                                             << " activation probe=" << (col == k);
            }
    }
}

INSTANTIATE_TEST_SUITE_P(Export, Q4RealWeights, ::testing::Values(0, 1, 2),
    [](const ::testing::TestParamInfo<int>& p) {
        return p.param == 0 ? "Down" : p.param == 1 ? "Gate" : "Up";
    });
} // namespace
#endif
