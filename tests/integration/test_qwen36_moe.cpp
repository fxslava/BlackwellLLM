// Migrated from the hybrid suite at 88f1291. Hidden states only.
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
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
#ifdef BLACKWELL_Q4_DRAFTS
#include <sstream>
#include <chrono>
#include <map>
#include <optional>
#include <nvtx3/nvToolsExt.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif
#include "q4_cpu.h"
#include "q4_ngram.h"
#include "q4_offload.h"
#include "q4_record.h"
#include "kernels/q4_mix.cuh"
#include "kernels/q4_ple.cuh"
#include "kernels/q4_indexer.cuh"
#include "kernels/q4_paged_attention.cuh"
#include "kernels/kv_int8.cuh"
#include "kernels/moe_experts.cuh"

namespace {
using namespace blackwell::qwen4;
using Probe = nlohmann::json;

void compare_rows(std::span<const float> got, int p, const Probe& ref, size_t rows = 3, bool zero = false) {
    const int n = p ? 512 : 2048;
    const auto expected = ref.get<std::vector<double>>();
    ASSERT_EQ(got.size(), expected.size());
    ASSERT_EQ(expected.size(), rows*n);
    for (size_t row = 0; row < rows; ++row) {
        double err2 = 0, norm2 = 0, peak = 0, worst = 0;
        for (int j = 0; j < n; ++j) {
            const size_t i = row*n + j;
            ASSERT_TRUE(std::isfinite(got[i]));
            const auto delta = got[i] - expected[i];
            err2 += delta * delta;
            norm2 += expected[i] * expected[i];
            peak = (std::max)(peak, std::abs(expected[i]));
            worst = (std::max)(worst, std::abs(delta));
        }
        if (zero) {
            EXPECT_EQ(norm2, 0);
            EXPECT_EQ(worst, 0);
            continue;
        }
        ASSERT_GT(norm2, 0);
        std::cout << "projection=" << p << " row=" << row << " relative_l2=" << std::sqrt(err2/norm2)
                  << " max_abs=" << worst << "\n";
        EXPECT_LT(std::sqrt(err2/norm2), 1e-5);
        EXPECT_LT(worst, 2e-5 * peak + 1e-6);
    }
}

void check_projection(const uint8_t* record, int p, const float* input, const Probe& ref) {
    constexpr size_t rows = 3;
    const int k = p ? 2048 : 512, n = p ? 512 : 2048;
    const size_t count = size_t(n) * k;
    const auto* packed = record + Nvfp4Record::weight_offset(p);
    const auto* fp8 = record + Nvfp4Record::block_offset(p);
    const auto* pair = record + Nvfp4Record::pair_offset(p);
    float scales[2];
    ASSERT_EQ(cudaMemcpy(scales, pair, sizeof(scales), cudaMemcpyDeviceToHost), cudaSuccess);
    for (float scale : scales) ASSERT_TRUE(std::isfinite(scale) && scale > 0);
    std::vector<uint8_t> raw(count/16);
    ASSERT_EQ(cudaMemcpy(raw.data(), fp8, raw.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    std::vector<float> block(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        __nv_fp8_e4m3 e;
        e.__x = raw[i];
        block[i] = static_cast<float>(e);
    }
    CudaVector<float> ds(block.size()), y(rows*n);
    CudaVector<int> flag(1);
    ds.upload(block);
    // Input is already FP32. scales[0] belongs to activation quantization.
    E2m1Gemm op{int(rows), n, k, 1.0f, scales[1], {input, rows*k*sizeof(float)},
                {packed, count/2}, {ds.d_ptr, block.size()*sizeof(float)},
                {y.d_ptr, rows*n*sizeof(float)}, {flag.d_ptr, sizeof(int)}};
    ASSERT_EQ(launch_e2m1_gemm(op, nullptr), cudaSuccess);
    std::vector<int> status;
    flag.download(status);
    ASSERT_EQ(status.at(0), 0);
    std::vector<float> got;
    y.download(got);
    compare_rows(got, p, ref);
}

// Fixed route with scales expanded once outside timing. Isolated M=3 dots
// or M=1 connected expert branches. Observe status before dependent work.
void trace_route(const blackwell::moe::ExpertCache::Preload& source,
                 const std::vector<int>& ranks, const std::vector<float>& weights,
                 const float* x, size_t slots, const Probe& refs, bool chain, bool reuse,
                 std::vector<float>& output) {
    const int rows = chain ? 1 : 3;
    constexpr size_t groups = Nvfp4Record::scales / 3;
    std::vector<float> decoded(ranks.size()*3*groups);
    std::vector<float> globals(ranks.size()*3), inputs(globals.size());
    std::vector<uint8_t> bytes(source.raw_bytes);
    for (size_t i = 0; i < ranks.size(); ++i) {
        source.read(ranks[i], bytes);
        for (size_t j = 0; j < 3*groups; ++j) {
            __nv_fp8_e4m3 v;
            v.__x = bytes[Nvfp4Record::packed+j];
            decoded[i*3*groups+j] = static_cast<float>(v);
        }
        for (size_t p = 0; p < 3; ++p) {
            const auto* pair = bytes.data()+Nvfp4Record::pair_offset(p);
            std::memcpy(&inputs[i*3+p], pair, 4);
            std::memcpy(&globals[i*3+p], pair+sizeof(float), 4);
        }
    }
    CudaVector<float> scales(decoded.size()), y(ranks.size()*rows*3072);
    // Scratch stays outside timed regions, absent in the isolated benchmark.
    std::optional<CudaVector<float>> restored, product;
    std::optional<CudaVector<uint8_t>> codes, local;
    if (chain) {
        if (reuse) {
            // Fixed row, same calibrated input scale for all selected gate/up
            // projections. Keep its conversion live across all eight leases.
            for (size_t j = 0; j < inputs.size(); ++j)
                if (j%3) ASSERT_EQ(inputs[j], inputs.at(1));
        }
        restored.emplace(reuse ? 2048+512 : 2048);
        product.emplace(512);
        codes.emplace(1024);
        local.emplace(128);
    }
    scales.upload(decoded);
    CudaVector<int> flags(globals.size());
    size_t free, total;
    ASSERT_EQ(cudaMemGetInfo(&free, &total), cudaSuccess);
    ASSERT_GE(free, (1536ull << 20) + slots*Nvfp4Record::stride);
    ExclusiveExperts cache(source, slots);
    size_t after;
    ASSERT_EQ(cudaMemGetInfo(&after, &total), cudaSuccess);
    std::cout << "slots=" << slots << " free_before=" << free << " free_after=" << after
              << " total=" << total << "\n";
    ASSERT_GE(after, 1536ull << 20);
    std::vector<int> status;
    const std::string label = std::string(reuse ? "reuse-" : chain ? "chain-" : "q4-")
                              + (slots == 1 ? "cold" : "hot");
    for (int rep = 0; rep <= 7; ++rep) {
        size_t i = 0;
        const auto before = cache.stats();
        if (rep) nvtxRangePushA(label.c_str());
        const auto start = std::chrono::steady_clock::now();
        cache.dispatch(0, ranks, weights, [&](int id, float, const uint8_t* record) {
            ASSERT_EQ(id, ranks.at(i));
            float* out = y.d_ptr + i*rows*3072;
            for (int step = 0; step < 3; ++step) {
                const int p = chain ? (step+1)%3 : step;
                const int k = p ? 2048 : 512, n = p ? 512 : 2048;
                const auto j = i*3+p;
                const size_t count = size_t(rows)*k;
                const float* input = x;
                if (chain) {
                    if (p == 0) {
                        blackwell::moe::expert_swiglu(out+2048, out+2560, 512, 1, 512, product->d_ptr);
                        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
                        input = product->d_ptr;
                    }
                    float* converted = restored->d_ptr + (reuse && !p ? 2048 : 0);
                    if (!reuse || !p || (i == 0 && step == 0)) {
                        Nvfp4Activation q{1,k,inputs[j], {input,count*4}, {codes->d_ptr,count/2},
                            {local->d_ptr,count/16}, {converted,count*4}, {flags.d_ptr+j,4}};
                        ASSERT_EQ(launch_nvfp4_activation(q, nullptr), cudaSuccess);
                        int invalid;
                        ASSERT_EQ(cudaMemcpy(&invalid, flags.d_ptr+j, 4, cudaMemcpyDeviceToHost), cudaSuccess);
                        ASSERT_EQ(invalid, 0);
                    }
                    input = converted;
                }
                const size_t offset = p ? size_t(rows)*(1536+p*512) : 0;
                E2m1Gemm op{rows,n,k,1,globals[j], {input,count*sizeof(float)},
                    {record+Nvfp4Record::weight_offset(p),Nvfp4Record::packed/3},
                    {scales.d_ptr+j*groups,groups*sizeof(float)},
                    {out+offset,size_t(rows)*n*sizeof(float)}, {flags.d_ptr+j,sizeof(int)}};
                ASSERT_EQ(launch_e2m1_gemm(op, nullptr), cudaSuccess);
                if (chain && p && (!reuse || p == 2)) {
                    // Neither gate nor up is consumed until SwiGLU. Check
                    // both adjacent flags together before allowing that join.
                    int invalid[2]{};
                    const int extra = reuse ? 1 : 0;
                    ASSERT_EQ(cudaMemcpy(invalid, flags.d_ptr+j-extra, (1+extra)*sizeof(int),
                                         cudaMemcpyDeviceToHost), cudaSuccess);
                    ASSERT_EQ(invalid[0], 0);
                    ASSERT_EQ(invalid[1], 0);
                }
            }
            ++i;
        });
        flags.download(status); // one default-stream join before using any result
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (rep) nvtxRangePop();
        ASSERT_EQ(i, ranks.size());
        ASSERT_EQ(status, std::vector<int>(globals.size(), 0));
        const bool hot = rep && slots == ranks.size();
        ASSERT_EQ(cache.stats().misses-before.misses, hot ? 0u : ranks.size());
        ASSERT_EQ(cache.stats().hits-before.hits, hot ? ranks.size() : 0u);
        if (rep) ASSERT_EQ(cache.stats().evictions-before.evictions, hot ? 0u : ranks.size());
        if (rep) std::cout << label << " slots=" << slots << " route_us="
                           << std::chrono::duration<double,std::micro>(elapsed).count() << "\n";
    }
    y.download(output);
    std::span<const float> remaining(output);
    ASSERT_EQ(refs.size(), globals.size());
    for (size_t j = 0; j < refs.size(); ++j) {
        const int p = static_cast<int>(j % 3);
        const size_t count = rows * (p ? 512 : 2048);
        SCOPED_TRACE(ranks[j/3]);
        compare_rows(remaining.first(count), p, refs.at(j), rows);
        remaining = remaining.subspan(count);
    }
}

TEST(Q4Stage, Layer0) {
    const auto plan = env_or("BLACKWELL_Q4_STAGE", "");
    if (plan.empty()) GTEST_SKIP() << "Use check_q4_stage.py";
    const Probe data = Probe::parse(std::ifstream(plan));
    std::ifstream file(data.at("path").get<std::string>(), std::ios::binary);
    ASSERT_TRUE(file);
    const auto inputs = data.at("x").get<std::vector<float>>();
    ASSERT_EQ(inputs.size(), 8192u);
    CudaVector<float> x(inputs.size()), logits(256), scores(8);
    CudaVector<int> ids(8);
    x.upload(inputs);
    std::vector<__nv_bfloat16> gate(256*2048);
    ASSERT_TRUE(file.seekg(data.at("gate_offset").get<std::streamoff>())
        .read(reinterpret_cast<char*>(gate.data()), gate.size()*sizeof(__nv_bfloat16)));
    CudaVector<__nv_bfloat16> gate_device(gate.size());
    gate_device.upload(gate);
    launch_bf16_gemv_kernel(gate_device.d_ptr, x.d_ptr, logits.d_ptr, 256, 2048);
    ASSERT_EQ(blackwell::moe::launch_router_topk(logits, ids, scores, 1, 256, 8), cudaSuccess);
    std::vector<int> ranks;
    std::vector<float> weights, actual;
    ids.download(ranks);
    scores.download(weights);
    logits.download(actual);
    ASSERT_EQ(ranks, data.at("ids").get<std::vector<int>>());
    for (int j = 0; j < 256; ++j) ASSERT_NEAR(actual[j], data.at("logits").at(j).get<float>(), 2e-5);
    for (int j = 0; j < 8; ++j) ASSERT_NEAR(weights[j], data.at("scores").at(j).get<float>(), 2e-6);

    using Fields = std::array<uint64_t,4>;
    const auto offsets = data.at("records").get<std::vector<std::array<Fields,3>>>();
    ASSERT_EQ(offsets.size(), 256u);
    auto describe = [&](size_t key) {
        Nvfp4Record::Source parts{};
        for (size_t p = 0; p < parts.size(); ++p) {
            const auto& a = offsets.at(key)[p];
            parts[p] = {&file, a[0], a[1], a[2], a[3]};
        }
        return parts;
    };
    {
        // Simulate the indexed layer-33 split with a real layer-0 gate in a
        // second stream. Explicitly exercise an 8-mod-16 byte origin.
        auto parts = describe(ranks[0]);
        std::vector<uint8_t> original(Nvfp4Record::raw), split(original.size());
        Nvfp4Record::read(parts, original);
        std::string gate_bytes(8, 0);
        const char* bytes = reinterpret_cast<const char*>(original.data());
        gate_bytes.append(bytes + Nvfp4Record::weight_offset(1), 524288);
        gate_bytes.append(bytes + Nvfp4Record::block_offset(1), 65536);
        gate_bytes.append(bytes + Nvfp4Record::pair_offset(1), 8);
        std::istringstream other(gate_bytes);
        parts[1] = {&other, 8, 8+524288, 8+524288+65536, 12+524288+65536};
        Nvfp4Record::read(parts, split);
        ASSERT_EQ(original, split);
        parts[1].global += 4;
        EXPECT_THROW(Nvfp4Record::read(parts, split), std::runtime_error);
        parts[1].global = parts[1].input;
        EXPECT_THROW(Nvfp4Record::read(parts, split), std::runtime_error);
    }
    size_t reads = 0;
    blackwell::moe::ExpertCache::Preload source{256, 256, Nvfp4Record::raw, 256*Nvfp4Record::stride,
        [&](size_t key, std::span<uint8_t> dst) {
            Nvfp4Record::read(describe(key), dst);
            ++reads;
        }};
    const bool chain = data.contains("chain");
    if (chain || env_or("BLACKWELL_Q4_TRACE", "") == "1") {
        std::vector<float> original, optimized;
        for (size_t slots : {1, 8}) {
            const auto& refs = data.at(chain ? "chain" : "matmul");
            ASSERT_NO_FATAL_FAILURE(trace_route(source, ranks, weights, x.d_ptr, slots, refs, chain, false, original));
            if (chain) {
                ASSERT_NO_FATAL_FAILURE(trace_route(source, ranks, weights, x.d_ptr, slots, refs, true, true, optimized));
                ASSERT_EQ(original.size(), optimized.size());
                ASSERT_EQ(std::memcmp(original.data(), optimized.data(), original.size()*sizeof(float)), 0);
                std::cout << "conversion reuse bitwise equal slots=" << slots << "\n";
            }
        }
    }
    const auto reads_before = reads;
    ExclusiveExperts cache(source, 1);
    file.close(); // no possible reread on miss or cancellation
    ASSERT_EQ(cache.device_bytes(), Nvfp4Record::stride);
    ASSERT_EQ(cache.pinned_bytes(), 2*Nvfp4Record::stride);
    cache.dispatch(0, ranks, weights, [&](int id, float, const uint8_t* record) {
        ASSERT_TRUE(cache.on_device(0, id));
        ASSERT_EQ(cache.stats().host_experts, 255u);
        ASSERT_EQ(cache.stats().device_experts, 1u);
        ASSERT_EQ(reinterpret_cast<uintptr_t>(record) % 16, 0u);
        if (id == ranks[0])
            for (int p = 0; p < 3; ++p)
                check_projection(record, p, x.d_ptr, data.at("matmul").at(p));
    });
    ASSERT_EQ(cache.stats().evictions, 7u);
    (void)cache.acquire(0, ranks[0]);
    cache.cancel();
    ASSERT_EQ(cache.stats().host_experts, 256u);
    ASSERT_EQ(cache.stats().device_experts, 0u);
    ASSERT_EQ(cache.stats().writebacks, 9u);
    const auto* replay = cache.acquire(0, ranks[0]);
    check_projection(replay, 0, x.d_ptr, data.at("matmul").at(0));
    cache.release();
    ASSERT_EQ(cache.stats().bytes_read, 256*Nvfp4Record::raw);
    ASSERT_EQ(reads - reads_before, 256u);
    std::cout << "preload=" << cache.stats().bytes_read << " reads=" << reads - reads_before
              << " writebacks=" << cache.stats().writebacks << " evictions=" << cache.stats().evictions
              << " host=" << cache.stats().host_experts << " gpu=" << cache.stats().device_experts << "\n";

    std::vector<__nv_bfloat16> norm;
    for (const auto& v : data.at("norm")) norm.push_back(__float2bfloat16(v.get<float>()));
    ASSERT_EQ(norm.size(), inputs.size());
    CudaVector<__nv_bfloat16> w(norm.size());
    w.upload(norm);
    ASSERT_EQ(launch_norm({x.d_ptr,inputs.size()}, {x.d_ptr,inputs.size()}, {w.d_ptr,norm.size()},
                          1,8192,1e-6f,false), cudaSuccess);
    x.download(actual);
    for (size_t j = 0; j < actual.size(); ++j)
        ASSERT_NEAR(actual[j], data.at("normalized").at(j).get<float>(), 2e-6f*(1+std::abs(actual[j])));
}

TEST(Q4Stage, CrossShard) {
    const auto plan = env_or("BLACKWELL_Q4_STAGE", "");
    if (plan.empty()) GTEST_SKIP() << "Use check_q4_stage.py";
    const Probe data = Probe::parse(std::ifstream(plan));
    const auto inputs = data.at("x").get<std::vector<float>>();
    ASSERT_EQ(inputs.size(), 8192u);
    CudaVector<float> x(inputs.size());
    x.upload(inputs);
    std::vector<uint8_t> host(Nvfp4Record::raw);
    CudaVector<uint8_t> device(host.size());
    const bool verify_cpu = env_or("BLACKWELL_Q4_CPU", "0") == "1";
    bool saw_split = false;
    for (const auto& test : data.at("cases")) {
        const auto layer = test.at("layer").get<int>(), expert = test.at("expert").get<int>();
        SCOPED_TRACE(::testing::Message() << "layer=" << layer << " expert=" << expert);
        // Reuse a single stream per file so the record reader checks joint extents.
        std::map<std::string, std::ifstream> files;
        Nvfp4Record::Source parts{};
        ASSERT_EQ(test.at("records").size(), parts.size());
        ASSERT_EQ(test.at("matmul").size(), parts.size());
        for (size_t p = 0; p < parts.size(); ++p) {
            const auto& record = test.at("records").at(p);
            const auto path = record.at("path").get<std::string>();
            auto it = files.try_emplace(path, path, std::ios::binary).first;
            ASSERT_TRUE(it->second) << path;
            ASSERT_EQ(record.at("offsets").size(), 4u);
            const auto a = record.at("offsets").get<std::array<uint64_t,4>>();
            parts[p] = {&it->second, a[0], a[1], a[2], a[3]};
        }
        std::cout << "layer=" << layer << " expert=" << expert << " shards=" << files.size() << "\n";
        saw_split |= files.size() > 1;
        Nvfp4Record::read(parts, host);
        ASSERT_EQ(test.contains("cpu"), verify_cpu);
        if (verify_cpu) {
            const auto v = test.at("activation").get<std::vector<float>>();
            float g;
            std::memcpy(&g, host.data()+Nvfp4Record::pair_offset(1), sizeof(g));
            std::vector<uint8_t> codes(1024), local(128);
            std::vector<float> restored(2048);
            cpu::quantize(v, g, restored, codes, local);
            EXPECT_EQ(codes, test.at("codes").get<std::vector<uint8_t>>());
            EXPECT_EQ(local, test.at("local").get<std::vector<uint8_t>>());
            const auto exact = test.at("restored").get<std::vector<float>>();
            ASSERT_EQ(exact.size(), restored.size());
            EXPECT_EQ(std::memcmp(exact.data(), restored.data(), restored.size()*sizeof(float)), 0);
            ASSERT_EQ(cpu::resolve(cpu::Isa::scalar), cpu::Isa::scalar);
            for (auto mode : {cpu::Isa::scalar, cpu::Isa::avx2, cpu::Isa::avx512}) {
                if (cpu::resolve(mode) != mode) continue;
                SCOPED_TRACE(int(mode));
                std::cout << "CPU verification ISA=" << int(mode) << "\n";
                auto result = cpu::expert(host, v, mode);
                auto& refs = test.at("cpu");
                compare_rows(result.gate, 1, refs.at(1), 1, layer == 1);
                compare_rows(result.up, 2, refs.at(2), 1, layer == 1);
                compare_rows(result.product, 3, refs.at(3), 1, layer == 1);
                compare_rows(result.down, 0, refs.at(0), 1, layer == 1);
            }
        }
        device.upload(host);
        for (int p = 0; p < 3; ++p)
            ASSERT_NO_FATAL_FAILURE(check_projection(device.d_ptr, p, x.d_ptr, test.at("matmul").at(p)));
    }
    ASSERT_TRUE(saw_split) << "No split expert exercised";
    if (verify_cpu) RecordProperty("cpu_probe", "CrossShard");
}

TEST(Q4Stage, Ple) {
    const auto plan = env_or("BLACKWELL_Q4_STAGE", "");
    if (plan.empty()) GTEST_SKIP() << "Use check_q4_stage.py";
    const Probe data = Probe::parse(std::ifstream(plan));
    const auto path = data.at("path").get<std::string>();
    const float scale = data.at("scale").get<float>();
    std::vector<NgramPart> parts;
    for (const auto& t : data.at("parts"))
        parts.push_back({path, t.at(0).get<uint64_t>(), t.at(1).get<uint64_t>(), 128});
    ASSERT_EQ(parts.size(), 128u);
    ASSERT_EQ(data.at("rows").size(), 12u);
    NgramReader reader;
    for (const auto& r : data.at("rows")) {
        const auto start = std::chrono::steady_clock::now();
        const auto row = reader.read(parts, r.at(0).get<size_t>(), r.at(1).get<uint64_t>());
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (env_or("BLACKWELL_Q4_TRACE", "") == "1")
            std::cout << "ple_us=" << std::chrono::duration<double,std::micro>(elapsed).count() << "\n";
        ASSERT_EQ(row, r.at(2).get<std::vector<uint8_t>>());
        for (size_t i = 0; i < row.size(); ++i) {
            __nv_fp8_e4m3 fp;
            fp.__x = row[i];
            ASSERT_EQ(static_cast<float>(fp)*scale, r.at(3).at(i).get<float>());
        }
    }
    EXPECT_THROW(reader.read(parts, 128, 0), std::out_of_range);
    EXPECT_THROW(reader.read(parts, 127, 1250028), std::out_of_range);
}

TEST(Q4Stage, Activation) {
    const auto plan = env_or("BLACKWELL_Q4_STAGE", "");
    if (plan.empty()) GTEST_SKIP() << "Use q4_semantics.py";
    const Probe data = Probe::parse(std::ifstream(plan));
    const auto input = data.at("x").get<std::vector<float>>();
    const int k = data.at("k").get<int>();
    ASSERT_TRUE(k == 512 || k == 2048);
    ASSERT_EQ(input.size(), 3u*k);
    const auto bytes = input.size()*sizeof(float);
    CudaVector<float> x(input.size()), restored(input.size());
    CudaVector<uint8_t> packed(input.size()/2), local(input.size()/16);
    CudaVector<int> invalid(1);
    x.upload(input);
    const Nvfp4Activation op{3, k, data.at("scale").get<float>(), {x.d_ptr, bytes},
        {packed.d_ptr, input.size()/2}, {local.d_ptr, input.size()/16},
        {restored.d_ptr, bytes}, {invalid.d_ptr, sizeof(int)}};
    ASSERT_EQ(launch_nvfp4_activation(op, nullptr), cudaSuccess);
    std::vector<int> status;
    invalid.download(status);
    ASSERT_EQ(status.at(0), 0);
    std::vector<uint8_t> codes;
    local.download(codes);
    ASSERT_EQ(codes, data.at("local").get<std::vector<uint8_t>>());
    packed.download(codes);
    ASSERT_EQ(codes, data.at("packed").get<std::vector<uint8_t>>());
    std::vector<float> output;
    restored.download(output);
    ASSERT_EQ(output, data.at("restored").get<std::vector<float>>());
    std::cout << "activation codes=" << input.size() << " exact, relative_l2=0 max_abs=0\n";
}


using Bf16 = __nv_bfloat16;

void upload_weight(const Probe& data, const char* name, CudaVector<Bf16>& out) {
    std::ifstream file(data.at("weights").get<std::string>(), std::ios::binary);
    std::vector<Bf16> weight(out.num_elements);
    ASSERT_TRUE(file.seekg(data.at("offsets").at(name).get<std::streamoff>())
        .read(reinterpret_cast<char*>(weight.data()), weight.size()*sizeof(Bf16))) << name;
    out.upload(weight);
}

void check_stage(std::span<const float> got, const Probe& data, const char* name) {
    const auto ref = engine_test::load_golden_bin(data.at(name).get<std::string>(), got.size());
    double err = 0, norm = 0, worst = 0, peak = 0;
    size_t index = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double value = ref[i], diff = got[i] - value;
        ASSERT_TRUE(std::isfinite(diff)) << name << " " << i;
        err += diff*diff;
        norm += value*value;
        if (std::abs(diff) > worst) { worst = std::abs(diff); index = i; }
        peak = (std::max)(peak, std::abs(value));
    }
    ASSERT_GT(norm, 0);
    std::cout << name << " relative_l2=" << std::sqrt(err/norm) << " max_abs=" << worst
              << " at=" << index << " GPU=" << got[index] << " CPU=" << ref[index] << "\n";
    EXPECT_LT(std::sqrt(err/norm), 1e-5) << name;
    EXPECT_LT(worst, 2e-5*peak + 1e-6) << name;
}

void check_device(const CudaVector<float>& device, const Probe& data, const char* name) {
    std::vector<float> values;
    device.download(values);
    check_stage(values, data, name);
}

TEST(Q4Stage, Hyper) {
    const auto plan = env_or("BLACKWELL_Q4_STAGE", "");
    if (plan.empty()) GTEST_SKIP() << "Use q4_semantics.py";
    const Probe data = Probe::parse(std::ifstream(plan));
    constexpr size_t T=2, H=2048, D=4*H, R=256;
    CudaVector<float> x(T*D), z(T*D), low(T*R), high(T*D), mixed(T*H), injection(T*4);
    CudaVector<Bf16> norm(D), down(R*D), up(D*R), inject(4*D);
    x.upload(engine_test::load_golden_bin(data.at("x").get<std::string>(), T*D));
    ASSERT_NO_FATAL_FAILURE(upload_weight(data, "hc_norm", norm));
    ASSERT_NO_FATAL_FAILURE(upload_weight(data, "input_mix_weight_down", down));
    ASSERT_NO_FATAL_FAILURE(upload_weight(data, "input_mix_weight_up", up));
    HcRead op{T,H,R,{x,T*D},{norm,D},{down,R*D},{up,D*R},{},
              {z,T*D},{low,T*R},{high,T*D},{mixed,T*H},{}};
    if (data.contains("inject")) {
        ASSERT_NO_FATAL_FAILURE(upload_weight(data, "block_inject_weight", inject));
        op.inject = {inject,4*D};
        op.injection = {injection,T*4};
    }
    ASSERT_EQ(launch_hc_read(op, nullptr), cudaSuccess);
    check_device(z, data, "z");
    check_device(low, data, "low");
    check_device(high, data, "high");
    check_device(mixed, data, "mixed");
    if (data.contains("inject")) {
        check_device(injection, data, "inject");
        CudaVector<float> block(T*H), joined(T*D);
        block.upload(engine_test::load_golden_bin(data.at("block").get<std::string>(), T*H));
        ASSERT_EQ(launch_hc_join({x,T*D},{block,T*H},{injection,T*4},{joined,T*D},T,H,nullptr), cudaSuccess);
        check_device(joined, data, "joined");
    }
}


// The CPU reference has already read these rows. "First" measures an empty
// private cache, with no claim of flushing Windows' file cache. Count logical
// payload and process I/O separately; neither measures physical SSD sectors.
void check_residency(std::span<const NgramPart> parts,
                     std::span<const std::array<uint64_t,16>> hashes,
                     const std::vector<uint8_t>& expected) {
#ifdef _WIN32
    using Clock = std::chrono::steady_clock;
    auto us_since = [](Clock::time_point t) {
        return std::chrono::duration<double,std::micro>(Clock::now()-t).count();
    };
    auto quantile = [](std::vector<double> samples, double q) {
        std::sort(samples.begin(),samples.end());
        return samples[size_t(std::ceil(samples.size()*q))-1];
    };
    constexpr uint64_t table_bytes = 128ull*1250028*128;
    constexpr uint64_t reserve = 8ull << 30;
    NgramReader reader;
    std::vector<uint8_t> got(expected.size());
    for (auto mode : {NgramMode::Ssd,NgramMode::Hybrid,NgramMode::Ram}) {
        const char* name = mode==NgramMode::Ram ? "ram" : mode==NgramMode::Hybrid ? "hybrid" : "ssd";
        const auto budget = mode==NgramMode::Ram ? table_bytes : mode==NgramMode::Hybrid ? 64ull<<20 : 0ull;
        MEMORYSTATUSEX available{};
        available.dwLength = sizeof(available);
        ASSERT_TRUE(GlobalMemoryStatusEx(&available));
        ASSERT_GE(available.ullAvailPhys,budget+reserve);
        ASSERT_GE(available.ullAvailPageFile,budget+reserve);
        IO_COUNTERS before{},after{};
        ASSERT_TRUE(GetProcessIoCounters(GetCurrentProcess(),&before));
        const auto start = Clock::now();
        reader.configure(parts,mode,budget);
        const double setup = us_since(start);
        std::vector<double> first,warm,tile;
        for (int pass=0; pass<10; ++pass) {
            for (size_t t=0; t<hashes.size(); ++t) {
                const auto begin = Clock::now();
                reader.batch(hashes.subspan(t,1),std::span(got).subspan(t*2048,2048));
                (pass ? warm : first).push_back(us_since(begin));
            }
            ASSERT_EQ(got,expected);
        }
        for (int i=0; i<10; ++i) {
            const auto begin = Clock::now();
            reader.batch(hashes,got);
            tile.push_back(us_since(begin));
            ASSERT_EQ(got,expected);
        }
        ASSERT_TRUE(GetProcessIoCounters(GetCurrentProcess(),&after));
        PROCESS_MEMORY_COUNTERS memory{};
        ASSERT_TRUE(K32GetProcessMemoryInfo(GetCurrentProcess(),&memory,sizeof(memory)));
        const auto s = reader.stats();
        ASSERT_LE(s.resident_bytes,budget);
        ASSERT_EQ(s.hits+s.misses+s.duplicates,20*hashes.size()*16);
        ASSERT_EQ(s.source_bytes,mode==NgramMode::Ram ? table_bytes : s.misses*128);
        if (mode!=NgramMode::Ssd) ASSERT_GT(s.hits,0u);
        std::cout << "PLE mode=" << name << " tokens=" << hashes.size()
                  << " init_us=" << setup << " first_us_p50/p95=" << quantile(first,.5) << "/" << quantile(first,.95)
                  << " warm_us_p50/p95=" << quantile(warm,.5) << "/" << quantile(warm,.95)
                  << " tile_us_p50/p95=" << quantile(tile,.5) << "/" << quantile(tile,.95)
                  << " storage_bytes=" << s.resident_bytes << " logical_bytes=" << s.source_bytes
                  << " process_read_bytes=" << after.ReadTransferCount-before.ReadTransferCount
                  << " peak_working_set=" << memory.PeakWorkingSetSize << " hits=" << s.hits
                  << " misses=" << s.misses << " hit_rate=" << double(s.hits)/(s.hits+s.misses)
                  << " evictions=" << s.evictions << " duplicates=" << s.duplicates << "\n";
    }
    reader.configure(parts,NgramMode::Hybrid,136);
    std::stop_source stop;
    stop.request_stop();
    std::fill(got.begin(),got.end(),42);
    ASSERT_THROW(reader.batch(hashes,got,stop.get_token()),std::runtime_error);
    ASSERT_EQ(got,std::vector<uint8_t>(got.size(),42));
    reader.batch(hashes,got);
    ASSERT_EQ(got,expected);
    ASSERT_GT(reader.stats().evictions,0u);
    std::cout << "PLE forced evictions=" << reader.stats().evictions << "\n";
#else
    FAIL() << "The extended residency preflight requires Windows memory counters";
#endif
}

TEST(Q4Stage, Ngram) {
    const auto plan = env_or("BLACKWELL_Q4_STAGE", "");
    if (plan.empty()) GTEST_SKIP() << "Use q4_semantics.py";
    const Probe data = Probe::parse(std::ifstream(plan));
    const auto tokens = data.at("ids").get<std::vector<uint32_t>>();
    const size_t T=tokens.size(), H=2048, D=4*H;
    ASSERT_GE(T, 10u);
    ASSERT_LE(T, 64u);
    const NgramHash hash{data.at("mult").get<std::array<int64_t,3>>(),
        data.at("sizes").get<std::array<int64_t,16>>(),
        data.at("head_offsets").get<std::array<int64_t,16>>()};
    std::vector<NgramPart> parts;
    for (const auto& t : data.at("parts"))
        parts.push_back({data.at("path").get<std::string>(), t.at(0).get<uint64_t>(),
                         t.at(1).get<uint64_t>(), 128});
    ASSERT_EQ(parts.size(), 128u);
    NgramReader reader;
    NgramHistory previous;
    std::vector<uint8_t> bytes(T*H);
    std::vector<std::array<uint64_t,16>> hashes;
    for (size_t t = 0; t < T; ++t) {
        const auto rows = hash.rows(tokens[t], previous);
        ASSERT_EQ(rows, (data.at("hashes").at(t).get<std::array<uint64_t,16>>())) << t;
        hashes.push_back(rows);
        reader.gather(parts, rows, std::span<uint8_t>(bytes).subspan(t*H,H));
        previous.append(std::span<const uint32_t>(tokens).subspan(t,1));
    }
    if (env_or("BLACKWELL_Q4_RESIDENCY","")=="1") {
        ASSERT_NO_FATAL_FAILURE(check_residency(parts,hashes,bytes));
    }
    CudaVector<uint8_t> rows(T*H);
    CudaVector<float> x(T*D), history(9*D), next(9*D), embedding(T*H), key(T*D), value(T*H),
                      query(T*D), gated(T*D), normalized(T*D), y(T*D);
    CudaVector<Bf16> kp(D*H), vp(H*H), nk(D), nq(D), nc(D), conv(D*4);
    CudaVector<int> invalid(1);
    rows.upload(bytes);
    x.upload(engine_test::load_golden_bin(data.at("x").get<std::string>(), T*D));
    ASSERT_NO_FATAL_FAILURE(upload_weight(data, "key_proj", kp));
    ASSERT_NO_FATAL_FAILURE(upload_weight(data, "value_proj", vp));
    ASSERT_NO_FATAL_FAILURE(upload_weight(data, "norm_key", nk));
    ASSERT_NO_FATAL_FAILURE(upload_weight(data, "norm_query", nq));
    ASSERT_NO_FATAL_FAILURE(upload_weight(data, "norm_conv", nc));
    ASSERT_NO_FATAL_FAILURE(upload_weight(data, "conv1d", conv));
    const Ple op{int(T),data.at("scale").get<float>(),{rows,T*H},{x,T*D},{history,9*D},
        {kp,D*H},{vp,H*H},{nk,D},{nq,D},{nc,D},{conv,D*4},{embedding,T*H},{key,T*D},
        {value,T*H},{query,T*D},{gated,T*D},{normalized,T*D},{y,T*D},{next,9*D},{invalid,1}};
    ASSERT_EQ(launch_ple(op, nullptr), cudaSuccess);
    std::vector<int> status;
    invalid.download(status);
    ASSERT_EQ(status.at(0), 0);
    std::vector<float> decoded;
    embedding.download(decoded);
    ASSERT_EQ(decoded, engine_test::load_golden_bin(data.at("embedding").get<std::string>(), T*H));
    std::cout << "Exact hashes=" << T*16 << " embedding values=" << T*H << "\n";
    check_device(key, data, "key");
    check_device(value, data, "value");
    check_device(query, data, "query");
    check_device(gated, data, "gated");
    check_device(normalized, data, "normalized");
    check_device(y, data, "y");
    check_device(next, data, "next_history");

    // Fill the complete dilation window, then continue with the committed
    // history. Only the normalized convolution rows carry across the split.
    std::vector<float> full_y, full_history;
    y.download(full_y);
    next.download(full_history);
    CudaVector<float> split_y(T*D), carried(9*D);
    constexpr size_t split = 9;
    for (size_t start : {size_t(0), split}) {
        const size_t n = start ? T-split : split;
        Ple chunk = op;
        chunk.tokens = int(n);
        chunk.rows = {rows.d_ptr+start*H,n*H};
        chunk.x = {x.d_ptr+start*D,n*D};
        chunk.y = {split_y.d_ptr+start*D,n*D};
        chunk.embedding.count = chunk.value.count = n*H;
        chunk.key.count = chunk.query.count = chunk.gated.count = chunk.normalized.count = n*D;
        chunk.history.data = start ? carried.d_ptr : history.d_ptr;
        chunk.next_history.data = start ? history.d_ptr : carried.d_ptr;
        ASSERT_EQ(launch_ple(chunk, nullptr), cudaSuccess);
        invalid.download(status);
        ASSERT_EQ(status.at(0), 0);
        if (!start) {
            carried.download(decoded);
            ASSERT_TRUE(std::any_of(decoded.begin(), decoded.end(), [](float v) { return v != 0; }));
        }
    }
    split_y.download(decoded);
    ASSERT_EQ(std::memcmp(full_y.data(), decoded.data(), T*D*sizeof(float)), 0);
    history.download(decoded);
    ASSERT_EQ(std::memcmp(full_history.data(), decoded.data(), 9*D*sizeof(float)), 0);
    std::cout << "Byte-exact PLE outputs and history across split=" << split << "\n";
}


#include "q4_paged_stage.h"

void indexer_case(bool performance, bool native) {
    SCOPED_TRACE(native ? "BF16 indexer" : "FP32 indexer");

    const auto plan = env_or("BLACKWELL_Q4_STAGE", "");
    if (plan.empty()) GTEST_SKIP() << "Use q4_semantics.py";
    const Probe data = Probe::parse(std::ifstream(plan));
    constexpr int C=2055, G=C/4;
    const auto probes = data.at("probes").get<std::vector<int>>();
    ASSERT_EQ(probes.size(), 13u);
    ASSERT_EQ(probes.back(), C);
    const auto expected = engine_test::load_golden_i32(data.at(native ? "expected_b" : "expected").get<std::string>());
    ASSERT_EQ(expected.size(), probes.size()*2051);
    auto load = [&](const char* name, size_t count) {
        return engine_test::load_golden_bin(data.at(name).get<std::string>(), count);
    };
    const auto host = load(native ? "projected_b" : "projected", C*640);
    CudaVector<float> projected(C*640), queries(C*512), keys(G*128), tail(3*128), scores(C*G);
    CudaVector<int> ids(C*2051);
    CudaVector<Bf16> qnorm(128), knorm(128);
    ASSERT_NO_FATAL_FAILURE(upload_weight(data, "q_layernorm", qnorm));
    ASSERT_NO_FATAL_FAILURE(upload_weight(data, "k_layernorm", knorm));
    projected.upload(host);
    CudaVector<float> qa(probes.size()*4096), ka(C*512), va(C*512), output(probes.size()*4096);
    qa.upload(load("qa", qa.num_elements));
    ka.upload(load("ka", ka.num_elements));
    va.upload(load("va", va.num_elements));
    PagedProbe pages(load("ka", C*512), load("va", C*512));
    const auto cpu_scores = load(native ? "scores_b" : "scores", probes.size()*G);
    auto append = [&](int start, int end) {
        const size_t n = end-start;
        return Indexer{start,int(n),C,{projected.d_ptr+start*640,n*640},{qnorm,128},{knorm,128},
            {queries.d_ptr+start*512,n*512},{keys,G*128},{tail,3*128},
            {scores.d_ptr+start*G,n*G},{ids.d_ptr+start*2051,n*2051}};
    };
    std::vector<int> fresh_ids;
    std::vector<float> fresh_queries, fresh_keys, fresh_tail, fresh_scores;
    if (native) {
        // Fresh full prefill gives a causal reference for every row of ragged replay.
        ASSERT_EQ(launch_indexer(append(0,C),nullptr,true),cudaSuccess);
        ids.download(fresh_ids);
        queries.download(fresh_queries);
        keys.download(fresh_keys);
        tail.download(fresh_tail);
        scores.download(fresh_scores);
        // Poison the control buffers so omissions cannot reuse the reference.
        ASSERT_EQ(cudaMemset(ids.d_ptr,0xff,C*2051*sizeof(int)),cudaSuccess);
        ASSERT_EQ(cudaMemset(queries.d_ptr,0xff,C*512*sizeof(float)),cudaSuccess);
        ASSERT_EQ(cudaMemset(keys.d_ptr,0xff,G*128*sizeof(float)),cudaSuccess);
        ASSERT_EQ(cudaMemset(tail.d_ptr,0xff,3*128*sizeof(float)),cudaSuccess);
        ASSERT_EQ(cudaMemset(scores.d_ptr,0xff,C*G*sizeof(float)),cudaSuccess);
    }
    int matched = 0, compared = 0;
    std::vector<float> visible;
    int start = 0;
    for (size_t i = 0; i < probes.size(); ++i) {
        const int end = probes[i];
        SCOPED_TRACE(end);
        ASSERT_GT(end, start);
        ASSERT_LE(end, C);
        const auto op = append(start,end);
        ASSERT_EQ(launch_indexer(op, nullptr, native), cudaSuccess);
        const int pos = end-1;
        const SelectedAttention attn{pos,1,C,{qa.d_ptr+i*4096,4096},{ka,C*512},{va,C*512},
            {ids.d_ptr+pos*2051,2051},{output.d_ptr+i*4096,4096}};
        if (performance) {
            if (end == C) pages.benchmark(attn, op);
            start = end;
            continue;
        }
        ASSERT_NO_FATAL_FAILURE(pages.verify(attn));
        if (!native) {
            ASSERT_EQ(launch_selected_attention(attn, nullptr), cudaSuccess);
        }
        std::vector<float> raw;
        tail.download(raw);
        for (int j = 0; j < end%4; ++j)
            ASSERT_TRUE(std::equal(raw.begin()+j*128, raw.begin()+(j+1)*128,
                                   host.begin()+(end/4*4+j)*640+512));
        std::array<float,G> row;
        std::array<int,2051> selected;
        ASSERT_EQ(cudaMemcpy(row.data(), scores.d_ptr+pos*G, sizeof(row), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(selected.data(), ids.d_ptr+pos*2051, sizeof(selected), cudaMemcpyDeviceToHost), cudaSuccess);
        std::vector<int> order;
        for (int g = 0; g < G; ++g) {
            if (g < end/4) {
                ASSERT_TRUE(std::isfinite(row[g]));
                order.push_back(g);
                visible.push_back(row[g]);
            } else {
                ASSERT_TRUE(std::isinf(row[g]) && row[g] < 0);
                visible.push_back(0);
            }
        }
        // Verify rank including ties against the device scores, then the
        // physical selection mask independently against the CPU oracle.
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return row[a] > row[b]; });
        for (int j = 0; j < 2048; ++j)
            ASSERT_EQ(selected[j], j/4 < end/4 ? 4*order[j/4]+j%4 : -1);
        for (int j = 0; j < 3; ++j)
            ASSERT_EQ(selected[2048+j], j < end%4 ? end/4*4+j : -1);
        const auto first = expected.begin()+i*2051;
        std::vector<int> reference(first, first+2051);
        // A rank inversion requires overlapping score error intervals.
        // Track the lowest preceding CPU score to catch non-adjacent inversions.
        const float* cpu = cpu_scores.data()+i*G;
        const double bound = 2e-5 * *std::max_element(cpu, cpu+G) + 1e-6;
        double lowest = (std::numeric_limits<double>::max)();
        for (int j = 0; j < (std::min)(512, end/4); ++j) {
            const int g = selected[4*j]/4;
            ++compared;
            matched += selected[4*j] == reference[4*j];
            ASSERT_LT(std::abs(double(row[g])-cpu[g]), bound);
            ASSERT_LT(cpu[g]-lowest, 2*bound) << "CPU rank inversion at group " << g;
            lowest = (std::min)(lowest, double(cpu[g]));
        }
        std::sort(reference.begin(), reference.end());
        std::sort(selected.begin(), selected.end());
        ASSERT_TRUE(std::equal(reference.begin(), reference.end(), selected.begin()));
        start = end;
    }
    if (performance) return;
    std::cout << "CPU/GPU group ranks equal=" << matched << "/" << compared << "\n";
    std::cout << "Exact selection sets, stable ordering and raw tails at " << probes.size() << " probes\n";
    if (native) {
        auto check_replay = [](const auto& device, const auto& fresh) {
            auto replay = fresh;
            device.download(replay);
            ASSERT_EQ(replay.size(),fresh.size());
            ASSERT_EQ(std::memcmp(replay.data(),fresh.data(),fresh.size()*sizeof(fresh[0])),0);
        };
        check_replay(ids,fresh_ids);
        check_replay(queries,fresh_queries);
        check_replay(keys,fresh_keys);
        check_replay(tail,fresh_tail);
        check_replay(scores,fresh_scores);
        check_stage(visible,data,"scores_b");
        return;
    }
    check_device(queries, data, "queries");
    check_device(keys, data, "keys");
    check_stage(visible, data, "scores");
    check_device(output, data, "attended");
}
TEST(Q4Stage, Indexer) {
    ASSERT_NO_FATAL_FAILURE(indexer_case(false,false));
    indexer_case(false,true);
}
TEST(Q4Stage, IndexerPerf) { indexer_case(true,false); }

} // namespace
#endif

#ifdef BLACKWELL_Q4_DRAFTS
#include "q4_decoder_stage.h"
#endif
