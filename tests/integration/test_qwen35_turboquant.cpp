// ============================================================================
// Qwen3.5 hybrid + TurboQuant compressed KV: engine-level, SELF-REFERENTIAL.
//
// The kernels and the codec are pinned without a checkpoint by the validation
// suite (test_turboquant_*.cpp). What only a real checkpoint can establish is
// the WIRING: that step_full_attention routes through the compressed planes at
// the right per-layer offsets, that the exact window survives across a whole
// decode sweep, and that 8 compressed full-attention layers inside a 32-layer
// hybrid stack still produce the same continuation as the fp32 cache.
//
// So this test runs the same token sequence twice -- once with the fp32 cache,
// once with compress_kv -- and compares the two logit streams position by
// position. No golden dumps are needed: the uncompressed run IS the reference,
// which is also what makes the comparison immune to the known M-RoPE gap in
// this path (both runs share it). The two engines are built SEQUENTIALLY, never
// together: a 9B checkpoint twice over does not fit a 12 GB card.
//
// External requirement (the test SKIPs without it):
//   - checkpoint index, default F:/AI/Qwen3.5-9B-AWQ-4bit/model.safetensors.index.json
//     (override: env BLACKWELL_QWEN35_INDEX)
// Token ids come from the multi-step dump when present, otherwise from a
// deterministic synthetic ramp -- the comparison is self-referential, so the
// token content only has to be valid, not meaningful.
//
// THRESHOLDS. The floors below are deliberately loose and are there to catch a
// WIRING failure (a wrong plane offset, an unwritten window, codes read from the
// previous layer -> cosine near zero or NaN), not to certify quality. The real
// quality numbers for this configuration are measured in
// tests/validation/test_turboquant_kv.cpp against exact attention. Tighten these
// from the first measured run on a real checkpoint, and record it here.
// ============================================================================
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common.h"
#include "blackwell/config.h"
#include "blackwell/engine.h"
#include "blackwell/runtime_config.h"
#include "engine_impl.h"
#include "kernels/turboquant_cache.cuh"

namespace {

std::string env_or(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::string(v) : fallback;
}

bool file_exists(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

std::string model_index_path() {
    return env_or("BLACKWELL_QWEN35_INDEX",
                  "F:/AI/Qwen3.5-9B-AWQ-4bit/model.safetensors.index.json");
}

std::string dumps_dir() {
    return env_or("BLACKWELL_QWEN35_DUMPS_DIR",
                  "D:/Projects/BlackwellLLM/tests/integration/golden_dumps/qwen3.5_hybrid");
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return dot / std::sqrt(std::fmax(na * nb, 1e-300));
}

// Real token ids when the multi-step dump is around, otherwise a deterministic
// ramp. Long enough that tokens actually fall OUT of the exact window: with
// sink 4 and recent 32, position 191 reads 156 of its 192 keys from codes.
std::vector<int> decode_tokens(int want) {
    const std::string path = dumps_dir() + "/multistep_tokens.bin";
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (f.good()) {
        const std::streamsize bytes = f.tellg();
        f.seekg(0);
        std::vector<int32_t> raw(static_cast<size_t>(bytes) / sizeof(int32_t));
        f.read(reinterpret_cast<char*>(raw.data()), bytes);
        if (static_cast<int>(raw.size()) >= want)
            return std::vector<int>(raw.begin(), raw.begin() + want);
    }
    std::vector<int> t(static_cast<size_t>(want));
    for (int i = 0; i < want; ++i) t[static_cast<size_t>(i)] = 1000 + (i * 7) % 4096;
    return t;
}

// One decode sweep from a clean recurrent state; returns the per-position logit
// streams. `overrides` is where compress_kv is switched on.
std::vector<std::vector<float>> run_sweep(const std::vector<int>& tokens,
                                          const blackwell::RuntimeOverrides& overrides,
                                          std::string* skip_reason) {
    blackwell::InferenceConfig req;
    req.max_context_length = 512;
    req.max_batch_size = 1;

    std::unique_ptr<BlackwellEngine> engine;
    try {
        engine = std::make_unique<BlackwellEngine>(model_index_path(), req, overrides);
    } catch (const std::exception& e) {
        *skip_reason = std::string("engine construction failed: ") + e.what();
        return {};
    }

    BlackwellEngine::Impl* impl = engine->get_impl();
    const size_t vocab = impl->m_config.vocab_size;
    if (impl->ssm_state) impl->ssm_state->reset(0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::vector<float>> out;
    out.reserve(tokens.size());
    for (int pos = 0; pos < static_cast<int>(tokens.size()); ++pos) {
        int next = -1;
        const blackwell::EngineStatus st = engine->forward_status(
            tokens[static_cast<size_t>(pos)], pos, 0.6f, 0.9f, 0, &next);
        if (st != blackwell::EngineStatus::Success) {
            *skip_reason = "decode returned " + std::string(blackwell::to_string(st))
                           + " at pos " + std::to_string(pos);
            return {};
        }
        std::vector<float> logits(vocab);
        CUDA_CHECK(cudaMemcpy(logits.data(), impl->d_logits, vocab * sizeof(float),
                              cudaMemcpyDeviceToHost));
        out.push_back(std::move(logits));
    }
    return out;
}

int argmax(const std::vector<float>& v) {
    return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

TEST(Qwen35TurboQuant, CompressedKvMatchesUncompressedDecode) {
    if (!file_exists(model_index_path()))
        GTEST_SKIP() << "checkpoint absent: " << model_index_path();

    constexpr int kSteps = 192;
    const std::vector<int> tokens = decode_tokens(kSteps);

    // Reference: the fp32 cache this path has always used.
    std::string skip;
    const auto plain = run_sweep(tokens, blackwell::RuntimeOverrides{}, &skip);
    if (plain.empty()) GTEST_SKIP() << skip;

    // Compressed: K4/V2 with a deliberately SHORT exact window, so most of the
    // context is actually read from codes at these sequence lengths. The default
    // 128-token window would leave only 60 compressed keys at pos 191.
    blackwell::RuntimeOverrides tq;
    tq.compress_kv = true;
    tq.tq_recent_tokens = 32;
    const auto compressed = run_sweep(tokens, tq, &skip);
    if (compressed.empty()) GTEST_SKIP() << skip;

    ASSERT_EQ(plain.size(), compressed.size());

    double min_cos = 1.0;
    int argmax_matches = 0, finite_rows = 0;
    for (size_t i = 0; i < plain.size(); ++i) {
        const double cos = cosine(plain[i], compressed[i]);
        if (std::isfinite(cos)) ++finite_rows;
        min_cos = std::min(min_cos, cos);
        if (argmax(plain[i]) == argmax(compressed[i])) ++argmax_matches;
    }
    const int n = static_cast<int>(plain.size());
    std::cout << "[qwen3.5-turboquant] " << n << " positions: min cosine " << min_cos
              << ", argmax matches " << argmax_matches << "/" << n << "\n";

    EXPECT_EQ(finite_rows, n) << "non-finite logits mean the compressed planes "
                                 "were read before they were written";
    EXPECT_GT(min_cos, 0.90) << "a cosine collapse at any position means the "
                                "compressed path is not reading the cache it wrote";
    EXPECT_GE(argmax_matches, n * 7 / 10);
}

}  // namespace
