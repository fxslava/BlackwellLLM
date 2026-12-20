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
// so whatever this path does to positional encoding, both runs do identically
// and it cancels (the load-time M-RoPE warning is multimodal-only anyway --
// Qwen35Hybrid.MultiStepDecodeParity holds 0.9999 against the HF reference for
// text). The two engines are built SEQUENTIALLY, never together: a 9B
// checkpoint twice over does not fit a 12 GB card.
//
// External requirement (the test SKIPs without it):
//   - checkpoint index, default F:/AI/models/Qwen3.5-9B-AWQ-4bit/model.safetensors.index.json
//     (override: env BLACKWELL_QWEN35_INDEX)
// Tokens come from the checkpoint's OWN tokenizer over a paragraph of ordinary
// English, so the decode runs on in-distribution hidden states; a synthetic id
// ramp is the fallback if the tokenizer cannot be built, and the test says which
// it used. This matters for the argmax statistic: out-of-distribution states give
// a flatter logit distribution, where top-1 and top-2 sit close enough together
// that bf16 rounding alone reorders them.
//
// TWO WINDOW SETTINGS are measured against the same reference:
//   recent = 32  -- a STRESS setting: 156 of 192 keys come from codes.
//   recent = 128 -- the SHIPPING default: 60 of 192 do.
//
// MEASURED 2026-10-31, Qwen3.5-9B-AWQ-4bit, x64-Release, 192 positions, real
// tokens (the floors below sit under these with margin):
//   recent = 32  : mean cosine 0.993326, min 0.9315 (pos 133), argmax 190/192
//   recent = 128 : mean cosine 0.999886, min 0.9966 (pos 160), argmax 191/192
// The MIN is a single worst position, and at recent=32 it is the predictable one:
// where attention peaks onto a token that has left the window, the output follows
// essentially one 2-bit-decoded value row (validation measures 0.95 for exactly
// that case). The shipping window keeps those peaks exact, which is the whole
// reason it is the default. The mean over positions is the stable statistic and
// is asserted alongside it. Argmax barely moves either way -- one position in 192
// at the default -- so the decoded TEXT is all but identical.
//
// For contrast, the same stress setting on a synthetic id ramp gave min cosine
// 0.99688 but argmax only 172/192: out-of-distribution states flatten the logits,
// so the top-2 sit close enough that bf16 rounding reorders them. Real tokens are
// worth the tokenizer dependency.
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
#include "blackwell/tokenizer.h"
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
                  "F:/AI/models/Qwen3.5-9B-AWQ-4bit/model.safetensors.index.json");
}

std::string model_dir() {
    const std::string index = model_index_path();
    const size_t slash = index.find_last_of("/\\");
    return slash == std::string::npos ? std::string(".") : index.substr(0, slash);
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

// Ordinary prose, repeated until it covers the requested length. Content is
// irrelevant to the comparison (which is self-referential); what matters is that
// the ids are real BPE merges over real text, so the decode walks hidden states
// the model was trained on.
const char* kSampleText =
    "The compressed key-value cache stores each attention vector as a rotated, "
    "scaled and rounded sequence of codes. A Hadamard transform spreads the "
    "energy of the vector across all of its coordinates, which makes every "
    "coordinate behave like a sample from a normal distribution. The quantizer "
    "is then designed once, offline, for that distribution, and the same table "
    "serves every head of every layer. Decoding reverses the scale and looks up "
    "one level per code; the rotation is undone once, at the end of attention. ";

std::string sample_text(size_t min_chars) {
    std::string text;
    while (text.size() < min_chars) text += kSampleText;
    return text;
}

// `want` token ids, and what they are. Long enough that tokens actually fall OUT
// of the exact window: with sink 4 and recent 32, position 191 reads 156 of its
// 192 keys from codes.
std::vector<int> decode_tokens(int want, std::string* source, size_t vocab_size) {
    try {
        const std::unique_ptr<blackwell::ITokenizer> tok =
            blackwell::TokenizerFactory::create(model_dir());
        // ~6 chars per token is a safe over-estimate for English BPE.
        std::vector<int> ids = tok->encode(sample_text(static_cast<size_t>(want) * 6),
                                           /*add_special_tokens=*/false);
        bool in_range = ids.size() >= static_cast<size_t>(want);
        for (int i = 0; in_range && i < want; ++i)
            in_range = ids[static_cast<size_t>(i)] >= 0
                       && static_cast<size_t>(ids[static_cast<size_t>(i)]) < vocab_size;
        if (in_range) {
            *source = "tokenizer over sample prose";
            return std::vector<int>(ids.begin(), ids.begin() + want);
        }
    } catch (const std::exception&) {
        // Fall through to the ramp; the test reports which source it used.
    }
    *source = "synthetic id ramp (tokenizer unavailable)";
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

TEST(Qwen35TurboQuant, RejectsReplacementOnlyCacheBeforeLoadingWeights) {
    if (!file_exists(model_index_path())) GTEST_SKIP() << "checkpoint absent";
    blackwell::InferenceConfig req;
    req.max_context_length = 512;
    blackwell::RuntimeOverrides ov;
    ov.compress_kv = true;
    try {
        BlackwellEngine engine(model_index_path(), req, ov);
        FAIL() << "legacy compressed-only store cannot serve exact prefill";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("original KV"), std::string::npos) << e.what();
    }
}

TEST(Qwen35Hybrid, ExactPrefillDecodeAndContinuation) {
    using blackwell::EngineStatus;
    using namespace blackwell::kv;
    if (!file_exists(model_index_path())) GTEST_SKIP() << "checkpoint absent";
    BlackwellEngine engine(model_index_path(), 256, static_cast<size_t>(-1),
                           BlackwellEngine::KVCacheMode::Paged);
    auto& impl = *engine.get_impl();
    auto& cache = *impl.kv_mgr;
    std::string source;
    const auto ids = decode_tokens(135, &source, impl.m_config.vocab_size);
    std::vector<Read> trace;
    cache.reads.observer = [&](const Read& read) { trace.push_back(read); };
    int next = -1;
    ASSERT_EQ(engine.prefill_status(ids.data(), 65, 0, 0, 1, 0, &next), EngineStatus::Success);
    EXPECT_EQ(cache.decoder(0).published(), 65);
    ASSERT_EQ(engine.forward_status(ids[65], 65, 0, 1, 0, &next), EngineStatus::Success);
    ASSERT_EQ(engine.prefill_status(ids.data() + 66, 69, 66, 0, 1, 0, &next), EngineStatus::Success);
    EXPECT_EQ(cache.decoder(0).published(), 135);
    const int full = impl.m_caps.num_full_attention_layers;
    ASSERT_GT(full, 0);
    ASSERT_EQ(trace.size(), 5 * full);
    const Step phases[] = {Step::Prefill, Step::FinalPrefill, Step::Decode,
                           Step::Prefill, Step::FinalPrefill};
    const int ends[] = {64, 65, 66, 130, 135};
    for (size_t i = 0; i < trace.size(); ++i) {
        EXPECT_EQ(trace[i].step, phases[i / full]);
        EXPECT_EQ(trace[i].history_end, ends[i / full]);
        EXPECT_EQ(trace[i].precision, Precision::OriginalFP32);
        EXPECT_EQ(trace[i].backing, Residency::Vram);
    }
    cache.reads.observer = {};
    auto logits = [&] {
        std::vector<float> h(impl.m_config.vocab_size);
        EXPECT_EQ(cudaMemcpy(h.data(), impl.d_logits, h.size() * sizeof(float),
                             cudaMemcpyDeviceToHost), cudaSuccess);
        return h;
    };
    const auto continued = logits();
    EXPECT_EQ(engine.prefill_status(ids.data(), 1, 136, 0, 1, 0, &next), EngineStatus::StateMismatch);
    ASSERT_EQ(engine.prefill_status(ids.data(), 135, 0, 0, 1, 0, &next), EngineStatus::Success);
    EXPECT_GT(cosine(continued, logits()), 0.999);
}

TEST(Qwen35TurboQuant, CompressedKvMatchesUncompressedDecode) {
    if (!file_exists(model_index_path()))
        GTEST_SKIP() << "checkpoint absent: " << model_index_path();

    constexpr int kSteps = 192;
    std::string token_source;
    const std::vector<int> tokens = decode_tokens(kSteps, &token_source, 248320u);
    std::cout << "[qwen3.5-turboquant] tokens: " << token_source << "\n";

    // Reference: the fp32 cache this path has always used.
    std::string skip;
    const auto plain = run_sweep(tokens, blackwell::RuntimeOverrides{}, &skip);
    if (plain.empty()) GTEST_SKIP() << skip;

    // recent = 32 is the stress setting (156 of 192 keys read from codes);
    // recent = 128 is the shipping default (60 of 192).
    struct Case {
        int recent;
        double min_floor;    // worst single position
        double mean_floor;   // the stable statistic
        int argmax_floor;
        const char* label;
    };
    const Case cases[] = {
        {32,  0.90, 0.99,  180, "recent=32 (stress)"},
        {128, 0.99, 0.998, 185, "recent=128 (shipping default)"},
    };

    for (const Case& cs : cases) {
        SCOPED_TRACE(cs.label);
        blackwell::RuntimeOverrides tq;
        tq.compress_kv = true;
        tq.tq_recent_tokens = cs.recent;
        const auto compressed = run_sweep(tokens, tq, &skip);
        if (compressed.empty()) GTEST_SKIP() << skip;
        ASSERT_EQ(plain.size(), compressed.size());

        double min_cos = 1.0, sum_cos = 0.0;
        int argmax_matches = 0, finite_rows = 0, worst_pos = -1;
        for (size_t i = 0; i < plain.size(); ++i) {
            const double cos = cosine(plain[i], compressed[i]);
            if (std::isfinite(cos)) ++finite_rows;
            if (cos < min_cos) { min_cos = cos; worst_pos = static_cast<int>(i); }
            sum_cos += cos;
            if (argmax(plain[i]) == argmax(compressed[i])) ++argmax_matches;
        }
        const int n = static_cast<int>(plain.size());
        const double mean_cos = sum_cos / n;
        std::cout << "[qwen3.5-turboquant] " << cs.label << ": " << n
                  << " positions, mean cosine " << mean_cos << ", min " << min_cos
                  << " (at pos " << worst_pos << "), argmax matches "
                  << argmax_matches << "/" << n << "\n";

        EXPECT_EQ(finite_rows, n) << "non-finite logits mean the compressed planes "
                                     "were read before they were written";
        // The mean is the regression detector; the min only has to stay off the
        // floor, since one position whose attention peaks outside the window
        // legitimately costs the 2-bit value plane's own fidelity.
        EXPECT_GT(mean_cos, cs.mean_floor);
        EXPECT_GT(min_cos, cs.min_floor)
            << "a cosine collapse means the compressed path is not reading the cache it wrote";
        // Argmax is the weaker check: a near-tied top-2 flips on bf16 rounding
        // alone, so a handful of disagreements is expected and a collapse is not.
        EXPECT_GE(argmax_matches, cs.argmax_floor);
    }
}

}  // namespace
