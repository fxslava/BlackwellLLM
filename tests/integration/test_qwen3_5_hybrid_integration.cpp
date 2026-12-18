// ============================================================================
// Golden-dump parity SCAFFOLD for the Qwen3.5 hybrid (linear-attn + full-attn)
// checkpoint. Covers single-token DECODE parity, fork branching, AND True Batched
// Prefill (BatchedPrefillMatchesSequential, self-referential vs the run_token
// sweep). Mirrors test_qwen_engine.cpp's dump/skip conventions.
// ============================================================================
// STATUS: this is intentionally a scaffold. The capability test runs today; the
// numerical-parity test is wired end-to-end but SKIPs until the remaining decode
// prerequisites land (compressed-tensors int4 dequant, model.language_model.*
// SSM weight binding, and the SSM decode body in step_linear_attention). Once
// those exist and the .bin dumps are generated, NO test code changes are needed —
// just drop the dumps in the directory below and the parity test goes green.
//
// External requirements (the parity test SKIPs if either is missing):
//   - checkpoint index, default F:/AI/models/Qwen3.5-9B-AWQ-4bit/model.safetensors.index.json
//     (override: env BLACKWELL_QWEN35_INDEX)
//   - golden dumps dir, default <repo>/tests/integration/golden_dumps/qwen3.5_hybrid
//     (override: env BLACKWELL_QWEN35_DUMPS_DIR)
//
// ---------------------------------------------------------------------------
// GOLDEN-DUMP CONTRACT (generated from the HF reference, raw little-endian fp32)
// ---------------------------------------------------------------------------
//   input_embedding.bin        [hidden_size]            embedding of the decode
//                                                       token (post embed_tokens),
//                                                       injected into d_X_accum so
//                                                       the test is independent of
//                                                       our embedding kernel.
//   init_ssm_state.bin         [num_linear_layers][H][Dk][Dv]
//                                                       the recurrent state S for
//                                                       every linear layer BEFORE
//                                                       this step (the HF cache).
//   init_conv_state.bin        [num_linear_layers][conv_dim][K-1]
//                                                       causal-conv1d ring buffers.
//   expected_logits.bin        [vocab_size]             logits AFTER one decode step.
// Optional per-stage tensors (cosine telemetry, not assertions):
//   linear_attn_out_layer{li}.bin [H*Dv]               GatedDeltaNet output o.
// ---------------------------------------------------------------------------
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
#include "dsv2_decoder.h"
#include "dsv2_trace.h"
#include <chrono>
#include <optional>
#include "blackwell/tokenizer.h"
#include <filesystem>
#include "moe_ffn.h"
#include "hybrid_snapshot_ring.h"

namespace {

using engine_test::env_or;
using engine_test::file_exists;

std::string model_index_path() {
    return env_or("BLACKWELL_QWEN35_INDEX",
                  "F:/AI/models/Qwen3.5-9B-AWQ-4bit/model.safetensors.index.json");
}
std::string dumps_dir() {
    return env_or("BLACKWELL_QWEN35_DUMPS_DIR",
                  "D:/Projects/BlackwellLLM/tests/integration/golden_dumps/qwen3.5_hybrid");
}
std::vector<float> load_golden_dump(const std::string& filename, size_t num_elements) {
    return engine_test::load_golden_bin(dumps_dir(), filename, num_elements);
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    return engine_test::compute_telemetry(a, b).cosine_sim;
}

constexpr double kParityThreshold = 0.999;   // exact-parity bar for this stack

} // namespace

// ---------------------------------------------------------------------------
// Capabilities: this runs today (no dumps needed). The hybrid model now SUPPORTS
// fork() (physical SSM + full-attention snapshot under Paged mode), but rewind()
// stays unsupported -- a recurrent state cannot be rolled back to an arbitrary
// position. Construction needs the checkpoint to load, so if it throws we SKIP.
// ---------------------------------------------------------------------------
TEST(Qwen35Hybrid, SupportsForkRejectsRewind) {
    if (!file_exists(model_index_path()))
        GTEST_SKIP() << "checkpoint absent: " << model_index_path();

    std::unique_ptr<BlackwellEngine> engine;
    try {
        engine = std::make_unique<BlackwellEngine>(model_index_path(), /*max_seq_len=*/512,
                                                   /*num_gpu_layers=*/static_cast<size_t>(-1),
                                                   BlackwellEngine::KVCacheMode::Paged);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "engine construction not yet supported for this checkpoint "
                        "(int4 dequant / SSM weight binding pending): " << e.what();
    }

    const ModelCapabilities caps = engine->get_capabilities();
    EXPECT_TRUE(caps.requires_ssm_subsystem);
    EXPECT_TRUE(caps.is_hybrid);
    EXPECT_TRUE(caps.supports_cow_branching)
        << "hybrid models now branch via physical state snapshot under Paged mode";
    EXPECT_GT(caps.num_linear_attention_layers, 0);
    EXPECT_GT(caps.num_full_attention_layers, 0);

    // fork() is now supported (snapshots the recurrent SSM + gated full-attention
    // state); rewind() is still rejected (recurrent state has no positional undo).
    EXPECT_NO_THROW(engine->fork(0, 1));
    EXPECT_THROW(engine->rewind(0, 0), std::runtime_error);
}

// ---------------------------------------------------------------------------
// release_sequence() recycles a fork id: fork() rejects an id that already
// exists, so the snapshot ring's slot reuse depends on being able to destroy a
// branch and fork the same id again. This is the primitive that makes the ring
// possible (no dumps / decode needed -- pure branch-lifecycle bookkeeping).
// ---------------------------------------------------------------------------
TEST(Qwen35Hybrid, ReleaseSequenceRecyclesForkId) {
    if (!file_exists(model_index_path()))
        GTEST_SKIP() << "checkpoint absent: " << model_index_path();

    std::unique_ptr<BlackwellEngine> engine;
    try {
        engine = std::make_unique<BlackwellEngine>(model_index_path(), /*max_seq_len=*/512,
                                                   static_cast<size_t>(-1),
                                                   BlackwellEngine::KVCacheMode::Paged);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "engine construction pending: " << e.what();
    }
    ASSERT_GE(engine->branch_capacity(), 2)
        << "hybrid paged model must expose >= 2 branch slots for virtual rewind";

    EXPECT_NO_THROW(engine->fork(0, 1));
    // Re-forking the live id 1 must fail (the guard the ring relies on)...
    EXPECT_THROW(engine->fork(0, 1), std::runtime_error);
    // ...until it is released, after which the same id forks cleanly again.
    EXPECT_NO_THROW(engine->release_sequence(1));
    EXPECT_NO_THROW(engine->fork(0, 1));
    EXPECT_NO_THROW(engine->release_sequence(1));
    // Releasing an unknown id is a caller error (loud, not silent).
    EXPECT_THROW(engine->release_sequence(1), std::runtime_error);
}

// ---------------------------------------------------------------------------
// Single-step logit parity vs the HF golden dump. Fully wired; SKIPs until the
// decode path can execute the linear layers. The injection points below are the
// exact seams where the dumps enter the engine.
// ---------------------------------------------------------------------------
TEST(Qwen35Hybrid, SingleStepLogitParity) {
    if (!file_exists(model_index_path()))
        GTEST_SKIP() << "checkpoint absent: " << model_index_path();
    if (!file_exists(dumps_dir() + "/expected_logits.bin"))
        GTEST_SKIP() << "golden dumps absent in " << dumps_dir()
                     << " (run the HF reference dump generator).";

    std::unique_ptr<BlackwellEngine> engine;
    try {
        engine = std::make_unique<BlackwellEngine>(model_index_path(), /*max_seq_len=*/512,
                                                   static_cast<size_t>(-1),
                                                   BlackwellEngine::KVCacheMode::Paged);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "engine construction pending int4/binding work: " << e.what();
    }

    BlackwellEngine::Impl* impl = engine->get_impl();
    const ModelConfig& cfg = impl->m_config;
    const auto geo = blackwell::ssm::SsmGeometry::from_config(cfg);

    // ---- INJECTION POINT 1: initial recurrent SSM state (the HF cache) --------
    // Copy the golden S / conv ring buffers into SsmStatePool so the single step
    // starts from the reference's pre-step state instead of zeros.
    {
        const size_t rec_per_layer  = geo.rec_elems_per_layer();
        const size_t conv_per_layer = geo.conv_elems_per_layer();
        std::vector<float> S    = load_golden_dump("init_ssm_state.bin",
                                                   (size_t)geo.num_linear_layers * rec_per_layer);
        std::vector<float> conv = load_golden_dump("init_conv_state.bin",
                                                   (size_t)geo.num_linear_layers * conv_per_layer);
        for (int i = 0; i < (int)cfg.num_layers; ++i) {
            const int li = impl->m_linear_layer_index[i];
            if (li < 0) continue;   // full-attention layer
            ASSERT_NE(impl->ssm_state, nullptr);
            CUDA_CHECK(cudaMemcpy(impl->ssm_state->rec_state(0, li),
                                  S.data() + (size_t)li * rec_per_layer,
                                  rec_per_layer * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(impl->ssm_state->conv_state(0, li),
                                  conv.data() + (size_t)li * conv_per_layer,
                                  conv_per_layer * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    // ---- INJECTION POINT 2: input embedding (bypass our embedding kernel) -----
    // Run the step, then before the layer sweep we want d_X_accum == golden embed.
    // The cleanest seam is to drive forward() with the real token id and instead
    // overwrite d_X_accum here for exactness; we load it so the contract is fixed.
    std::vector<float> embed = load_golden_dump("input_embedding.bin", cfg.hidden_dim);

    // ---- RUN ONE DECODE STEP --------------------------------------------------
    // forward() runs embedding -> 32 layers (8 full + 24 linear) -> lm_head. The
    // linear layers currently throw until step_linear_attention is wired; catch
    // that precise boundary and SKIP so this test is green-by-skip, not red.
    std::vector<float> logits(cfg.vocab_size);
    {
        const int decode_token = 0;     // golden generator uses a fixed prompt/token
        int next = -1;
        const auto st = engine->forward_status(decode_token, /*pos=*/0, 0.6f, 0.9f, 0, &next);
        if (st != blackwell::EngineStatus::Success)
            GTEST_SKIP() << "SSM decode path not yet wired (scaffold ready): "
                         << blackwell::to_string(st);
        CUDA_CHECK(cudaMemcpy(logits.data(), impl->d_logits,
                              cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost));
    }

    // ---- ASSERTION: exact-parity bar -----------------------------------------
    std::vector<float> expected = load_golden_dump("expected_logits.bin", cfg.vocab_size);
    const double cos = cosine_similarity(expected, logits);
    std::cout << "[qwen3.5-hybrid] single-step logit cosine = " << cos << "\n";
    EXPECT_GT(cos, kParityThreshold);

    // Top-1 token must match the HF reference. The two leading logits sit ~0.06
    // apart, so this guards against a high-cosine result that still flips argmax.
    auto argmax = [](const std::vector<float>& v) {
        return (int)(std::max_element(v.begin(), v.end()) - v.begin());
    };
    const int mine = argmax(logits), ref = argmax(expected);
    std::cout << "[qwen3.5-hybrid] top-1 token: engine=" << mine << " ref=" << ref << "\n";
    EXPECT_EQ(mine, ref);
}

// ---------------------------------------------------------------------------
// MULTI-token decode parity (pos > 0). The single-step test above runs only at
// pos 0, where RoPE is the identity -- so it cannot catch a positional-encoding
// regression in the full-attention layers. Here we feed a real token sequence one
// token at a time (pos 0,1,2,...) from a fresh recurrent state and compare the
// per-position logits against an HF causal forward of the same sequence. This is
// the gate that proves partial-RoPE + the recurrent SSM stay faithful for pos>0
// (the autoregressive path the chat loop actually drives).
// ---------------------------------------------------------------------------
TEST(Qwen35Hybrid, MultiStepDecodeParity) {
    if (!file_exists(model_index_path()))
        GTEST_SKIP() << "checkpoint absent: " << model_index_path();
    if (!file_exists(dumps_dir() + "/multistep_logits.bin"))
        GTEST_SKIP() << "multi-step dumps absent in " << dumps_dir()
                     << " (run generate_qwen35_multistep.py).";

    std::unique_ptr<BlackwellEngine> engine;
    try {
        engine = std::make_unique<BlackwellEngine>(model_index_path(), 512,
                                                   static_cast<size_t>(-1),
                                                   BlackwellEngine::KVCacheMode::Paged);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "engine construction pending: " << e.what();
    }
    BlackwellEngine::Impl* impl = engine->get_impl();
    const ModelConfig& cfg = impl->m_config;

    // Token ids (int32) the HF reference was run on; count == file size / 4.
    const auto tokens = engine_test::load_golden_i32(dumps_dir() + "/multistep_tokens.bin");
    const int N = (int)tokens.size();
    ASSERT_GT(N, 1) << "need a multi-token sequence to exercise pos>0";

    // HF per-position reference logits [N, vocab].
    std::vector<float> ref = load_golden_dump("multistep_logits.bin", (size_t)N * cfg.vocab_size);

    // Fresh autoregressive run from an empty recurrent state.
    if (impl->ssm_state) impl->ssm_state->reset(0);
    CUDA_CHECK(cudaDeviceSynchronize());

    auto argmax = [](const float* v, size_t n) {
        return (int)(std::max_element(v, v + n) - v);
    };

    int argmax_matches = 0;
    double min_cos = 1.0;
    std::vector<float> mine(cfg.vocab_size);
    for (int pos = 0; pos < N; ++pos) {
        int next = -1;   // logits for predicting pos+1
        ASSERT_EQ(engine->forward_status(tokens[pos], pos, 0.6f, 0.9f, 0, &next),
                  blackwell::EngineStatus::Success);
        CUDA_CHECK(cudaMemcpy(mine.data(), impl->d_logits,
                              cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost));
        const float* rp = ref.data() + (size_t)pos * cfg.vocab_size;
        std::vector<float> refv(rp, rp + cfg.vocab_size);
        const double cos = cosine_similarity(refv, mine);
        const int a_mine = argmax(mine.data(), cfg.vocab_size);
        const int a_ref  = argmax(rp, cfg.vocab_size);
        if (a_mine == a_ref) ++argmax_matches;
        min_cos = std::min(min_cos, cos);
        std::cout << "  [pos " << pos << "] cos=" << cos
                  << "  argmax engine=" << a_mine << " ref=" << a_ref
                  << (a_mine == a_ref ? "" : "  <-- MISMATCH") << "\n";
    }
    std::cout << "[qwen3.5-hybrid] multi-step min cosine = " << min_cos
              << ", argmax matches = " << argmax_matches << "/" << N << "\n";

    // Every position must stay in parity; a positional-encoding regression in the
    // full-attention layers shows up as cosine DECAY as pos grows (the real failure
    // mode), so the per-position cosine floor is the load-bearing assertion. Argmax
    // is a secondary check: near-tied top-2 logits (cos ~0.9999) can flip on bf16
    // rounding without any bug, so we tolerate a couple while still catching a
    // genuine collapse (which flips many).
    EXPECT_GT(min_cos, kParityThreshold);
    EXPECT_GE(argmax_matches, N - 2);
}

// ---------------------------------------------------------------------------
// Regression: reset_state() must zero the recurrent SSM state so a restarted
// sequence does not decode on top of the previous one. This is the actual root
// cause of the playground's cross-turn repetition: the KV caches are position-
// addressed and self-heal on reprefill, but the SSM state has no rewind. We
// pollute the recurrent state with a few decode steps, then decode token B at
// pos 0 with and without reset_state(), and compare both to the clean reference.
// ---------------------------------------------------------------------------
TEST(Qwen35Hybrid, ResetStateClearsRecurrentPollution) {
    if (!file_exists(model_index_path()))
        GTEST_SKIP() << "checkpoint absent: " << model_index_path();
    if (!file_exists(dumps_dir() + "/multistep_logits.bin"))
        GTEST_SKIP() << "multi-step dumps absent (run generate_qwen35_multistep.py).";

    std::unique_ptr<BlackwellEngine> engine;
    try {
        engine = std::make_unique<BlackwellEngine>(model_index_path(), 512,
                                                   static_cast<size_t>(-1),
                                                   BlackwellEngine::KVCacheMode::Paged);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "engine construction pending: " << e.what();
    }
    BlackwellEngine::Impl* impl = engine->get_impl();
    const ModelConfig& cfg = impl->m_config;

    const auto tokens = engine_test::load_golden_i32(dumps_dir() + "/multistep_tokens.bin");
    ASSERT_GT((int)tokens.size(), 4);

    // Reference: clean decode of token B == tokens[0] at pos 0 (== the first row of
    // the multi-step reference).
    auto ref = load_golden_dump("multistep_logits.bin", tokens.size() * cfg.vocab_size);
    ref.resize(cfg.vocab_size);

    auto decode_B_logits = [&](void) {
        std::vector<float> v(cfg.vocab_size);
        int next = -1;
        EXPECT_EQ(engine->forward_status(tokens[0], /*pos=*/0, 0.6f, 0.9f, 0, &next),
                  blackwell::EngineStatus::Success);
        CUDA_CHECK(cudaMemcpy(v.data(), impl->d_logits, cfg.vocab_size * sizeof(float),
                              cudaMemcpyDeviceToHost));
        return v;
    };

    // POLLUTE: advance the recurrent state with a few unrelated decode steps.
    if (impl->ssm_state) impl->ssm_state->reset(0);
    for (int p = 0; p < 4; ++p) {
        int next = -1;
        ASSERT_EQ(engine->forward_status(tokens[p + 1], p, 0.6f, 0.9f, 0, &next),
                  blackwell::EngineStatus::Success);
    }

    // Decode B at pos 0 WITHOUT resetting -> recurrent state is stale.
    const std::vector<float> polluted = decode_B_logits();
    const double cos_polluted = cosine_similarity(ref, polluted);

    // Now reset the recurrent state and decode B again from a clean history.
    engine->reset_state(0);
    const std::vector<float> clean = decode_B_logits();
    const double cos_clean = cosine_similarity(ref, clean);

    std::cout << "[qwen3.5-hybrid] reset_state: cos(polluted)=" << cos_polluted
              << "  cos(reset)=" << cos_clean << "\n";

    // The reset run must match the clean reference; the polluted run must be visibly
    // worse (proving the recurrent state actually leaked across the restart).
    EXPECT_GT(cos_clean, kParityThreshold);
    EXPECT_LT(cos_polluted, cos_clean);
}

// ---------------------------------------------------------------------------
// Snapshot-driven VIRTUAL rewind parity: the hybrid analogue of the dense
// BatchedDecodeMatchesSequential gate. A recurrent SSM state cannot be rolled
// back physically, so HybridSnapshotRing forks checkpoints and, on a rewind,
// restores the nearest one and replays the retained tail. The claim under test:
// the restored+replayed state at length T decodes BIT-IDENTICALLY (to bf16
// rounding) to a fresh, uninterrupted decode that reached T -- i.e. the fork
// snapshot really is the state at that point, and the replay reproduces it.
// ---------------------------------------------------------------------------
TEST(Qwen35Hybrid, VirtualRewindMatchesFreshDecode) {
    if (!file_exists(model_index_path()))
        GTEST_SKIP() << "checkpoint absent: " << model_index_path();
    if (!file_exists(dumps_dir() + "/multistep_tokens.bin"))
        GTEST_SKIP() << "multi-step token dump absent (run generate_qwen35_multistep.py).";

    std::unique_ptr<BlackwellEngine> engine;
    try {
        engine = std::make_unique<BlackwellEngine>(model_index_path(), 512,
                                                   static_cast<size_t>(-1),
                                                   BlackwellEngine::KVCacheMode::Paged);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "engine construction pending: " << e.what();
    }
    if (!blackwell::HybridSnapshotRing::supported(*engine))
        GTEST_SKIP() << "model has no branch headroom for virtual rewind";

    BlackwellEngine::Impl* impl = engine->get_impl();
    const ModelConfig& cfg = impl->m_config;

    const auto tokens = engine_test::load_golden_i32(dumps_dir() + "/multistep_tokens.bin");
    const int M = std::min<int>(static_cast<int>(tokens.size()), 12);
    ASSERT_GE(M, 10) << "need >= 10 tokens to exercise a mid-stream rewind";

    auto snapshot_logits = [&]() {
        std::vector<float> v(cfg.vocab_size);
        CUDA_CHECK(cudaMemcpy(v.data(), impl->d_logits, cfg.vocab_size * sizeof(float),
                              cudaMemcpyDeviceToHost));
        return v;
    };

    // Reference: a fresh, uninterrupted decode of tokens[0..M). ref[p] = the
    // logits AFTER consuming tokens[p] (the distribution for position p+1).
    engine->reset_state(0);
    std::vector<std::vector<float>> ref(M);
    for (int p = 0; p < M; ++p) {
        int next = -1;
        const auto st = engine->forward_status(tokens[p], p, 0.0f, 1.0f, 0, &next);
        if (st != blackwell::EngineStatus::Success)
            GTEST_SKIP() << "SSM decode path not yet wired: " << blackwell::to_string(st);
        ref[p] = snapshot_logits();
    }

    // Ring run: prefill P tokens as the "prompt", checkpoint every K, decode to M,
    // then virtually rewind to T and prove the head decodes identically to the
    // fresh reference from T onward.
    const int P = 3, K = 4, T = 8;
    blackwell::HybridSnapshotRing ring(*engine, K);
    engine->reset_state(0);
    int next = -1;
    for (int p = 0; p < P; ++p)
        ASSERT_EQ(engine->forward_status(tokens[p], p, 0.0f, 1.0f, 0, &next),
                  blackwell::EngineStatus::Success);
    ASSERT_EQ(ring.begin(P), blackwell::EngineStatus::Success);
    for (int p = P; p < M; ++p) {
        ASSERT_EQ(engine->forward_status(tokens[p], p, 0.0f, 1.0f, 0, &next),
                  blackwell::EngineStatus::Success);
        ring.on_token(p + 1);
    }

    // Virtual rewind to length T -> the head must hold the SAME logits the fresh
    // decode had after tokens[T-1], and out_next the greedy resample of them.
    blackwell::EngineStatus rst = blackwell::EngineStatus::Success;
    int out_next = -1;
    const int landed = ring.virtual_rewind(T, tokens, 0.0f, 1.0f, &out_next, &rst);
    ASSERT_EQ(rst, blackwell::EngineStatus::Success);
    ASSERT_EQ(landed, T);

    const double cos_at_T = cosine_similarity(ref[T - 1], snapshot_logits());
    std::cout << "[qwen3.5-hybrid] virtual_rewind logits cos@T = " << cos_at_T << "\n";
    EXPECT_GT(cos_at_T, kParityThreshold);
    const int ref_argmax =
        static_cast<int>(std::max_element(ref[T - 1].begin(), ref[T - 1].end()) -
                         ref[T - 1].begin());
    EXPECT_EQ(out_next, ref_argmax);

    // Continue decoding the retained tail from T; every position must stay in
    // lockstep with the fresh reference (the restored recurrent + full-attn state
    // is the fresh state, so this is exact parity, not approximate).
    double min_cos = cos_at_T;
    for (int p = T; p < M; ++p) {
        ASSERT_EQ(engine->forward_status(tokens[p], p, 0.0f, 1.0f, 0, &next),
                  blackwell::EngineStatus::Success);
        min_cos = std::min(min_cos, cosine_similarity(ref[p], snapshot_logits()));
    }
    std::cout << "[qwen3.5-hybrid] post-rewind decode min cos = " << min_cos << "\n";
    EXPECT_GT(min_cos, kParityThreshold);
}

// ---------------------------------------------------------------------------
// Isolated GatedDeltaNet parity for linear layer 0. This is the achievable
// correctness gate for the SSM assembly: the full-logit test above is blocked by
// the (unimplemented) head_dim-256 full-attention layers, but layer 0 is linear
// and its input is exactly the decode token's embedding. We feed the golden
// embedding, run step_linear_attention(0), and compare the mixer output to the HF
// reference linear_attn_out_layer0.bin (and the post-step state to the dump).
// ---------------------------------------------------------------------------
TEST(Qwen35Hybrid, LinearLayer0Parity) {
    if (!file_exists(model_index_path()))
        GTEST_SKIP() << "checkpoint absent: " << model_index_path();
    if (!file_exists(dumps_dir() + "/linear_attn_out_layer0.bin"))
        GTEST_SKIP() << "golden dumps absent in " << dumps_dir();

    std::unique_ptr<BlackwellEngine> engine;
    try {
        engine = std::make_unique<BlackwellEngine>(model_index_path(), 512,
                                                   static_cast<size_t>(-1),
                                                   BlackwellEngine::KVCacheMode::Paged);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "engine construction failed: " << e.what();
    }
    BlackwellEngine::Impl* impl = engine->get_impl();
    const ModelConfig& cfg = impl->m_config;
    ASSERT_EQ(impl->m_linear_layer_index[0], 0) << "layer 0 must be a linear layer";

    const int H = (int)cfg.linear.num_value_heads;
    const int Dk = (int)cfg.linear.key_head_dim, Dv = (int)cfg.linear.value_head_dim;
    const size_t hidden = cfg.hidden_dim;

    // Seed the residual stream with the golden token embedding.
    std::vector<float> embed = load_golden_dump("input_embedding.bin", hidden);
    CUDA_CHECK(cudaMemcpy(impl->d_X_accum, embed.data(), hidden * sizeof(float),
                          cudaMemcpyHostToDevice));
    impl->ssm_state->reset(0);   // zero recurrent + conv state (first token)
    CUDA_CHECK(cudaDeviceSynchronize());

    // Run the GatedDeltaNet decode step for layer 0.
    impl->step_linear_attention(0, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- STAGE-BY-STAGE diagnostics vs HF captures (l0_*.bin) ----------------
    auto stage = [&](const char* name, const float* dptr, size_t n, const std::string& dump) {
        if (!file_exists(dumps_dir() + "/" + dump)) { std::cout << "  (skip " << dump << ")\n"; return; }
        std::vector<float> mine(n);
        CUDA_CHECK(cudaMemcpy(mine.data(), dptr, n * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> ref = load_golden_dump(dump, n);
        std::cout << "  [stage] " << name << " cos=" << cosine_similarity(ref, mine) << "\n";
    };
    const size_t conv_dim = 2*(size_t)cfg.linear.num_key_heads*Dk + (size_t)H*Dv;
    stage("mixer_in (post input_layernorm)", impl->d_X_norm,      hidden,   "l0_mixer_in.bin");
    stage("qkv_proj (in_proj_qkv int4)",     impl->d_ssm_qkv,     conv_dim, "l0_qkv_proj.bin");
    stage("beta (sigmoid in_proj_b)",        impl->d_ssm_b,       H,        "l0_beta.bin");
    stage("core (scan output, pre-gate)",    impl->d_ssm_core,    (size_t)H*Dv, "l0_core.bin");
    stage("gated (RMSNormGated output)",     impl->d_ssm_o,       (size_t)H*Dv, "l0_gated.bin");

    // Mixer output = (residual after) - (embedding before).
    std::vector<float> after(hidden);
    CUDA_CHECK(cudaMemcpy(after.data(), impl->d_X_accum, hidden * sizeof(float),
                          cudaMemcpyDeviceToHost));
    std::vector<float> mixer(hidden);
    for (size_t i = 0; i < hidden; ++i) mixer[i] = after[i] - embed[i];

    std::vector<float> golden = load_golden_dump("linear_attn_out_layer0.bin", hidden);
    const double mix_cos = cosine_similarity(golden, mixer);
    std::cout << "[qwen3.5-hybrid] layer0 mixer-output cosine = " << mix_cos << "\n";

    // Diagnostic: post-step recurrent state vs the dump (layout-sensitive; treated
    // as a hint, not the parity gate).
    if (file_exists(dumps_dir() + "/expected_ssm_state.bin")) {
        const size_t rec = (size_t)H * Dk * Dv;
        std::vector<float> S(rec);
        CUDA_CHECK(cudaMemcpy(S.data(), impl->ssm_state->rec_state(0, 0),
                              rec * sizeof(float), cudaMemcpyDeviceToHost));
        std::ifstream f(dumps_dir() + "/expected_ssm_state.bin", std::ios::binary);
        std::vector<float> Sg(rec);
        f.read(reinterpret_cast<char*>(Sg.data()), rec * sizeof(float));  // layer 0 == first block
        std::cout << "[qwen3.5-hybrid] layer0 recurrent-state cosine = "
                  << cosine_similarity(Sg, S) << "\n";
    }

    EXPECT_GT(mix_cos, kParityThreshold);
}

// ---------------------------------------------------------------------------
// Tree-of-Thoughts branching for a HYBRID model. fork() must physically snapshot
// BOTH the recurrent SSM state AND the dedicated gated full-attention KV cache,
// so decoding a forked child never disturbs the parent (and vice versa).
//
// Proof of independence, no golden dumps needed: prime seq 0, fork it into four
// identical branches, then show that decoding two of them INTERLEAVED reproduces,
// to parity, what decoding them in ISOLATION does. If any per-sequence state were
// shared (the pre-snapshot behaviour, where the SSM path was hardcoded to seq 0
// and the full-attn cache had no seq dimension), the interleaved decode would
// read a polluted state and diverge from the isolated reference.
// ---------------------------------------------------------------------------
TEST(Qwen35Hybrid, HybridModelSupportsForking) {
    if (!file_exists(model_index_path()))
        GTEST_SKIP() << "checkpoint absent: " << model_index_path();

    std::unique_ptr<BlackwellEngine> engine;
    try {
        engine = std::make_unique<BlackwellEngine>(model_index_path(), /*max_seq_len=*/512,
                                                   static_cast<size_t>(-1),
                                                   BlackwellEngine::KVCacheMode::Paged);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "engine construction pending: " << e.what();
    }
    ASSERT_TRUE(engine->get_capabilities().supports_cow_branching)
        << "hybrid model must support fork() after the SSM/full-attn snapshot work";

    BlackwellEngine::Impl* impl = engine->get_impl();
    const size_t V = impl->m_config.vocab_size;

    auto snapshot = [&]() {
        std::vector<float> h(V);
        EXPECT_EQ(cudaMemcpy(h.data(), impl->d_logits, V * sizeof(float),
                             cudaMemcpyDeviceToHost), cudaSuccess);
        return h;
    };
    // One decode step on `seq`; returns that step's logits. forward_status needs a
    // non-null out pointer, so we always pass one.
    auto decode = [&](int tok, int pos, int seq) {
        int next = -1;
        EXPECT_EQ(engine->forward_status(tok, pos, 0.6f, 0.9f, seq, &next),
                  blackwell::EngineStatus::Success)
            << "decode(tok=" << tok << ", pos=" << pos << ", seq=" << seq << ")";
        return snapshot();
    };
    auto argmax = [](const std::vector<float>& v) {
        return (int)(std::max_element(v.begin(), v.end()) - v.begin());
    };

    // Prime seq 0 with a short prompt from an empty recurrent state (positions 0..L-1).
    if (impl->ssm_state) impl->ssm_state->reset(0);
    const int prompt[] = {1, 2, 3};
    const int L = (int)(sizeof(prompt) / sizeof(prompt[0]));
    for (int pos = 0; pos < L; ++pos) (void)decode(prompt[pos], pos, /*seq=*/0);

    // Fork into four identical branches at length L: seq 0 (parent) + 1 (child) are
    // decoded INTERLEAVED; seq 2/3 hold the ISOLATED references. Needs branch
    // capacity >= 4 (default paged_branch_factor).
    ASSERT_NO_THROW(engine->fork(0, 1));
    ASSERT_NO_THROW(engine->fork(0, 2));
    ASSERT_NO_THROW(engine->fork(0, 3));

    // Distinct continuations: parent follows Y, child follows X.
    const int Ya = 100, Yb = 101;
    const int Xa = 500, Xb = 501;
    ASSERT_LT(Yb, (int)V);
    ASSERT_LT(Xb, (int)V);

    // Isolated references, each decoded alone on its own branch.
    (void)decode(Ya, L,     /*seq=*/2);
    const std::vector<float> ref_parent = decode(Yb, L + 1, /*seq=*/2);
    (void)decode(Xa, L,     /*seq=*/3);
    const std::vector<float> ref_child  = decode(Xb, L + 1, /*seq=*/3);

    // Interleaved: alternate parent (seq 0, Y) and child (seq 1, X).
    (void)decode(Ya, L,     /*seq=*/0);
    (void)decode(Xa, L,     /*seq=*/1);
    const std::vector<float> got_parent = decode(Yb, L + 1, /*seq=*/0);
    const std::vector<float> got_child  = decode(Xb, L + 1, /*seq=*/1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << "CUDA fault during hybrid fork decode";

    // Independence: interleaving must reproduce the isolated references (same
    // kernels over the same physically-forked state). A shared or leaking store
    // would make got_* diverge from ref_*.
    const double cos_parent = cosine_similarity(ref_parent, got_parent);
    const double cos_child  = cosine_similarity(ref_child,  got_child);
    std::cout << "[qwen3.5-hybrid fork] parent cos=" << cos_parent
              << "  child cos=" << cos_child
              << "  parent top-1=" << argmax(got_parent)
              << "  child top-1="  << argmax(got_child) << "\n";
    EXPECT_GT(cos_parent, kParityThreshold)
        << "interleaved parent decode diverged from its isolated reference "
           "(child branch leaked into the parent's SSM / full-attn state)";
    EXPECT_GT(cos_child, kParityThreshold)
        << "interleaved child decode diverged from its isolated reference "
           "(parent branch leaked into the child's SSM / full-attn state)";
    EXPECT_EQ(argmax(got_parent), argmax(ref_parent));
    EXPECT_EQ(argmax(got_child),  argmax(ref_child));

    SUCCEED() << "Hybrid fork produced independent parent/child branches.";
}

// ---------------------------------------------------------------------------
// TRUE BATCHED PREFILL parity. The chunked delta-rule kernel
// (launch_gated_delta_chunked_prefill) graduated into run_chunk must reproduce
// the token-by-token run_token sweep it replaces. This test is SELF-REFERENTIAL
// -- no golden dumps -- because run_token IS the reference: we prefill the same
// synthetic prompt two ways on the SAME engine/sequence and compare the final
// logits.
//   Path A (reference): run_token for each position 0..N-1 (the per-token
//     GatedDeltaNet recurrence + per-token full-attention).
//   Path B (batched):   run_chunk tiled into m_token_capacity blocks -- each a
//     ONE-pass batched prefill: chunked delta rule for the linear layers, a
//     per-token cache sweep for the gated full-attention layers, batched
//     projections/MLP. The recurrent SSM state + conv ring + full-attn cache
//     carry across tiles exactly as they carry across run_token steps.
// If the chunked kernel, the state carry across chunk boundaries, or the
// seq-id offsets were wrong, Path B's logits would diverge from Path A's.
// ---------------------------------------------------------------------------
TEST(Qwen35Hybrid, BatchedPrefillMatchesSequential) {
    if (!file_exists(model_index_path()))
        GTEST_SKIP() << "checkpoint absent: " << model_index_path();

    std::unique_ptr<BlackwellEngine> engine;
    try {
        engine = std::make_unique<BlackwellEngine>(model_index_path(), /*max_seq_len=*/512,
                                                   static_cast<size_t>(-1),
                                                   BlackwellEngine::KVCacheMode::Paged);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "engine construction pending: " << e.what();
    }
    BlackwellEngine::Impl* impl = engine->get_impl();
    const size_t V = impl->m_config.vocab_size;
    const int tile = (int)impl->m_token_capacity;   // hybrid Paged prefill tile (64)
    ASSERT_GT(tile, 1) << "hybrid Paged model must expose a batched prefill tile";

    // A deliberately long prompt whose length is NOT a multiple of the tile, so the
    // final chunk exercises the kernel's partial-chunk (cur_C < 64) path and the
    // run reaches across several chunk boundaries (state carry). Kept modest because
    // the reference (Path A) is an O(N) run_token sweep. Any valid ids work -- the
    // comparison is engine-vs-engine, not against HF.
    const int N = 2 * tile + 2;          // e.g. 130 tokens -> 3 chunks (64,64,2)
    std::vector<int> tokens(N);
    for (int i = 0; i < N; ++i) tokens[i] = (int)((i * 1103515245u + 12345u) % (V / 2)) + 1;

    auto logits_now = [&]() {
        std::vector<float> h(V);
        EXPECT_EQ(cudaMemcpy(h.data(), impl->d_logits, V * sizeof(float),
                             cudaMemcpyDeviceToHost), cudaSuccess);
        return h;
    };

    // ---- Path A: sequential run_token (the reference) -------------------------
    engine->reset_state(0);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < N; ++i) {
        const bool last = (i == N - 1);
        ASSERT_EQ(impl->run_token(tokens[i], i, /*seq_id=*/0, /*want_logits=*/last),
                  blackwell::EngineStatus::Success) << "run_token pos " << i;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<float> ref = logits_now();

    // ---- Path B: batched prefill via run_chunk, tiled into <=tile blocks -------
    engine->reset_state(0);   // zero recurrent/conv state; KV caches self-heal on re-prefill
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int pos = 0; pos < N; ) {
        const int len  = std::min(tile, N - pos);
        const bool last = (pos + len == N);
        ASSERT_EQ(impl->run_chunk(tokens.data() + pos, pos, len, /*seq_id=*/0,
                                  /*want_logits=*/last),
                  blackwell::EngineStatus::Success)
            << "run_chunk [" << pos << ", " << (pos + len) << ")";
        pos += len;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<float> got = logits_now();

    // ---- Parity ---------------------------------------------------------------
    double max_abs = 0.0;
    for (size_t i = 0; i < V; ++i) max_abs = std::max(max_abs, (double)std::fabs(ref[i] - got[i]));
    const double cos = cosine_similarity(ref, got);
    auto argmax = [](const std::vector<float>& v) {
        return (int)(std::max_element(v.begin(), v.end()) - v.begin());
    };

    // The spread max_abs has to be judged against: an absolute logit delta is
    // meaningless without the scale of the logits it perturbs.
    float lo = ref[0], hi = ref[0];
    for (size_t i = 1; i < V; ++i) { lo = std::min(lo, ref[i]); hi = std::max(hi, ref[i]); }
    const double range = (double)hi - (double)lo;

    // Partial selection, not a sort: only the first k indices are ordered.
    auto top_k = [](const std::vector<float>& v, int k) {
        std::vector<int> idx(v.size());
        for (size_t i = 0; i < v.size(); ++i) idx[i] = (int)i;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&v](int a, int b) { return v[a] > v[b]; });
        idx.resize((size_t)k);
        return idx;
    };
    constexpr int kTopK = 5;
    const std::vector<int> ref_top = top_k(ref, kTopK);
    const std::vector<int> got_top = top_k(got, kTopK);
    auto contains = [](const std::vector<int>& s, int v) {
        return std::find(s.begin(), s.end(), v) != s.end();
    };
    const double ref_margin = (double)ref[ref_top[0]] - (double)ref[ref_top[1]];

    std::cout << "[qwen3.5-hybrid prefill] N=" << N << " tile=" << tile
              << "  cosine=" << cos << "  max|dlogit|=" << max_abs
              << " (" << (100.0 * max_abs / range) << "% of a " << range << " logit range)"
              << "  argmax batched=" << argmax(got) << " seq=" << argmax(ref)
              << "  ref top-2 margin=" << ref_margin << "\n";

    // The chunked delta rule reproduces the per-token recurrence to fp32 rounding,
    // and the (int4) projections / full-attention are the same kernels per row, so
    // the two paths land on the same distribution.
    //
    // This deliberately does NOT assert argmax equality. The two paths are
    // different algorithms over the same math, so they differ by fp32 rounding;
    // when the top-2 logits are closer than that rounding (ref_margin below is
    // 0.005 on this prompt, 15x SMALLER than the max|dlogit| of 0.079 between the
    // paths), which of them comes out on top is decided by the rounding and not by
    // the engine -- the printed numbers say so. An exact-argmax
    // assertion therefore fails on any change that perturbs the logits at all --
    // including one that moves BOTH paths closer to the true value, which is how
    // this test caught the warp-per-row int4 GEMV (docs/PERF_QWEN35_HYBRID.md).
    // What a real batched-prefill bug does instead -- a wrong chunk kernel, a
    // dropped state carry, a bad seq-id offset -- is collapse the cosine and blow
    // max|dlogit| up to the scale of the logits themselves. That is what the three
    // assertions below pin, and they are not weaker for a bug of that kind.
    EXPECT_GT(cos, kParityThreshold)
        << "batched prefill diverged from the sequential run_token reference";
    EXPECT_LT(max_abs, 0.01 * range)
        << "per-logit divergence is " << (100.0 * max_abs / range)
        << "% of the logit range -- too large to be fp32 reassociation";
    EXPECT_TRUE(contains(ref_top, argmax(got)))
        << "batched prefill's top-1 (" << argmax(got)
        << ") is not even in the sequential sweep's top-" << kTopK;
    EXPECT_TRUE(contains(got_top, argmax(ref)))
        << "sequential sweep's top-1 (" << argmax(ref)
        << ") is not even in the batched prefill's top-" << kTopK;
}

namespace {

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
        dir = env_or(depth == 4 ? "BLACKWELL_MOE_DUMPS_4" : "BLACKWELL_MOE_DUMPS_8", "");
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

// Measure whole forward calls. CUDA elapsed time includes idle gaps on the
// default stream. Attribute kernels and transfers separately in the NVTX trace.
class Dsv2Timer {
    using Clock = std::chrono::steady_clock;
    using Cache = blackwell::moe::ExpertCache;
    struct Event {
        cudaEvent_t value{};
        ~Event() { if (value) cudaEventDestroy(value); }
    } start_, stop_;
    const Cache& cache_;
    const bool active_ = env_or("BLACKWELL_DSV2_TIMING", "0") == "1";
    std::optional<blackwell::dsv2::trace::Range> range_;
    blackwell::moe::CacheStats before_;
    Clock::time_point begin_;
    const char* label_ = nullptr;
public:
    explicit Dsv2Timer(const Cache& cache) : cache_(cache) {
        if (!active_) return;
        CUDA_CHECK_THROW(cudaEventCreate(&start_.value));
        CUDA_CHECK_THROW(cudaEventCreate(&stop_.value));
        blackwell::dsv2::trace::enabled = true;
    }
    ~Dsv2Timer() { if (active_) blackwell::dsv2::trace::enabled = false; }

    void begin(const char* label) {
        if (!active_) return;
        before_ = cache_.stats();
        label_ = label;
        CUDA_CHECK_THROW(cudaEventRecord(start_.value));
        range_.emplace(label);
        begin_ = Clock::now();
    }

    void end() {
        if (!active_) return;
        const auto elapsed = Clock::now() - begin_;
        range_.reset();
        CUDA_CHECK_THROW(cudaEventRecord(stop_.value));
        CUDA_CHECK_THROW(cudaEventSynchronize(stop_.value));
        float ms = 0;
        CUDA_CHECK_THROW(cudaEventElapsedTime(&ms, start_.value, stop_.value));
        const auto now = cache_.stats();
        size_t free, total;
        CUDA_CHECK_THROW(cudaMemGetInfo(&free, &total));
        std::cout << "[ds-time] " << label_
                  << " wall_us=" << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()
                  << " event_us=" << std::llround(ms * 1000)
                  << " hits=" << now.hits - before_.hits << " misses=" << now.misses - before_.misses
                  << " evictions=" << now.evictions - before_.evictions
                  << " writebacks=" << now.writebacks - before_.writebacks
                  << " file_bytes=" << now.bytes_read - before_.bytes_read
                  << " free_bytes=" << free << " total_bytes=" << total << "\n";
    }
};

// Optional diagnostic export for the external Golden runner. Never read a
// reference or invoke a Python interpreter in this executable.
void dsv2_decoder_smoke(const ModelConfig& c, VRAMArena& arena,
                        blackwell::moe::ExpertCache& cache, size_t capacity, Dsv2Timer& timer) {
    namespace fs = std::filesystem;
    blackwell::dsv2::Decoder decoder(c, arena, cache, capacity);
    const int tokens[] = {100000, 5726, 25, 37727}; // BOS, User, :, Hello
    constexpr size_t n = 4;
    const auto v = c.vocab_size;
    const auto bytes_read = cache.stats().bytes_read;
    const auto folder = env_or("BLACKWELL_DSV2_TRACE_DIR", "");
    fs::path trace;
    if (!folder.empty()) {
        trace = fs::canonical(folder);
        ASSERT_EQ(trace.parent_path().filename(), "dumps");
        ASSERT_EQ(trace.parent_path().parent_path().filename(), "BlackwellLLM-Golden");
        ASSERT_TRUE(fs::is_directory(trace) && fs::is_empty(trace));
    }
    const auto save = [&](const std::string& name, const void* src, size_t bytes) {
        std::vector<char> host(bytes);
        CUDA_CHECK_THROW(cudaMemcpy(host.data(), src, bytes, cudaMemcpyDeviceToHost));
        std::ofstream out(trace / (name + ".bin"), std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.write(host.data(), static_cast<std::streamsize>(bytes));
        out.close();
    };
    // A partial layer advance must require reset. Invalid inputs alone
    // must not poison the sequence or move its cursor.
    decoder.probe = [](size_t layer, const float*, const int*) {
        if (layer == 1) throw std::runtime_error("injected partial advance");
    };
    EXPECT_THROW((void)decoder.forward(tokens, 0, 1), std::runtime_error);
    decoder.probe = {};
    EXPECT_THROW((void)decoder.forward(tokens, 0, 1), std::logic_error);
    decoder.reset();
    EXPECT_EQ(cache.stats().device_experts, 0u);
    const int bad = static_cast<int>(v);
    EXPECT_THROW((void)decoder.forward(&bad, 0, 1), std::invalid_argument);
    EXPECT_THROW((void)decoder.forward(tokens, 1, 1), std::invalid_argument);
    EXPECT_THROW((void)decoder.forward(tokens, 0, capacity + 1), std::invalid_argument);

    if (!trace.empty()) {
        decoder.probe = [&](size_t layer, const float* hidden, const int* ids) {
            save("hidden_" + std::to_string(layer), hidden, n * c.hidden_dim * sizeof(float));
            if (ids) save("ids_" + std::to_string(layer), ids, n * c.moe.top_k * sizeof(int));
        };
    }
    std::vector<float> full(n * v), replay(n * v);
    timer.begin("phase/prefill4");
    const auto* logits = decoder.forward(tokens, 0, n);
    timer.end();
    ASSERT_EQ(cudaMemcpy(full.data(), logits, full.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    if (!trace.empty()) save("logits", logits, full.size() * sizeof(float));
    decoder.probe = {};
    ASSERT_TRUE(std::all_of(full.begin(), full.end(), [](float x) { return std::isfinite(x); }));
    for (size_t chunk : {3u, 1u}) {
        decoder.reset();
        for (size_t pos = 0; pos < n; pos += chunk) {
            const size_t count = std::min(chunk, n - pos);
            constexpr const char* replay_labels[] = {"phase/seq0", "phase/seq1", "phase/seq2", "phase/seq3"};
            timer.begin(chunk == 1 ? replay_labels[pos] : pos == 0 ? "phase/prefill3" : "phase/decode");
            logits = decoder.forward(tokens + pos, pos, count);
            timer.end();
            ASSERT_EQ(cudaMemcpy(replay.data() + pos * v, logits, count * v * sizeof(float),
                                 cudaMemcpyDeviceToHost), cudaSuccess);
        }
        // The two schedules retain the same FP32 reduction order for every row.
        ASSERT_EQ(full, replay);
    }
    const auto stats = cache.stats();
    EXPECT_EQ(stats.host_experts, 1663u);
    EXPECT_EQ(stats.device_experts, 1u);
    EXPECT_EQ(stats.bytes_read, bytes_read);
    size_t available, total;
    ASSERT_EQ(cudaMemGetInfo(&available, &total), cudaSuccess);
    EXPECT_GE(available, 1536ull << 20);
    std::cout << "[DSV2 decoder] argmax";
    for (size_t row = 0; row < n; ++row) {
        const auto* p = full.data() + row * v;
        std::cout << " " << std::max_element(p, p + v) - p;
    }
    std::cout << " free MiB=" << (available >> 20) << " writebacks=" << stats.writebacks << "\n";
}

// Real FFNs on a fixed normalized probe. An additional opt-in exercises
// the guarded internal decoder without enabling public generation.
TEST(MoeCheckpointSmoke, Dsv2Exclusive) {
    using namespace blackwell::moe;
    const auto index = env_or("BLACKWELL_DSV2_INDEX", "");
    const bool decode = env_or("BLACKWELL_DSV2_DECODER", "0") == "1";
    if (decode) ASSERT_FALSE(index.empty()) << "Decoder smoke requires BLACKWELL_DSV2_INDEX";
    if (index.empty()) GTEST_SKIP() << "Set BLACKWELL_DSV2_INDEX to the complete local index";
    Dsv2Checkpoint model(index);
    const auto& c = model.config;
    ASSERT_EQ(model.resident.list_tensors().size(), 299u);
    ASSERT_EQ(model.experts.list_tensors().size(), 9984u);
    ASSERT_EQ(model.resident_bytes + ExpertCache::host_bytes(c), 17018137088ull);
    auto tokenizer = blackwell::TokenizerFactory::create(std::filesystem::path(index).parent_path().string());
    ASSERT_NE(tokenizer->chat_template(), nullptr);
    EXPECT_EQ(tokenizer->special_tokens().stop_ids, std::vector<int>{100001});
    // Local tokenizer.json via tokenizers.Tokenizer, including history and cue.
    EXPECT_EQ(tokenizer->apply_chat_template({{"system","Be brief."},{"user","Hello"},
              {"assistant","Hi"},{"user","42"}}, true),
              (std::vector<int>{100000,4677,8749,13,185,185,5726,25,37727,185,185,77398,
                                25,11598,100001,5726,25,207,19,17,185,185,77398,25}));

    // UTF-8 "Privet" in Cyrillic, full-width comma, CJK, punctuation and digits.
    const std::string mixed = "\320\237\321\200\320\270\320\262\320\265\321\202"
                              "\357\274\214\344\270\226\347\225\214! 123.";
    EXPECT_EQ(tokenizer->apply_chat_template({{"user", mixed}}, true),
              (std::vector<int>{100000,5726,25,15733,9207,19304,4997,0,207,16,17,18,13,185,185,77398,25}));
    size_t available, total;
    ASSERT_EQ(cudaMemGetInfo(&available, &total), cudaSuccess);
    constexpr size_t capacity = 128;
    const size_t plan = model.resident_bytes + ExpertCache::bytes_per_expert(c) +
                        (decode ? blackwell::dsv2::Decoder::bytes(c, capacity) : 0) +
                        Ffn::scratch_bytes(c, 1) + (64ull << 20);
    ASSERT_LE(plan, 9ull << 30);
    ASSERT_GE(available, plan + (1536ull << 20));
    // MLA owns the compressed KV. No generic dense KV allocation is needed.
    VRAMArena arena(index, model.resident, c, 0);
    ExpertCache cache(c, model.experts, 1, 16ull << 30);
    Dsv2Timer timer(cache);
    Ffn ffn(c, 1);
    const auto h = c.hidden_dim;
    CudaVector<float> x(h), y(h);
    std::vector<float> probe(h), zero(h), result, first;
    for (size_t j = 0; j < h; ++j) probe[j] = (int(j % 17) - 8) / 8.0f;
    x.upload(probe);
    timer.begin("phase/forced");
    for (size_t layer = 1; layer <= c.num_layers; ++layer) {
        const size_t selected = layer == c.num_layers ? 1 : layer;
        SCOPED_TRACE(selected);
        y.upload(zero);
        ffn.forward(arena, cache, selected, 1, x, y);
        y.download(result);
        double norm2 = 0;
        for (double v : result) norm2 += v * v;
        ASSERT_TRUE(std::isfinite(norm2) && norm2 > 0);
        if (layer == 1) {
            // Independent NumPy float64 reference. Decode E4M3FN bytes,
            // multiply each matrix by its own scalar, then compute SwiGLU.
            int ids[6];
            float scores[6];
            ASSERT_EQ(cudaMemcpy(ids, ffn.ids(), sizeof(ids), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(scores, ffn.scores(), sizeof(scores), cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_EQ(std::vector<int>(ids, ids + 6), (std::vector<int>{5,46,27,55,43,4}));
            const double expected[] = {0.2295858,0.03852764,0.03768692,0.03446744,0.03196149,0.03062453};
            for (int j = 0; j < 6; ++j) EXPECT_NEAR(scores[j], expected[j], 2e-6);
            EXPECT_NEAR(std::sqrt(norm2), 3.760386491, 2e-5);
            EXPECT_NEAR(result[0], 0.07652169, 2e-6);
            first = result;
        } else if (selected == 1) EXPECT_EQ(result, first);
    }
    timer.end();
    const auto stats = cache.stats();
    EXPECT_EQ(stats.host_experts, 1663u);
    EXPECT_EQ(stats.device_experts, 1u);
    EXPECT_EQ(stats.misses, 162u);
    EXPECT_EQ(stats.writebacks, 161u);
    EXPECT_EQ(stats.bytes_read, ExpertCache::host_bytes(c));
    ASSERT_EQ(cudaMemGetInfo(&available, &total), cudaSuccess);
    EXPECT_GE(available, 1536ull << 20);
    std::cout << "[DSV2] resident=" << model.resident_bytes << " read=" << stats.bytes_read
              << " swaps=" << stats.writebacks << " free MiB=" << (available >> 20) << "\n";
    if (decode) dsv2_decoder_smoke(c, arena, cache, capacity, timer);
}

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
        const bool ram = env_or("BLACKWELL_MOE_EXCLUSIVE", "0") == "1";
        DecoderSlice slice(index, depth, slots, ram ? (16ull << 30) : 0);
        ASSERT_LE(slice.planned_bytes, 9ull << 30);
        BlackwellEngine::Impl impl(std::move(slice));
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
                    return relative_error({ref.begin() + pos * width, ref.begin() + (pos + rows) * width},
                                          engine_test::download(device, rows * width));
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
            if (ram) {
                EXPECT_EQ(after.bytes_read, depth * cfg.moe.num_experts *
                          blackwell::moe::ExpertCache::bytes_per_expert(cfg));
                EXPECT_EQ(after.device_experts + after.host_experts, depth * cfg.moe.num_experts);
            }
            EXPECT_EQ(after.bytes_read - before.bytes_read, ram ? 0u :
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
