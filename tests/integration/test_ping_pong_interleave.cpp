// =============================================================================
// Mode 2 interleave — SLOT ISOLATION under concurrent operation (Tier 2, GPU).
//
// The claim Phase 3 rests on is that slot A's generation is unaffected by slot B
// absorbing audio underneath it. Everything else about ping-pong is bookkeeping;
// THIS is the property that, if false, silently corrupts every translation.
//
// The experiment is a controlled A/B on the REAL stack (8B AWQ backbone + real
// Whisper encoder + real Ultravox projector), differing in exactly one variable:
//
//   BASELINE   prefill a fixed prompt into slot A, decode N tokens with an EMPTY
//              audio ring. Mode 1 throughout; the listening lane never runs.
//   INTERLEAVED  identical prompt, identical decode, but the ring is pre-loaded
//              with PCM so that run_listen_lane() -- called by the production
//              decode loop between tokens -- drains it, opens an utterance in
//              slot B and hops real encoder output into slot B's KV zone.
//
// A third run repeats the baseline verbatim as a CONTROL, because this engine is
// not bit-reproducible with itself: the AWQ o_proj / down_proj kernels accumulate
// into the residual stream with atomicAdd (src/kernels/awq_linear.cu), so the
// summation order differs between launches. Bit-exactness on the logits is
// therefore unattainable here for reasons that have nothing to do with ping-pong,
// and the control is what separates "slot B changed something" from "floats".
//
// Then assert:
//   * the generated token id sequence is EXACTLY identical across all three runs
//     (greedy decoding is stable well above the float noise — this is the sharp,
//     unambiguous proof, and the first thing a corrupted zone would break);
//   * slot A's final KV position is identical;
//   * the logits re-derived from slot A's KV zone pick the same argmax and move
//     no further than the control run did — i.e. within the engine's own noise.
// and, so the test cannot pass vacuously:
//   * slot B DID advance in the interleaved run (real work happened), and did NOT
//     in either audio-free run.
//
// Deliberately drives decode_assistant_turn() -- the production loop, with its
// real interleave -- rather than reimplementing it, so the test cannot pass while
// the shipping path is broken.
// =============================================================================
#ifdef BLACKWELL_HAVE_SPEECH_STACK

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include "audio_test_wav.hpp"          // shared asset paths (the FREQ-MAJOR filterbank)
#include "common.h"                    // CUDA_CHECK
#include "blackwell/engine.h"
#include "blackwell/tokenizer.h"
#include "blackwell/runtime_config.h"
#include "bridge_internal.hpp"         // BridgeAudioStreamOpaque (the PCM ring)
#include "real_engine_control.hpp"     // rt::RealEngineControl (white-box base)
#include "whisper_dsp.h"               // whisper::WhisperDSP

namespace {

using blackwell::EngineStatus;
// Asset paths come from the shared header so no test picks the mel filterbank by
// hand: the golden-dump copy is the TRANSPOSE of the layout WhisperDSP indexes,
// with an identical byte count. These tests only assert structural properties on
// synthetic tones, so the transpose never showed here — it silently degraded the
// audio anyway, and WhisperDSP now rejects it outright.
using namespace blackwell_test_audio;

// Per-SLOT context. The slab is kNumPingPongSlots x this, which is what arms
// ping-pong; kept small so the KV stays modest (FP32 KV is ~256 KB/token here).
constexpr int kSlotCtx     = 512;
constexpr int kDecodeSteps = 12;    // enough tokens for a hop to land mid-decode
// Arbitrary fixed id fed to the post-run KV probe (see probe_kv_logits). Any
// valid id works; what matters is that both runs use the SAME one.
constexpr int kProbeToken  = 1000;

constexpr const char* kSystemPrompt =
    "You are a live speech translator. Transcribe the user's speech, then "
    "translate it to English. Answer as: [Speech] ... | [Translation] ...";

// A deterministic, non-degenerate "utterance": two tones plus a little shaped
// noise, so the encoder sees real spectral structure rather than a constant.
// Content is irrelevant to the property under test — only that it is identical
// between runs and rich enough that the mel/encoder path does genuine work.
std::vector<float> synthetic_speech(int ms) {
    std::vector<float> pcm(static_cast<std::size_t>(ms) * (kSampleRate / 1000));
    uint32_t rng = 0x9E3779B9u;
    for (std::size_t i = 0; i < pcm.size(); ++i) {
        const double t = static_cast<double>(i) / kSampleRate;
        rng = rng * 1664525u + 1013904223u;                       // LCG: deterministic
        const double n = (static_cast<double>(rng >> 8) / 8388608.0 - 1.0) * 0.02;
        pcm[i] = static_cast<float>(0.25 * std::sin(2.0 * 3.14159265 * 220.0 * t) +
                                    0.15 * std::sin(2.0 * 3.14159265 * 640.0 * t) + n);
    }
    return pcm;
}

// White-box probe: drives the REAL decode loop and reads back slot state + the
// engine's logits buffer. Same single engine-owning thread as production (this
// test thread IS the engine thread).
class InterleaveProbe : public rt::RealEngineControl {
public:
    using rt::RealEngineControl::RealEngineControl;

    int decode_pos() const { return dec().pos; }
    int listen_pos() const { return lis().pos; }
    int listen_expected_audio_tokens() const { return expected_audio_tokens(lis()); }
    int listen_base() const {
        return lis().history_base_pos.load(std::memory_order_relaxed);
    }
    bool listen_utterance_open() const { return lis().utterance_open; }

    // Prefill a token-id span into the DECODE slot; returns the token sampled
    // after the last id (the first token the decode loop will emit).
    int prefill_into_decode_slot(const std::vector<int>& ids) {
        SlotState& s = dec();
        int next = -1;
        for (const int id : ids) {
            if (s.pos >= max_context_) break;
            if (engine_->forward_status(id, s.pos, 0.0f, 1.0f, s.seq_id, &next) !=
                EngineStatus::Success)
                return -1;
            ++s.pos;
        }
        return next;
    }

    // Run the PRODUCTION decode loop (interleave included) for exactly
    // `max_tokens` greedy tokens, recording every id it produces. `stream` may be
    // null (baseline: no ring, so the listening lane can never find work).
    std::vector<int> run_decode(AudioStreamHandle stream, int first_token,
                                int max_tokens) {
        Command cmd{};
        cmd.type   = CommandType::CommitDecode;
        cmd.gen    = active_generation();
        cmd.stream = stream;
        cmd.sink   = blackwell::bridge::TokenSink{};  // ids come from the token hook
        ids_.clear();
        cap_ = max_tokens;
        run_gen_ = cmd.gen;
        (void)decode_assistant_turn(dec(), cmd, first_token,
                                    std::chrono::steady_clock::now(),
                                    /*temperature=*/0.0f, /*top_p=*/1.0f);
        return ids_;
    }

    // A DIRECT READ-OUT OF SLOT A'S KV ZONE. One extra forward pass of a fixed
    // token at slot A's current position, then a copy of the resulting logits.
    //
    // Why not just snapshot d_logits after the decode: the engine's activation
    // scratch — d_logits included — is SHARED by both lanes, and slot B's
    // injection sweep ends in step_final_ops(), so after an interleaved run
    // d_logits holds the last AUDIO row's logits, not slot A's. That is not
    // corruption (the lanes are strictly sequential and each fully consumes its
    // scratch before yielding), it just makes d_logits the wrong thing to
    // compare. Re-deriving the logits from slot A's KV is both meaningful and
    // strictly stronger: this pass attends over slot A's ENTIRE zone, so any
    // disturbed column anywhere in it changes the result.
    std::vector<float> probe_kv_logits(int probe_token) {
        auto* core = engine_->get_impl();
        const SlotState& s = dec();
        EXPECT_EQ(core->run_token(probe_token, s.pos, s.seq_id), EngineStatus::Success);
        std::vector<float> h(core->m_config.vocab_size);
        CUDA_CHECK(cudaMemcpy(h.data(), core->d_logits, h.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
        return h;
    }

    // Return the decode slot to its own base so the second run starts from an
    // identical state (stateless-turn semantics, without recording a turn).
    void reset_decode_slot() {
        SlotState& s = dec();
        kv_cache_rollback(s, {s.history_base_pos.load(std::memory_order_relaxed),
                              s.verified_prompt_tokens},
                          "interleave A/B: resetting slot A between runs");
    }

protected:
    // The per-token hook the decode loop calls with the RAW id. Recording here
    // (rather than through the text sink) gives the exact id sequence, and lets
    // the run stop at a fixed length: once `cap_` ids are in, bump the barge-in
    // epoch so the loop's own cancelled() check ends it on the next iteration.
    // Deterministic, and it exercises the real cancellation path.
    void log_decode_token(int token_id, double /*dt_ms*/) override {
        if (ids_.empty()) on_first_decode_token();
        if (static_cast<int>(ids_.size()) < cap_) {
            ids_.push_back(token_id);
            if (static_cast<int>(ids_.size()) == cap_) cancel_generation(run_gen_ + 1);
        }
    }

public:
    // ---- commit-path probe (audio-loss test) --------------------------------
    // Run the REAL commit: flush the tail, commit the withheld right edge, frame
    // the turn, swap, decode. The decode is cut to one token by the same
    // cancel-on-cap mechanism, and the audio accounting is snapshotted at the
    // FIRST decode token — after the whole prefill, before finalize_turn resets
    // the slot.
    void commit_now(AudioStreamHandle stream, int decode_tokens) {
        Command cmd{};
        cmd.type   = CommandType::CommitDecode;
        cmd.gen    = active_generation();
        cmd.stream = stream;
        cmd.sink   = blackwell::bridge::TokenSink{};
        ids_.clear();
        cap_ = decode_tokens;
        run_gen_ = cmd.gen;
        snap_audio_rows_ = -1;
        (void)do_commit_decode(cmd);
    }
    // Audio soft-token rows resident in the committed slot when generation began.
    int committed_audio_rows() const { return snap_audio_rows_; }

protected:
    void on_first_decode_token() { snap_audio_rows_ = dec().audio_rows; }

private:
    std::vector<int> ids_;
    int cap_ = 0;
    uint64_t run_gen_ = 0;
    int snap_audio_rows_ = -1;
};

}  // namespace

// The A/B. One engine, two runs from an identical slot-A state.
TEST(PingPongInterleave, ListeningLaneDoesNotDisturbTheGeneratingSlot) {
    const std::string index = awq_index_path();
    const std::string head  = audio_head_dir();
    const std::string mels  = mel_filters_path();
    if (!file_exists(index))
        GTEST_SKIP() << "AWQ backbone absent: " << index << " (set BLACKWELL_AWQ_INDEX)";
    if (!file_exists(head + "/model.safetensors"))
        GTEST_SKIP() << "audio head absent: " << head << " (set BLACKWELL_AUDIO_HEAD)";
    if (!file_exists(mels))
        GTEST_SKIP() << "mel filterbank absent: " << mels << " (set BLACKWELL_ULTRAVOX_DUMPS)";

    // ---- engine sized for TWO zones (this is what arms ping-pong) ------------
    blackwell::InferenceConfig req;
    req.max_context_length =
        static_cast<std::size_t>(kSlotCtx) * rt::kNumPingPongSlots;
    req.audio_streaming.enable = true;
    req.audio_streaming.mode = blackwell::AudioStreamingMode::CenterSlice;

    std::cout << "[interleave] constructing 8B AWQ engine (" << req.max_context_length
              << "-token slab = " << rt::kNumPingPongSlots << " x " << kSlotCtx << ") ...\n";
    BlackwellEngine engine(index, req);
    std::unique_ptr<blackwell::ITokenizer> tok =
        blackwell::TokenizerFactory::create(model_dir_of(index));

    whisper::DspConfig dcfg;
    whisper::WhisperDSP dsp(dcfg, mels);

    InterleaveProbe control(&engine, tok.get(), kSlotCtx);
    control.load_audio_head(head);
    control.set_dsp(&dsp);
    control.set_live_center_slice(true);          // the interleave runs the center path
    ASSERT_EQ(control.prefill_system_prompt(kSystemPrompt) > 0u, true);

    // Ping-pong MUST be armed, or the test would silently prove nothing.
    ASSERT_TRUE(control.ping_pong_active())
        << "ping-pong did not arm; the interleave cannot run and this test is vacuous";
    ASSERT_TRUE(control.supports_background_listening())
        << "listening lane not available (audio head / DSP / center-slice plan)";
    ASSERT_NE(control.decode_slot(), control.listen_slot());

    const std::vector<int> prompt = [&] {
        std::vector<int> t = tok->encode_chat_message(
            blackwell::ChatMessage{"user", "Count from one to twenty in English."});
        const std::vector<int> gen = tok->encode_generation_prompt();
        t.insert(t.end(), gen.begin(), gen.end());
        return t;
    }();

    // =====================================================================
    // RUN 1 — BASELINE: no ring at all, so run_listen_lane can never engage.
    // =====================================================================
    const int a_start_pos = control.decode_pos();
    const int first_a = control.prefill_into_decode_slot(prompt);
    ASSERT_GE(first_a, 0) << "prompt prefill failed";
    const int a_pos_after_prompt = control.decode_pos();

    const std::vector<int> tokens_baseline =
        control.run_decode(/*stream=*/nullptr, first_a, kDecodeSteps);
    const std::vector<float> logits_baseline = control.probe_kv_logits(kProbeToken);
    const int a_pos_baseline = control.decode_pos();
    const int b_pos_baseline = control.listen_pos();

    ASSERT_FALSE(tokens_baseline.empty()) << "baseline produced no tokens";
    EXPECT_EQ(b_pos_baseline, control.listen_base())
        << "baseline must leave slot B untouched at its own base";
    EXPECT_FALSE(control.listen_utterance_open());

    // =====================================================================
    // RUN 2 — CONTROL: the baseline REPEATED, still with no audio.
    //
    // This measures the engine's own run-to-run noise floor, and it is not
    // optional: the AWQ o_proj / down_proj kernels accumulate into the residual
    // stream with atomicAdd (src/kernels/awq_linear.cu), so the summation order
    // varies between launches and NO two forward passes are bit-identical --
    // with or without ping-pong. Comparing the interleaved run against a single
    // baseline would therefore fail for a reason that has nothing to do with
    // slot isolation. Calibrating against this control is what makes the
    // comparison below mean "slot B changed nothing" rather than "floats".
    // =====================================================================
    control.reset_decode_slot();
    ASSERT_EQ(control.decode_pos(), a_start_pos)
        << "slot A must be back to its pre-prompt state before the control run";
    const int first_ctl = control.prefill_into_decode_slot(prompt);
    ASSERT_EQ(first_ctl, first_a);
    const std::vector<int> tokens_control =
        control.run_decode(/*stream=*/nullptr, first_ctl, kDecodeSteps);
    const std::vector<float> logits_control = control.probe_kv_logits(kProbeToken);

    // =====================================================================
    // RUN 3 — INTERLEAVED: identical slot-A state, but slot B is fed audio.
    // =====================================================================
    control.reset_decode_slot();
    ASSERT_EQ(control.decode_pos(), a_start_pos)
        << "slot A must be back to its pre-prompt state before the third run";

    std::unique_ptr<BridgeAudioStreamOpaque> stream;
    try {
        stream = std::make_unique<BridgeAudioStreamOpaque>(
            static_cast<std::size_t>(kSampleRate) * 30);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "pinned audio ring unavailable: " << e.what();
    }

    // Pre-load the ring. This is exactly the production timing: PCM accumulates
    // in the SPSC ring while the engine thread is busy, and the listening lane
    // drains it BETWEEN decode tokens — the test thread cannot inject mid-loop
    // any more than the audio thread can.
    const std::vector<float> pcm = synthetic_speech(/*ms=*/4000);
    ASSERT_TRUE(stream->ring.push_samples(pcm.data(), pcm.size()))
        << "ring too small for " << pcm.size() << " samples";

    const int first_a2 = control.prefill_into_decode_slot(prompt);
    ASSERT_EQ(first_a2, first_a)
        << "the prompt must re-prefill to the same first token (slot A state differs)";
    ASSERT_EQ(control.decode_pos(), a_pos_after_prompt);

    const std::vector<int> tokens_interleaved =
        control.run_decode(stream.get(), first_a2, kDecodeSteps);
    const std::vector<float> logits_interleaved = control.probe_kv_logits(kProbeToken);
    const int a_pos_interleaved = control.decode_pos();
    const int b_pos_interleaved = control.listen_pos();

    // ---- the listening lane really ran (else the comparison is vacuous) ------
    EXPECT_GT(b_pos_interleaved, control.listen_base())
        << "slot B never advanced: no audio was absorbed, so this run did not "
           "actually exercise Mode 2 and proves nothing about isolation";
    EXPECT_TRUE(control.listen_utterance_open())
        << "slot B should hold an open utterance after absorbing audio";
    std::cout << "[interleave] slot B absorbed " << (b_pos_interleaved - control.listen_base())
              << " token(s) of audio while slot A generated "
              << tokens_interleaved.size() << " token(s)\n";

    // ---- ASSERTION 1: the generated sequence is EXACTLY unchanged ------------
    // Greedy decoding is stable under the engine's float noise (the argmax margin
    // dwarfs it), so this one IS exact — and it is the assertion that would fail
    // first and loudest if slot B were writing into slot A's zone.
    ASSERT_EQ(tokens_control, tokens_baseline)
        << "the two audio-free runs disagree: the decode is not reproducible even "
           "without the interleave, so this test cannot attribute anything";
    ASSERT_EQ(tokens_interleaved.size(), tokens_baseline.size())
        << "slot A produced a different number of tokens under interleave";
    for (std::size_t i = 0; i < tokens_baseline.size(); ++i) {
        ASSERT_EQ(tokens_interleaved[i], tokens_baseline[i])
            << "slot A diverged at token " << i << " -- slot B's audio corrupted it";
    }
    EXPECT_EQ(a_pos_interleaved, a_pos_baseline)
        << "slot A's KV position differs between the two runs";

    // ---- ASSERTION 2: the KV read-out moves no more than the noise floor -----
    ASSERT_EQ(logits_interleaved.size(), logits_baseline.size());
    ASSERT_EQ(logits_control.size(), logits_baseline.size());
    const auto max_delta = [](const std::vector<float>& a, const std::vector<float>& b) {
        double m = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
            m = std::max(m, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        return m;
    };
    const auto argmax_of = [](const std::vector<float>& v) {
        return static_cast<std::size_t>(
            std::max_element(v.begin(), v.end()) - v.begin());
    };

    const double noise_floor   = max_delta(logits_control, logits_baseline);
    const double interleave_d  = max_delta(logits_interleaved, logits_baseline);
    std::cout << "[interleave] KV read-out max|delta| vs baseline:  control(no audio) = "
              << noise_floor << "   interleaved = " << interleave_d << "\n";

    EXPECT_EQ(argmax_of(logits_interleaved), argmax_of(logits_baseline))
        << "slot A's KV read-out picks a different top token under interleave";
    EXPECT_EQ(argmax_of(logits_control), argmax_of(logits_baseline));

    // The interleaved run must sit inside the engine's own nondeterminism
    // envelope. The 8x headroom absorbs run-to-run variation in the noise itself
    // while staying orders of magnitude below what a genuinely disturbed KV
    // column would produce (that reorders the argmax outright, which assertion 1
    // and the argmax check above already catch).
    const double allowed = std::max(8.0 * noise_floor, 1e-4);
    EXPECT_LE(interleave_d, allowed)
        << "the logits re-derived from slot A's KV zone moved by " << interleave_d
        << ", well beyond the engine's own noise floor of " << noise_floor
        << " measured on two identical audio-free runs. The two KV zones are NOT "
           "isolated.";
}

// =============================================================================
// NO AUDIO CONTEXT LOST ON THE SWAP.
//
// The handover is only safe if the utterance is COMPLETE in the listening slot's
// KV before the roles trade. Two things previously conspired against that: the
// withheld right-edge tokens (K rows held back during speech) and the utterance
// TAIL, whose partial soft-token the hop driver truncated away — up to 15 mel
// frames, 150 ms, off the end of every utterance, at exactly the moment the slot
// handed over.
//
// The PCM length here is chosen so the tail lands mid-token: 3450 ms at 16 kHz is
// 55200 samples -> predict_num_frames = 345 mel frames, and 345 % 16 = 9. Under
// the old truncation the utterance encoded as floor(345/16) = 21 soft-tokens;
// correct is ceil = 22. One token is 160 ms of the phrase's ending.
// =============================================================================
TEST(PingPongInterleave, CommitFlushesEveryAudioSoftTokenBeforeTheSwap) {
    const std::string index = awq_index_path();
    const std::string head  = audio_head_dir();
    const std::string mels  = mel_filters_path();
    if (!file_exists(index))
        GTEST_SKIP() << "AWQ backbone absent: " << index;
    if (!file_exists(head + "/model.safetensors"))
        GTEST_SKIP() << "audio head absent: " << head;
    if (!file_exists(mels))
        GTEST_SKIP() << "mel filterbank absent: " << mels;

    blackwell::InferenceConfig req;
    req.max_context_length =
        static_cast<std::size_t>(kSlotCtx) * rt::kNumPingPongSlots;
    req.audio_streaming.enable = true;
    req.audio_streaming.mode = blackwell::AudioStreamingMode::CenterSlice;

    BlackwellEngine engine(index, req);
    std::unique_ptr<blackwell::ITokenizer> tok =
        blackwell::TokenizerFactory::create(model_dir_of(index));
    whisper::DspConfig dcfg;
    whisper::WhisperDSP dsp(dcfg, mels);

    InterleaveProbe control(&engine, tok.get(), kSlotCtx);
    control.load_audio_head(head);
    control.set_dsp(&dsp);
    control.set_live_center_slice(true);
    ASSERT_GT(control.prefill_system_prompt(kSystemPrompt), 0u);
    ASSERT_TRUE(control.ping_pong_active());

    std::unique_ptr<BridgeAudioStreamOpaque> stream;
    try {
        stream = std::make_unique<BridgeAudioStreamOpaque>(
            static_cast<std::size_t>(kSampleRate) * 30);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "pinned audio ring unavailable: " << e.what();
    }

    // 3450 ms -> 345 mel frames -> 345 % 16 == 9, i.e. a partial trailing token.
    const std::vector<float> pcm = synthetic_speech(/*ms=*/3450);
    ASSERT_EQ(pcm.size(), 55200u);
    ASSERT_TRUE(stream->ring.push_samples(pcm.data(), pcm.size()));

    const int listen_before = control.listen_slot();
    control.commit_now(stream.get(), /*decode_tokens=*/1);

    // The roles must have traded, and the slot that held the audio must now be
    // the one generating.
    EXPECT_NE(control.listen_slot(), listen_before) << "the commit did not swap";
    EXPECT_EQ(control.decode_slot(), listen_before);

    // 345 frames / 16 per soft-token, rounded UP: the tail token must be encoded,
    // not dropped. 21 here means the old truncation is back.
    constexpr int kExpectedTokens = 22;   // ceil(345 / 16)
    EXPECT_EQ(control.committed_audio_rows(), kExpectedTokens)
        << "the committed slot holds " << control.committed_audio_rows()
        << " audio soft-token(s) but the utterance is worth " << kExpectedTokens
        << ". Audio context was lost before the swap"
        << (control.committed_audio_rows() == kExpectedTokens - 1
                ? " -- exactly one token, i.e. the truncated tail."
                : ".");
}

#endif  // BLACKWELL_HAVE_SPEECH_STACK
