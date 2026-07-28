// =============================================================================
// HARDCODED-VAD PING-PONG BOUNDARY TEST (Tier 2, GPU + real 8B AWQ + real
// Whisper encoder + real Ultravox projector).
//
// THE QUESTION: when one continuous sentence is split across the two ping-pong
// slots at a pause, does the boundary lose or duplicate anything?
//
// Live VAD cannot answer that — its trigger point moves, so a bad boundary and a
// badly-placed boundary are indistinguishable. Here the trigger is a CONSTANT:
// one continuous clip is fed to the pipeline and the commit is forced at an
// explicitly hardcoded sample offset, simulating a perfectly timed pause. The
// two halves then differ in exactly one thing — which slot they landed in.
//
// THE CLIP is the repo's own reference utterance (LibriSpeech dummy[0], the same
// audio the Ultravox golden dumps were generated from), so the expected text is
// recorded, not guessed — see golden_dumps/ultravox/meta.json:
//
//   "MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES
//    AND WE ARE GLAD TO WELCOME HIS GOSPEL"
//
// THE SPLIT POINT, 52800 samples == 3.300 s, was chosen from the clip's own
// energy profile: 3.24-3.32 s is the only true silence valley in the interior
// (-62 dB, i.e. the room-tone floor, against ~-20 dB of speech), and it is the
// pause between "...MIDDLE CLASSES" and "AND WE ARE...". A perfectly timed
// pause, exactly between words, as required — and it is deliberately a literal
// constant rather than a search, so a regression cannot move the goalposts.
//
// WHY THAT OFFSET IS ALSO ARITHMETICALLY PERFECT (this is the sharp assertion):
// the DSP emits one mel frame per 160 samples and the encoder one soft-token per
// 16 mel frames, so
//
//   whole clip 93680 samples -> 585 mel frames -> ceil(585/16) = 37 soft-tokens
//   half A     52800 samples -> 330 mel frames -> ceil(330/16) = 21 soft-tokens
//   half B     40880 samples -> 255 mel frames -> ceil(255/16) = 16 soft-tokens
//                                                   21 + 16    = 37
//
// The halves partition the clip's soft-token budget EXACTLY. So "no audio lost
// and none duplicated at the boundary" is not a judgement call about transcript
// text: it is 21 + 16 == 37, checked against each slot's own KV accounting. A
// dropped tail shows up as 20, a re-fed overlap as 17, and either breaks the sum.
//
// The transcript assertions sit ON TOP of that as the end-to-end statement: each
// half's reply must carry its own half's content words and NOT the other's.
// =============================================================================
#ifdef BLACKWELL_HAVE_SPEECH_STACK

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "audio_test_wav.hpp"          // paths, load_wav_mono16k, split geometry, has_word
#include "blackwell/engine.h"
#include "blackwell/tokenizer.h"
#include "blackwell/runtime_config.h"
#include "bridge_internal.hpp"         // BridgeAudioStreamOpaque (the PCM ring)
#include "real_engine_control.hpp"     // rt::RealEngineControl (white-box base)
#include "whisper_dsp.h"               // whisper::WhisperDSP

namespace {

using blackwell::EngineStatus;
using namespace blackwell_test_audio;

constexpr int kFeedChunkMs = 320;      // warm-prefill cadence while "speaking"

// Per-SLOT context. The slab is kNumPingPongSlots x this (that is what arms
// ping-pong); ample for a system prefix + ~40 template tokens + 37 audio rows +
// a short reply, and small enough to keep the FP32 KV modest.
constexpr int kSlotCtx = 512;

constexpr const char* kSystemPrompt =
    "You are a live speech transcriber. Write down exactly what the user says.";

// What one committed turn produced, snapshotted at the FIRST decode token —
// after the whole prefill (so the audio accounting is final) and before
// finalize_turn resets the slot.
struct TurnCapture {
    std::string reply;
    int         slot          = -1;   // the slot that held the audio and now generates
    int         audio_rows    = 0;    // soft-tokens injected into it this utterance
    int         expected_rows = 0;    // what its buffered PCM is worth
    std::size_t carry_samples = 0;    // leading PCM carried from the previous utterance
    int         pos           = 0;
};

// Drives the REAL commit path (do_commit_decode -> commit_center_decode: tail
// flush, right-edge commit, carry capture, turn framing, swap, decode) with the
// VAD boundary supplied by the test instead of by a threshold detector. This
// test thread IS the engine thread (single-thread doctrine).
class HardcodedVadProbe : public rt::RealEngineControl {
public:
    using rt::RealEngineControl::RealEngineControl;

    int decode_slot_id() const { return dec().seq_id; }
    int listen_slot_id() const { return lis().seq_id; }
    int listen_pos() const { return lis().pos; }
    int listen_base() const {
        return lis().history_base_pos.load(std::memory_order_relaxed);
    }

    // "The user is speaking": push `count` samples from `pcm[from]` into the ring
    // in realtime-sized chunks, running a warm prefill after each — the same
    // speculative hop cadence the live pipeline drives from its VAD blocks.
    void speak(AudioStreamHandle stream, const std::vector<float>& pcm,
               std::size_t from, std::size_t count) {
        const std::size_t chunk =
            static_cast<std::size_t>(kFeedChunkMs) * (kSampleRate / 1000);
        for (std::size_t off = 0; off < count; off += chunk) {
            const std::size_t n = std::min(chunk, count - off);
            ASSERT_TRUE(stream->ring.push_samples(pcm.data() + from + off, n))
                << "audio ring overflow at offset " << (from + off);
            Command cmd{};
            cmd.type   = CommandType::WarmPrefill;
            cmd.gen    = active_generation();
            cmd.stream = stream;
            (void)do_warm_prefill(cmd);
        }
    }

    // "The user paused HERE": the hardcoded VAD trigger. Runs the production
    // commit and decodes the turn to its natural end (EOT / the turn cap).
    TurnCapture commit(AudioStreamHandle stream) {
        Command cmd{};
        cmd.type   = CommandType::CommitDecode;
        cmd.gen    = active_generation();
        cmd.stream = stream;
        cmd.sink   = blackwell::bridge::TokenSink{&HardcodedVadProbe::sink, this};
        cap_ = TurnCapture{};
        first_seen_ = false;
        (void)do_commit_decode(cmd);
        return cap_;
    }

protected:
    // The one hook called per produced token: the first firing is the moment the
    // prefill is complete and nothing has been reset yet.
    void log_decode_token(int token_id, double dt_ms) override {
        if (!first_seen_) {
            first_seen_ = true;
            const SlotState& s = dec();
            cap_.slot          = s.seq_id;
            cap_.audio_rows    = s.audio_rows;
            cap_.expected_rows = expected_audio_tokens(s);
            cap_.carry_samples = s.carry_samples;
            cap_.pos           = s.pos;
        }
        rt::RealEngineControl::log_decode_token(token_id, dt_ms);
    }

private:
    static void sink(void* user, const char* utf8, int32_t, int32_t is_final,
                     BridgeStatus) {
        if (is_final != 0 || utf8 == nullptr) return;
        static_cast<HardcodedVadProbe*>(user)->cap_.reply += utf8;
    }

    TurnCapture cap_;
    bool first_seen_ = false;
};

// Everything the two scenarios share: assets, engine, tokenizer, DSP, control.
// Held by value in the fixture so each TEST_F gets a pristine engine.
class HardcodedVad : public ::testing::Test {
protected:
    void SetUp() override {
        const std::string index = awq_index_path();
        const std::string head  = audio_head_dir();
        const std::string mels  = mel_filters_path();   // freq-major; see audio_test_wav.hpp
        const std::string wav   = reference_wav_path();
        if (!file_exists(index))
            GTEST_SKIP() << "AWQ backbone absent: " << index << " (set BLACKWELL_AWQ_INDEX)";
        if (!file_exists(head + "/model.safetensors"))
            GTEST_SKIP() << "audio head absent: " << head << " (set BLACKWELL_AUDIO_HEAD)";
        if (!file_exists(mels))
            GTEST_SKIP() << "freq-major mel filterbank absent: " << mels;

        pcm_ = load_wav_mono16k(wav);
        if (pcm_.empty())
            GTEST_SKIP() << "reference clip missing/unreadable: " << wav
                         << " (regenerate with scripts/generate_ultravox_audio_dumps.py)";
        // The split offset and the token arithmetic above are properties of THIS
        // clip. A different one invalidates both, so say so rather than drift.
        ASSERT_EQ(pcm_.size(), kClipSamples)
            << "the reference clip changed (" << pcm_.size() << " samples, expected "
            << kClipSamples << "): re-derive kSplitSample from its energy profile "
            << "and the kExpectTokens* arithmetic with it";

        blackwell::InferenceConfig req;
        req.max_context_length =
            static_cast<std::size_t>(kSlotCtx) * rt::kNumPingPongSlots;
        req.audio_streaming.enable = true;
        req.audio_streaming.mode = blackwell::AudioStreamingMode::CenterSlice;

        std::cout << "[hardcoded-vad] constructing 8B AWQ engine ("
                  << req.max_context_length << "-token slab = "
                  << rt::kNumPingPongSlots << " x " << kSlotCtx << ") ...\n";
        engine_ = std::make_unique<BlackwellEngine>(index, req);
        tok_ = blackwell::TokenizerFactory::create(model_dir_of(index));
        dsp_ = std::make_unique<whisper::WhisperDSP>(whisper::DspConfig{}, mels);

        control_ = std::make_unique<HardcodedVadProbe>(engine_.get(), tok_.get(), kSlotCtx);
        control_->load_audio_head(head);
        control_->set_dsp(dsp_.get());
        control_->set_live_center_slice(true);
        // Transcribe only, source forced to English: one output tag, so the
        // reply IS the transcript and the word assertions below mean what they
        // say (a translation would legitimately contain neither half's words).
        control_->set_tasks(/*transcribe=*/true, /*translate=*/false);
        control_->set_languages(rt::language_index_or_auto("English"),
                                rt::language_index_or_auto("English"));
        ASSERT_GT(control_->prefill_system_prompt(kSystemPrompt), 0u);
        ASSERT_TRUE(control_->ping_pong_active())
            << "ping-pong did not arm; this test would prove nothing about a swap";

        try {
            stream_ = std::make_unique<BridgeAudioStreamOpaque>(
                static_cast<std::size_t>(kSampleRate) * 30);
        } catch (const std::exception& e) {
            GTEST_SKIP() << "pinned audio ring unavailable: " << e.what();
        }
    }

    std::vector<float> pcm_;
    std::unique_ptr<BlackwellEngine> engine_;
    std::unique_ptr<blackwell::ITokenizer> tok_;
    std::unique_ptr<whisper::WhisperDSP> dsp_;
    std::unique_ptr<HardcodedVadProbe> control_;
    std::unique_ptr<BridgeAudioStreamOpaque> stream_;
};

// =============================================================================
// THE BOUNDARY. One sentence, one forced pause, two slots — and nothing may fall
// through the gap or be counted twice. Carry-over is OFF here so the two halves
// are strictly disjoint audio: this is the clean partition proof.
// =============================================================================
TEST_F(HardcodedVad, HalvesSplitCleanlyAcrossTheSlotsWithNoLossOrDuplication) {
    control_->set_swap_carry_ms(0);   // measure the boundary, not the overlap

    const int slot_a = control_->listen_slot_id();

    // ---- first half: "...MIDDLE CLASSES", pause forced at 3.300 s -----------
    control_->speak(stream_.get(), pcm_, 0, kSplitSample);
    const TurnCapture a = control_->commit(stream_.get());

    ASSERT_GE(a.slot, 0) << "the first half produced no decode token at all";
    EXPECT_EQ(a.slot, slot_a) << "the audio must be decoded from the slot it streamed into";
    EXPECT_NE(control_->listen_slot_id(), slot_a) << "the commit did not hand the mic over";

    EXPECT_EQ(a.expected_rows, kExpectTokensA)
        << "the split offset no longer yields " << kExpectTokensA << " soft-tokens";
    EXPECT_EQ(a.audio_rows, kExpectTokensA)
        << "slot " << a.slot << " holds " << a.audio_rows << " audio soft-token(s) but "
        << "the first half is worth " << kExpectTokensA
        << " — audio was lost before the swap";
    EXPECT_EQ(a.carry_samples, 0u) << "carry-over is disabled for this scenario";

    // ---- second half: "AND WE ARE GLAD..." into the OTHER slot --------------
    const int slot_b = control_->listen_slot_id();
    control_->speak(stream_.get(), pcm_, kSplitSample, kClipSamples - kSplitSample);
    const TurnCapture b = control_->commit(stream_.get());

    ASSERT_GE(b.slot, 0) << "the second half produced no decode token at all";
    EXPECT_EQ(b.slot, slot_b);
    EXPECT_NE(b.slot, a.slot) << "both halves decoded from the same slot: no ping-pong";

    EXPECT_EQ(b.expected_rows, kExpectTokensB);
    EXPECT_EQ(b.audio_rows, kExpectTokensB)
        << "slot " << b.slot << " holds " << b.audio_rows << " audio soft-token(s) but "
        << "the second half is worth " << kExpectTokensB;

    // THE PARTITION. Anything dropped at the boundary makes this sum short;
    // anything re-fed makes it long. Neither is possible if the halves are exact.
    EXPECT_EQ(a.audio_rows + b.audio_rows, kExpectTokensWhole)
        << "the two slots together do not account for the clip exactly once";

    // ---- and the end-to-end statement: the right words in the right slot ----
    std::cout << "[hardcoded-vad] slot " << a.slot << " (first half): " << a.reply << "\n"
              << "[hardcoded-vad] slot " << b.slot << " (second half): " << b.reply << "\n";
    ASSERT_FALSE(a.reply.empty()) << "the first half decoded no text";
    ASSERT_FALSE(b.reply.empty()) << "the second half decoded no text";

    // "MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES" — the proper noun
    // belongs to the first half and to nothing else in the clip.
    EXPECT_TRUE(has_word(a.reply, "quilter"))
        << "the first half lost its own content: " << a.reply;
    EXPECT_FALSE(has_word(a.reply, "gospel"))
        << "the first half contains the SECOND half's audio: " << a.reply;

    // "AND WE ARE GLAD TO WELCOME HIS GOSPEL".
    EXPECT_TRUE(has_word(b.reply, "gospel") || has_word(b.reply, "welcome"))
        << "the second half lost its own content: " << b.reply;
    EXPECT_FALSE(has_word(b.reply, "quilter"))
        << "the second half repeats the FIRST half — the swap duplicated audio: "
        << b.reply;
}

// =============================================================================
// THE CARRY-OVER (Phase 6a), as RAW PCM. Same forced boundary, but the slot
// taking the microphone is seeded with the last 640 ms of the utterance that
// just committed, so its encoder's first window spans [carried | new] and builds
// the boundary rows with the receptive field they are supposed to have.
//
// Carrying SAMPLES is the whole design. A soft token is the encoder's view of a
// slice GIVEN ITS WINDOW — Conv1D receptive fields plus full self-attention —
// so re-injecting rows computed in the old utterance's window beside rows
// computed in the new one splices two acoustic contexts together, precisely
// where the model is being asked to recover the hardest word. The carried audio
// is re-encoded WITH the new speech instead, which is why the numbers below are
// the ones for a 3.195 s buffer and not "16 + 4".
// =============================================================================
TEST_F(HardcodedVad, SwapCarriesRawPcmSoTheEncoderRebuildsTheBoundary) {
    constexpr int kCarryMs = 640;
    constexpr std::size_t kCarrySamples =
        static_cast<std::size_t>(kCarryMs) * (kSampleRate / 1000);   // 10240
    // The seeded buffer is carry + half B = 10240 + 40880 = 51120 samples
    // -> 51120/160 = 319 mel frames -> ceil(319/16) = 20 soft-tokens. NOT
    // kExpectTokensB + 4: the overlap is re-encoded as part of one signal, so
    // the boundary rows are new rows, not appended old ones.
    constexpr int kExpectTokensBWithCarry = 20;
    control_->set_swap_carry_ms(kCarryMs);

    control_->speak(stream_.get(), pcm_, 0, kSplitSample);
    const TurnCapture a = control_->commit(stream_.get());
    ASSERT_GE(a.slot, 0);
    EXPECT_EQ(a.carry_samples, 0u)
        << "the FIRST utterance of a session has nothing to carry";
    EXPECT_EQ(a.audio_rows, kExpectTokensA);

    control_->speak(stream_.get(), pcm_, kSplitSample, kClipSamples - kSplitSample);
    const TurnCapture b = control_->commit(stream_.get());
    ASSERT_GE(b.slot, 0);
    EXPECT_NE(b.slot, a.slot);

    EXPECT_EQ(b.carry_samples, kCarrySamples)
        << "the incoming slot started cold: no acoustic context was carried across";
    EXPECT_EQ(b.expected_rows, kExpectTokensBWithCarry)
        << "the carried PCM is not being encoded together with the new speech";
    // Nothing lost: the whole seeded buffer, overlap included, reached the KV.
    EXPECT_EQ(b.audio_rows, b.expected_rows)
        << "slot " << b.slot << " holds " << b.audio_rows << " of "
        << b.expected_rows << " soft-token(s) — audio was lost before the swap";

    std::cout << "[hardcoded-vad] slot " << b.slot << " (second half, +" << kCarryMs
              << " ms carried PCM): " << b.reply << "\n";
    ASSERT_FALSE(b.reply.empty()) << "the carried audio broke the turn's decode";
    // The second half must still be the second half. The carried 640 ms are the
    // end of "...middle classes", so an echo of that is legitimate — running
    // back as far as the subject is not.
    EXPECT_TRUE(has_word(b.reply, "gospel") || has_word(b.reply, "welcome"))
        << "the carry-over displaced the second half's own content: " << b.reply;
    EXPECT_FALSE(has_word(b.reply, "quilter"))
        << "the carry-over reached far enough back to repeat the first half: "
        << b.reply;
}

// The deferral must never be able to wedge the pipeline: with nothing generating
// there is no turn to protect, so a silence boundary has to be allowed through.
// (The policy's own state machine is covered CPU-side in
// tests/bridge/speech_pipeline_deferred_swap_test.cpp; this pins the REAL
// control's answer against real ping-pong state.)
TEST_F(HardcodedVad, DeferralNeverBlocksAnIdleEngine) {
    control_->set_defer_swap_token_limit(30);
    EXPECT_FALSE(control_->defer_silence_commit())
        << "deferring with no generation in flight would stall the utterance forever";

    control_->set_defer_swap_token_limit(0);
    EXPECT_FALSE(control_->defer_silence_commit()) << "0 must disable the deferral";
}

}  // namespace

#endif  // BLACKWELL_HAVE_SPEECH_STACK
