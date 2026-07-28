// =============================================================================
// ULTRAVOX TRANSCRIPTION BASELINE (Tier 2, GPU + real 8B AWQ + real audio head).
//
// The floor every audio test above it stands on: CAN this stack transcribe this
// clip AT ALL? Nothing about ping-pong, streaming or slot boundaries means
// anything until that is pinned, and while it was not, a boundary test could
// only report "the transcript is wrong" without being able to say why.
//
// It exists because of a real and expensive failure: the transcripts came back
// fluent, confident and completely unrelated to the audio ("I'm ready.", "I'm
// not sure what you're talking about.") — with the correct model pair loaded and
// every soft-token count exact. The cause was the MEL FILTERBANK LAYOUT. Two
// copies of mel_filters.bin live in this repo:
//
//   audio_sandbox/data/mel_filters.bin              [201,128] freq-major  CORRECT
//   tests/.../golden_dumps/ultravox/mel_filters.bin [128,201] mel-major   the
//                                                   transpose, for the Python
//                                                   golden comparisons
//
// They have IDENTICAL byte counts (201*128 == 128*201), so WhisperDSP's size
// check passed and it happily indexed a transposed matrix. WhisperDSP now
// rejects the transpose outright (see validate_mel_layout) — this suite is what
// keeps that honest end to end.
//
// The two tests are deliberately ordered, cheapest question first:
//   1. WHOLE FILE   — the clip in one run, no splits.
//   2. HALVES       — each half of the 3.3 s pause, transcribed INDEPENDENTLY
//                     (separate engine turns, no ping-pong, no swap).
// Only if both pass does a boundary failure in test_ping_pong_hardcoded_vad.cpp
// implicate the boundary.
//
// The clip is the repo's own reference utterance (LibriSpeech dummy[0]); its
// transcript is recorded in golden_dumps/ultravox/meta.json, not guessed:
//   "MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES
//    AND WE ARE GLAD TO WELCOME HIS GOSPEL"
// =============================================================================
#ifdef BLACKWELL_HAVE_SPEECH_STACK

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "blackwell/engine.h"
#include "blackwell/tokenizer.h"
#include "blackwell/runtime_config.h"
#include "audio_test_wav.hpp"          // load_wav_mono16k, words_of, has_word, paths
#include "real_engine_control.hpp"     // rt::RealEngineControl (white-box base)
#include "whisper_dsp.h"               // whisper::WhisperDSP

namespace {

using namespace blackwell_test_audio;

constexpr int kSlotCtx = 512;
constexpr int kMaxNewTokens = 64;

constexpr const char* kSystemPrompt =
    "You are a live speech transcriber. Write down exactly what the user says.";

// Drives the WHOLE-UTTERANCE path (stage_logmel -> encoder -> projector ->
// prefill_ultravox_turn -> greedy decode) — the same one the app's --wav mode
// runs. No streaming, no slots, no commit machinery: the shortest path from PCM
// to text, so a failure here can only be the audio frontend or the prompt.
class TranscribeProbe : public rt::RealEngineControl {
public:
    using rt::RealEngineControl::RealEngineControl;

    // PCM -> 30 s log-mel -> audio soft-tokens -> assistant reply.
    std::string transcribe_pcm(const std::vector<float>& pcm, int max_new_tokens) {
        const float* d_mel = stage_logmel(pcm);
        const std::string out = transcribe(d_mel, max_new_tokens);
        // Stateless flush, so consecutive calls in one test are independent.
        finalize_turn(std::string(), /*completed=*/false);
        return out;
    }
};

class TranscriptionBaseline : public ::testing::Test {
protected:
    void SetUp() override {
        if (!file_exists(awq_index_path()))
            GTEST_SKIP() << "AWQ backbone absent: " << awq_index_path()
                         << " (set BLACKWELL_AWQ_INDEX)";
        if (!file_exists(audio_head_dir() + "/model.safetensors"))
            GTEST_SKIP() << "audio head absent: " << audio_head_dir()
                         << " (set BLACKWELL_AUDIO_HEAD)";
        if (!file_exists(mel_filters_path()))
            GTEST_SKIP() << "freq-major mel filterbank absent: " << mel_filters_path();

        pcm_ = load_wav_mono16k(reference_wav_path());
        if (pcm_.empty())
            GTEST_SKIP() << "reference clip missing/unreadable: " << reference_wav_path();
        ASSERT_EQ(pcm_.size(), kClipSamples) << "the reference clip changed";

        blackwell::InferenceConfig req;
        req.max_context_length =
            static_cast<std::size_t>(kSlotCtx) * rt::kNumPingPongSlots;
        engine_ = std::make_unique<BlackwellEngine>(awq_index_path(), req);
        tok_ = blackwell::TokenizerFactory::create(model_dir_of(awq_index_path()));
        // Throws if the filterbank is the transposed dump — the whole point.
        dsp_ = std::make_unique<whisper::WhisperDSP>(whisper::DspConfig{},
                                                     mel_filters_path());

        control_ = std::make_unique<TranscribeProbe>(engine_.get(), tok_.get(), kSlotCtx);
        control_->load_audio_head(audio_head_dir());
        control_->set_dsp(dsp_.get());
        // Transcribe only, English: one output tag, so the reply IS the
        // transcript and the word checks below mean what they say.
        control_->set_tasks(/*transcribe=*/true, /*translate=*/false);
        control_->set_languages(rt::language_index_or_auto("English"),
                                rt::language_index_or_auto("English"));
        ASSERT_GT(control_->prefill_system_prompt(kSystemPrompt), 0u);
    }

    std::vector<float> pcm_;
    std::unique_ptr<BlackwellEngine> engine_;
    std::unique_ptr<blackwell::ITokenizer> tok_;
    std::unique_ptr<whisper::WhisperDSP> dsp_;
    std::unique_ptr<TranscribeProbe> control_;
};

// STEP 1. The whole clip, one run, no splits.
TEST_F(TranscriptionBaseline, WholeFileTranscribesCorrectly) {
    const std::string text = control_->transcribe_pcm(pcm_, kMaxNewTokens);
    std::cout << "[baseline] whole file: " << text << "\n";

    ASSERT_FALSE(text.empty()) << "the whole clip decoded no text at all";
    // The clip's distinctive content words. Not an exact-string match: casing,
    // punctuation and "Mr."/"Mister" are the model's business — the CONTENT is
    // what a broken frontend destroys, and it destroys ALL of it at once.
    EXPECT_TRUE(has_word(text, "quilter"))
        << "the transcript does not contain the clip's subject: " << text;
    EXPECT_TRUE(has_word(text, "apostle"))
        << "the transcript is missing the first half's content: " << text;
    EXPECT_TRUE(has_word(text, "gospel"))
        << "the transcript is missing the second half's content: " << text;
}

// STEP 2. Each half on its own, as its OWN utterance — no ping-pong, no swap,
// no shared state. If a half cannot be transcribed in isolation, no boundary
// test can hold it against the boundary.
TEST_F(TranscriptionBaseline, IndependentHalvesTranscribeCorrectly) {
    const std::vector<float> first(pcm_.begin(),
                                   pcm_.begin() + static_cast<std::ptrdiff_t>(kSplitSample));
    const std::vector<float> second(pcm_.begin() + static_cast<std::ptrdiff_t>(kSplitSample),
                                    pcm_.end());
    ASSERT_EQ(first.size(), kSplitSample);
    ASSERT_EQ(second.size(), kClipSamples - kSplitSample);

    const std::string a = control_->transcribe_pcm(first, kMaxNewTokens);
    std::cout << "[baseline] first half  (0 -> 3.30 s): " << a << "\n";
    const std::string b = control_->transcribe_pcm(second, kMaxNewTokens);
    std::cout << "[baseline] second half (3.30 s -> end): " << b << "\n";

    ASSERT_FALSE(a.empty()) << "the first half decoded no text";
    ASSERT_FALSE(b.empty()) << "the second half decoded no text";

    // "MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES"
    EXPECT_TRUE(has_word(a, "quilter")) << "first half lost its subject: " << a;
    EXPECT_TRUE(has_word(a, "apostle") || has_word(a, "classes"))
        << "first half lost its content: " << a;
    EXPECT_FALSE(has_word(a, "gospel"))
        << "first half contains audio it was never given: " << a;

    // "AND WE ARE GLAD TO WELCOME HIS GOSPEL"
    EXPECT_TRUE(has_word(b, "gospel") || has_word(b, "welcome"))
        << "second half lost its content: " << b;
    EXPECT_FALSE(has_word(b, "quilter"))
        << "second half contains audio it was never given: " << b;
}

}  // namespace

#endif  // BLACKWELL_HAVE_SPEECH_STACK
