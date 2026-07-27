// =============================================================================
// tests/bridge/speech_pipeline_background_listening_test.cpp
//
// Tier-1 regression for the BARGE-IN POLICY switch (non-preempting ping-pong).
// The classic preempting barge-in is the DEFAULT and must stay bit-for-bit
// intact; background listening is strictly opt-in AND additionally gated on the
// engine actually having a second slot to listen into. The three states that
// matter are therefore:
//
//   toggle OFF                      -> classic: epoch bump + rewind, decode dies
//   toggle ON, engine cannot        -> classic (inert flag; nowhere to put audio)
//   toggle ON, engine can           -> no epoch bump, no rewind, listen-reset
//                                      published, decode survives
//
// Drives the REAL SpeechPipelineController (real state machine, real 10 ms block
// VAD, real epoch bookkeeping) against a recording IEngineControl mock whose
// background-listening capability is settable, so the gating is exercised from
// both sides. The only CUDA touched is the stream ring's pinned allocation
// (AudioRingBuffer uses cudaHostAlloc); a machine without a CUDA device SKIPs.
// =============================================================================
#include "speech_pipeline_controller.hpp"

#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "bridge_internal.hpp"  // IEngineControl, BridgeAudioStreamOpaque, bridge_wrap_engine

namespace {

using blackwell::EngineStatus;
using namespace blackwell::bridge;

// Records every marshal, and can pose as an engine with or without a second
// (ping-pong) slot armed.
class PolicyControl : public IEngineControl {
public:
    size_t audio_ring_capacity_samples() const override { return 16000; }
    bool generation_in_flight() const override { return false; }
    EngineStatus submit_multimodal(AudioRingBuffer&, const char*, TokenSink) override {
        return EngineStatus::Success;
    }
    void cancel_generation(uint64_t gen) noexcept override { ++cancels; last_gen = gen; }
    EngineStatus rewind_kv(AudioStreamHandle, uint32_t, uint64_t) noexcept override {
        ++rewinds;
        return EngineStatus::Success;
    }
    EngineStatus warm_prefill(AudioStreamHandle, uint64_t) noexcept override {
        ++warms;
        return EngineStatus::Success;
    }
    EngineStatus commit_and_decode(AudioStreamHandle, TokenSink, uint64_t) noexcept override {
        ++commits;
        return EngineStatus::Success;
    }

    bool supports_background_listening() const noexcept override { return can_background; }
    void request_listen_reset() noexcept override { ++listen_resets; }

    bool can_background = false;   // "a second KV slot is armed"
    int cancels = 0, rewinds = 0, warms = 0, commits = 0, listen_resets = 0;
    uint64_t last_gen = 0;
};

class BackgroundListening : public ::testing::Test {
protected:
    static constexpr uint32_t kSampleRate = 16000;
    static constexpr uint32_t kHangoverMs = 300;

    void SetUp() override {
        try {
            stream_ = std::make_unique<BridgeAudioStreamOpaque>(/*capacity=*/1u << 15);
        } catch (const std::exception& e) {
            GTEST_SKIP() << "pinned ring unavailable (no CUDA device?): " << e.what();
        }
        engine_ = bridge_wrap_engine(&control_);
        ASSERT_NE(engine_, nullptr);

        SpeechPipelineConfig cfg{};
        cfg.engine = engine_;
        cfg.audio_stream = stream_.get();
        cfg.sample_rate = kSampleRate;
        cfg.vad_threshold_db = -40.0f;
        cfg.vad_release_db = 0.0f;
        cfg.silence_hangover_ms = kHangoverMs;
        cfg.warm_prefill_interval_ms = 0;   // warming off: counts reflect boundaries only
        ASSERT_EQ(SpeechPipelineController::create(cfg, &pipe_), BRIDGE_OK);
    }

    void TearDown() override {
        delete pipe_;
        if (engine_ != nullptr) bridge_release_engine(engine_);
    }

    void push_ms(float amplitude, int ms) {
        std::vector<float> pcm(static_cast<size_t>(ms) * (kSampleRate / 1000), amplitude);
        pipe_->push_pcm(pcm.data(), pcm.size());
    }

    // Speak, fall silent past the hangover: lands in DECODE_TRANSLATING with one
    // committed turn. The state every barge-in test below starts from.
    void reach_decoding() {
        push_ms(0.5f, 50);
        ASSERT_EQ(pipe_->state(), SPEECH_STATE_PREFILL_SPEAKING);
        push_ms(0.0f, 400);
        ASSERT_EQ(pipe_->state(), SPEECH_STATE_DECODE_TRANSLATING);
        ASSERT_EQ(control_.commits, 1);
    }

    PolicyControl control_;
    std::unique_ptr<BridgeAudioStreamOpaque> stream_;
    EngineHandle engine_ = nullptr;
    SpeechPipelineController* pipe_ = nullptr;
};

// The switch must ship OFF.
TEST_F(BackgroundListening, DefaultsToClassicPreemption) {
    EXPECT_FALSE(pipe_->background_listening());
}

// TOGGLE OFF — the classic policy, unchanged: speech mid-translation bumps the
// barge-in epoch (killing the in-flight decode) and marshals the KV rewind.
TEST_F(BackgroundListening, ToggleOffPreemptsTheDecode) {
    reach_decoding();
    const uint64_t gen_before = pipe_->generation_id();
    const int cancels_before = control_.cancels;
    const int rewinds_before = control_.rewinds;

    push_ms(0.5f, 50);   // speech onset mid-translation

    EXPECT_EQ(control_.cancels, cancels_before + 1) << "classic barge-in must cancel";
    EXPECT_EQ(control_.rewinds, rewinds_before + 1) << "classic barge-in must rewind";
    EXPECT_EQ(control_.listen_resets, 0)            << "no listening lane is involved";
    EXPECT_GT(pipe_->generation_id(), gen_before)   << "the epoch must advance";
    EXPECT_EQ(control_.last_gen, pipe_->generation_id());
    EXPECT_EQ(pipe_->state(), SPEECH_STATE_PREFILL_SPEAKING);
}

// TOGGLE ON but the engine has no second slot: the flag is INERT. There would be
// nowhere to put the incoming speech, so preemption remains the only correct
// behaviour and the classic path must run unchanged.
TEST_F(BackgroundListening, ToggleOnIsInertWithoutASecondSlot) {
    control_.can_background = false;
    pipe_->set_background_listening(true);
    reach_decoding();
    const uint64_t gen_before = pipe_->generation_id();

    push_ms(0.5f, 50);

    EXPECT_EQ(control_.cancels, 2) << "must still preempt (one per onset so far)";
    EXPECT_EQ(control_.rewinds, 2);
    EXPECT_EQ(control_.listen_resets, 0);
    EXPECT_GT(pipe_->generation_id(), gen_before);
}

// TOGGLE ON with the slots armed — the feature. Speech mid-translation must NOT
// bump the epoch and must NOT marshal a rewind (either would end the decode, and
// the rewind would additionally be queued behind it and drop this very speech).
// Instead the listening lane is told to discard its pre-onset buffer.
TEST_F(BackgroundListening, ToggleOnLetsTheDecodeFinish) {
    control_.can_background = true;
    pipe_->set_background_listening(true);
    reach_decoding();
    const uint64_t gen_before = pipe_->generation_id();
    const int cancels_before = control_.cancels;
    const int rewinds_before = control_.rewinds;

    push_ms(0.5f, 50);   // speech onset mid-translation

    EXPECT_EQ(control_.cancels, cancels_before) << "the in-flight decode must survive";
    EXPECT_EQ(control_.rewinds, rewinds_before) << "a rewind would drop this speech";
    EXPECT_EQ(control_.listen_resets, 1)        << "the listening lane must be re-armed";
    EXPECT_EQ(pipe_->generation_id(), gen_before)
        << "no new generation: this is a second lane, not a replacement";
    EXPECT_EQ(pipe_->state(), SPEECH_STATE_PREFILL_SPEAKING)
        << "the new utterance is being warmed alongside the live decode";
}

// The second lane still reaches a normal boundary: falling silent past the
// hangover commits it exactly as any other utterance would. This is the "swap
// only on turn completion or silence flush" half of the contract.
TEST_F(BackgroundListening, BackgroundUtteranceCommitsOnTheSilenceFlush) {
    control_.can_background = true;
    pipe_->set_background_listening(true);
    reach_decoding();

    push_ms(0.5f, 50);    // onset during the translation -> second lane opens
    ASSERT_EQ(control_.cancels, 1);
    ASSERT_EQ(pipe_->state(), SPEECH_STATE_PREFILL_SPEAKING);

    push_ms(0.0f, 400);   // silence past the hangover
    EXPECT_EQ(control_.commits, 2) << "the background utterance commits normally";
    EXPECT_EQ(pipe_->state(), SPEECH_STATE_DECODE_TRANSLATING);
}

// Flipping the policy back OFF mid-session restores preemption on the NEXT onset
// (and does not retroactively cancel the live generation).
TEST_F(BackgroundListening, TogglingBackOffRestoresPreemption) {
    control_.can_background = true;
    pipe_->set_background_listening(true);
    reach_decoding();

    push_ms(0.5f, 50);                    // non-preempting onset
    ASSERT_EQ(control_.cancels, 1);
    ASSERT_EQ(control_.listen_resets, 1);
    push_ms(0.0f, 400);                   // commit -> DECODE_TRANSLATING again
    ASSERT_EQ(pipe_->state(), SPEECH_STATE_DECODE_TRANSLATING);

    pipe_->set_background_listening(false);
    const uint64_t gen_before = pipe_->generation_id();

    push_ms(0.5f, 50);                    // onset under the classic policy again
    EXPECT_EQ(control_.cancels, 2)        << "preemption must be back";
    EXPECT_GT(pipe_->generation_id(), gen_before);
    EXPECT_EQ(control_.listen_resets, 1)  << "no further listen resets once OFF";
}

// An onset while merely IDLE (nothing being translated) is not a barge-in at all:
// it takes the classic path even with the toggle on, because there is no decode
// to protect and the utterance belongs in the normal lane.
TEST_F(BackgroundListening, IdleOnsetIsUnaffectedByThePolicy) {
    control_.can_background = true;
    pipe_->set_background_listening(true);

    push_ms(0.5f, 50);   // first speech of the session, from IDLE

    EXPECT_EQ(control_.cancels, 1);
    EXPECT_EQ(control_.rewinds, 1);
    EXPECT_EQ(control_.listen_resets, 0);
    EXPECT_EQ(pipe_->state(), SPEECH_STATE_PREFILL_SPEAKING);
}

}  // namespace
