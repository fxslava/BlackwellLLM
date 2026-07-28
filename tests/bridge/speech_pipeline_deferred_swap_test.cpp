// =============================================================================
// tests/bridge/speech_pipeline_deferred_swap_test.cpp
//
// Tier-1 regression for the GENERATION-AWARE VAD (Phase 6b, "deferred swap").
//
// The property: a stable silence boundary is a REQUEST to commit, not a command.
// When the engine answers defer_silence_commit() == true the pipeline must
//
//   * NOT marshal commit_and_decode  — the utterance is not finished yet;
//   * NOT leave PREFILL_SPEAKING     — this is the load-bearing half. On the
//     background-listening path, DECODE_TRANSLATING + resumed speech is a
//     barge-in, which issues request_listen_reset() and DISCARDS everything the
//     listening lane buffered. Staying in PREFILL_SPEAKING is what preserves it,
//     and it is the reason the deferral lives here rather than in the engine's
//     do_commit_decode (where the command is only ever dispatched between
//     decodes, i.e. never while a generation is actually in flight);
//   * re-arm the hangover, so the retry costs a full silence window instead of
//     firing again on the very next 10 ms block;
//   * and commit normally the moment the engine stops asking for a deferral.
//
// Drives the REAL SpeechPipelineController (real 10 ms block VAD, real epoch
// bookkeeping) against a recording IEngineControl whose deferral answer is
// settable. The only CUDA touched is the stream ring's pinned allocation, so a
// machine without a CUDA device SKIPs.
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

// Records every marshal; poses as an engine that may or may not want the next
// silence boundary deferred (and that may or may not have a second slot).
class DeferControl : public IEngineControl {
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
    bool defer_silence_commit() const noexcept override {
        ++defer_queries;
        return defer;
    }

    bool can_background = false;
    bool defer = false;                  // "the generating slot is still young"
    mutable int defer_queries = 0;
    int cancels = 0, rewinds = 0, warms = 0, commits = 0, listen_resets = 0;
    uint64_t last_gen = 0;
};

class DeferredSwap : public ::testing::Test {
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

    DeferControl control_;
    std::unique_ptr<BridgeAudioStreamOpaque> stream_;
    EngineHandle engine_ = nullptr;
    SpeechPipelineController* pipe_ = nullptr;
};

// The seam must be inert by default: an engine that never overrides it (the
// plain bridge, every mock, the single-slot build) commits on every boundary
// exactly as before.
TEST_F(DeferredSwap, DefaultEngineNeverDefers) {
    push_ms(0.5f, 50);
    ASSERT_EQ(pipe_->state(), SPEECH_STATE_PREFILL_SPEAKING);
    push_ms(0.0f, 400);   // silence past the hangover

    EXPECT_EQ(control_.commits, 1);
    EXPECT_EQ(pipe_->deferred_commits(), 0u);
    EXPECT_EQ(pipe_->state(), SPEECH_STATE_DECODE_TRANSLATING);
}

// THE FEATURE. The engine asks for a deferral: no commit, and — critically — the
// pipeline stays in PREFILL_SPEAKING so the listening lane keeps its audio.
TEST_F(DeferredSwap, DeferralSuppressesTheCommitAndKeepsAccumulating) {
    control_.defer = true;
    push_ms(0.5f, 50);
    ASSERT_EQ(pipe_->state(), SPEECH_STATE_PREFILL_SPEAKING);

    push_ms(0.0f, 400);   // a pause the engine does not want acted on

    EXPECT_EQ(control_.commits, 0)  << "a deferred boundary must marshal nothing";
    EXPECT_GE(pipe_->deferred_commits(), 1u);
    EXPECT_EQ(pipe_->state(), SPEECH_STATE_PREFILL_SPEAKING)
        << "leaving PREFILL_SPEAKING is what loses the listening lane's audio";
}

// The retry must cost a full hangover, not fire every 10 ms block. The silence
// counter is only otherwise reset by speech — which has not happened — so
// without the explicit re-arm one long pause would query the engine ~30x.
TEST_F(DeferredSwap, DeferralReArmsTheSilenceClock) {
    control_.defer = true;
    push_ms(0.5f, 50);

    push_ms(0.0f, 1000);   // ~3.3 hangovers' worth of continuous silence

    EXPECT_EQ(control_.commits, 0);
    EXPECT_LE(pipe_->deferred_commits(), 4u)
        << "one deferral per hangover, not one per 10 ms block";
    EXPECT_GE(pipe_->deferred_commits(), 2u) << "and the boundary must keep retrying";
}

// The deferral is a delay, not a veto: once the engine stops asking for one (the
// generating turn crossed defer_swap_token_limit, or ended), the very next
// stable boundary commits normally.
TEST_F(DeferredSwap, CommitsOnTheNextBoundaryOnceTheEngineStopsDeferring) {
    control_.defer = true;
    push_ms(0.5f, 50);
    push_ms(0.0f, 400);
    ASSERT_EQ(control_.commits, 0);
    ASSERT_EQ(pipe_->state(), SPEECH_STATE_PREFILL_SPEAKING);

    control_.defer = false;   // "that turn is dragging on now"
    push_ms(0.0f, 400);       // the next stable boundary

    EXPECT_EQ(control_.commits, 1);
    EXPECT_EQ(pipe_->state(), SPEECH_STATE_DECODE_TRANSLATING);
}

// Speech resuming across a deferred pause is a CONTINUATION, not a barge-in: the
// state never left PREFILL_SPEAKING, so on_speech_start early-outs and no listen
// reset is issued. This is the audio-preservation property, stated directly.
TEST_F(DeferredSwap, ResumedSpeechAfterADeferralIsNotABargeIn) {
    control_.can_background = true;
    control_.defer = true;
    pipe_->set_background_listening(true);

    push_ms(0.5f, 50);    // "Hello world"
    push_ms(0.0f, 400);   // breath -> deferred
    ASSERT_EQ(control_.commits, 0);
    const uint64_t gen_before = pipe_->generation_id();

    push_ms(0.5f, 50);    // "...this is a test"

    EXPECT_EQ(control_.listen_resets, 0)
        << "a listen reset here would discard the first half of the sentence";
    EXPECT_EQ(control_.cancels, 1) << "no new barge-in (only the initial onset)";
    EXPECT_EQ(pipe_->generation_id(), gen_before);
    EXPECT_EQ(pipe_->state(), SPEECH_STATE_PREFILL_SPEAKING);

    // And the whole sentence commits as ONE utterance when the engine relents.
    control_.defer = false;
    push_ms(0.0f, 400);
    EXPECT_EQ(control_.commits, 1) << "one utterance, not two halves";
}

// A boundary that could not commit anyway (not PREFILL_SPEAKING) must not even
// ask: the deferral is a policy on a live utterance, not on an idle pipeline.
TEST_F(DeferredSwap, IdlePipelineNeverQueriesTheEngine) {
    control_.defer = true;
    pipe_->on_silence_timeout();   // straight from IDLE

    EXPECT_EQ(control_.defer_queries, 0);
    EXPECT_EQ(control_.commits, 0);
    EXPECT_EQ(pipe_->deferred_commits(), 0u);
}

}  // namespace
