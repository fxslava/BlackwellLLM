#pragma once
// -----------------------------------------------------------------------------
// translator/real_engine_control.hpp — the PRODUCTION engine-assembly seam for
// audio_translator. Replaces MockEngineControl: it drives a REAL BlackwellEngine
// (8B AWQ backbone) through the same EngineControlBridge control plane (SPSC
// command ring + barge-in epoch + wait/pump), so every commit runs a real GPU
// decode and streams real detokenized tokens to the GUI.
//
// THREADING (single-thread engine doctrine, CLAUDE.md)
//   Every method here runs on the SINGLE engine-owning thread: prefill_system_
//   prompt() during setup, and the do_* overrides while draining the ring under
//   wait_and_pump(). The audio/VAD thread only ever calls the wait-free producer
//   edge (cancel_generation / rewind_kv / warm_prefill / commit_and_decode) on
//   the base class — it never reaches into here and never touches CUDA.
//
// THE AUDIO PATH (fully wired, two live modes)
//   The full multimodal path is  live PCM -> Whisper log-mel (whisper_dsp) ->
//   Whisper ENCODER (audio_tower) -> Ultravox projector -> prefill-from-embeddings
//   -> decode. The engine's public API + decode loop stay untouched (hard rule);
//   all embedding injection goes through the white-box step_* sweep.
//   * WHOLE-UTTERANCE: do_commit_decode drains the ring at the VAD boundary and
//     runs the proven --wav transcribe path (commit_audio_decode).
//   * CENTER-SLICE STREAMING (plan.mode == CenterSlice): do_warm_prefill drains
//     the ring DURING speech, recomputes the utterance log-mel, and appends only
//     the stable center soft-tokens per sliding-window hop (append-only, pos
//     monotone) — so the encoder work is off the TTFT critical path. The VAD
//     pause (commit_center_decode) flushes the tail, commits the withheld
//     right-edge tokens (zero encoder work — persisted by the last hop), closes
//     the turn frame and decodes; a SHORT-pause barge-in resumes the SAME
//     utterance via a pointer-only rollback to the pause checkpoint (see
//     do_rewind + is_continuation).
//
// TWO SAFETY RAILS (both learned from live testing)
//   * BARGE-IN ROUTING IS TIME-BASED. A decode can hold the pipeline in
//     DECODE_TRANSLATING for a minute, so "speech arrived while decoding" says
//     nothing about intent. is_continuation() measures the SILENCE since the
//     user stopped speaking: a breath (<= the continuation window) continues the
//     utterance; a longer gap is a new thought and takes the full rewind to
//     history_base_pos, flushing the stale audio even mid-generation.
//   * DEGENERATE-LOOP GUARDS. Every live decode runs through ONE loop
//     (decode_assistant_turn) carrying a repetition penalty (kRepetitionPenalty,
//     applied in the sampler over this turn's rolling window) and a hard
//     per-turn ceiling (kMaxGeneratedTokens) that force-closes the turn cleanly.
//
// TWO ACCOMMODATIONS FOR NATURAL SPEECH (Phase 6, both also from live testing)
//   * ACOUSTIC CARRY-OVER ON THE SWAP (set_swap_carry_ms, default 640 ms). A slot
//     handed the microphone starts acoustically cold, and the bidirectional
//     encoder is weakest at a window's left edge — so the first word after a short
//     pause was the one most often lost. The commit snapshots the last K ms of the
//     completed utterance's RAW PCM and seeds the next utterance's buffer with it,
//     so the encoder sees overlap and new speech as one continuous signal and
//     builds the boundary rows with a correct receptive field. Deliberately NOT a
//     soft-token splice: those rows are window-dependent (Conv1D + self-attention),
//     so reusing them across utterances seams two acoustic contexts together.
//   * DEFERRED SWAP (set_defer_swap_token_limit, default 30 tokens). A breath is
//     not the end of a sentence. While the generating slot is still early in its
//     turn, defer_silence_commit() tells the pipeline to IGNORE the silence flush:
//     the listening slot keeps accumulating and the next stable boundary asks
//     again. Past the limit the turn is dragging on and the swap goes through.
// -----------------------------------------------------------------------------
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "whisper_dsp.h"                // whisper::WhisperDSP (live mic log-mel)

#include "blackwell/engine.h"           // BlackwellEngine, blackwell::EngineStatus
#include "blackwell/tokenizer.h"        // blackwell::ITokenizer, ChatMessage

#include "common.h"                     // CUDA_CHECK_THROW
#include "engine_impl.h"                // BlackwellEngine::Impl (white-box step_* + d_X_accum)
#include "kv_cache/continuous_kv_manager.h"  // ContinuousKVManager::kMaxSlots (KV zone split)
#include "kernels/sampling.cuh"         // sample_top_p + launch_repetition_penalty_kernel
#include "ping_pong_audio_buffer.h"     // blackwell::audio::PingPongAudioBuffer
#include "audio_embedding_pipeline.h"   // blackwell::audio::AudioEmbeddingPipeline
#include "sliding_audio_window.h"       // blackwell::audio::kMelFramesPerSoftToken
#include "audio_head_loader.hpp"        // rt::load_audio_pipeline

#include "engine_control_bridge.hpp"    // EngineControlBridge, Command
#include "bridge/engine_api.h"          // BRIDGE_OK for the token sink

#include "language_table.hpp"           // rt::kLanguages (forced-language prompt directives)

namespace rt {

// The hardcoded ping-pong slot count. Mirrors the engine's static KV zone split
// (ContinuousKVManager::kMaxSlots) so the app can never size a context the cache
// cannot zone; a divergence is a compile error, not a runtime surprise.
inline constexpr int kNumPingPongSlots = blackwell::ContinuousKVManager::kMaxSlots;
static_assert(kNumPingPongSlots == 2,
              "the ping-pong MVP is hardcoded to exactly two slots (CLAUDE.md: no "
              "generic continuous-batching scheduler)");

class RealEngineControl : public blackwell::bridge::EngineControlBridge {
public:
    using Config = blackwell::bridge::EngineControlBridge::Config;

    // ---- Explicit KV checkpoint / rollback (Phase 0, speculative prefill) -----
    // A lightweight snapshot of the sequence pointer + verified-prefix boundary.
    // Captured before speculatively prefilling audio/text soft-tokens, restored to
    // discard those tokens without leaving stale KV above the rewound position.
    // Positions are LOCAL to the owning slot (see SlotState::pos).
    struct KVCheckpoint {
        int      pos = 0;               // logical decode position at capture time
        uint32_t verified_tokens = 0;   // prompt tokens confirmed committed
    };

    // One completed dialogue turn re-encoded as TEXT for KV rebuilds: user turn =
    // the transcript the model itself produced, assistant turn = the full
    // formatted reply. The in-place KV keeps the richer audio form until a
    // rebuild evicts it, so between rebuilds the model attends to full turns.
    struct TurnRecord {
        std::vector<int> ids;
    };

    // ---- One ping-pong slot ---------------------------------------------------
    // Everything that belongs to ONE sequence rather than to the app. The two
    // slots are asymmetric BY ROLE (one generates, one listens) but they SWAP
    // roles — a finished turn hands the microphone to the other slot — so the
    // fields of both roles live in one struct and `decode_slot_`/`listen_slot_`
    // say which is which right now. Swapping is an index swap; no KV moves.
    //
    // `pos` is LOCAL to this slot's KV zone: the engine's ContinuousKVManager
    // adds the zone base (seq_id * slot_stride) on every cache access, and RoPE
    // rotates by the local value, so both slots' positions legitimately start
    // at 0 and neither can address the other's columns.
    struct SlotState {
        // The engine-facing sequence id == this slot's index == its KV zone
        // selector. Assigned once in the ctor and never mutated (a role swap
        // moves the ROLE between slots, never the identity of a slot).
        int seq_id = 0;

        // --- sequence pointer (both roles) ---
        int      pos = 0;                       // LOCAL decode position in this zone
        uint32_t verified_prompt_tokens = 0;    // committed-prefix boundary
        KVCheckpoint pause_cp{};                // pre-edge-commit snapshot (CenterSlice)
        bool     pause_pending = false;         // an edge commit awaits finalize-or-resume

        // --- LISTENING role: the utterance being streamed into this zone ---
        std::vector<float> utterance_pcm;       // accumulated PCM for this utterance
        int  streamed_mel_end = 0;              // mel frames already covered by hops
        bool utterance_open = false;            // user-turn header prefilled (mode latch)
        // Audio soft-token rows actually injected into this zone for the current
        // utterance. Exists to make audio loss OBSERVABLE: at the commit it must
        // equal the utterance's whole-soft-token count (see log_commit_audio).
        int  audio_rows = 0;
        // Leading samples of utterance_pcm that are CARRIED acoustic context from
        // the previous utterance (Phase 6a, see capture_swap_carry). They are
        // ordinary utterance audio for every purpose — encoded, hopped, injected
        // — and this only records how much of the front is context, so the commit
        // readout can say what the slot actually heard for itself.
        std::size_t carry_samples = 0;

        // --- GENERATING role: the retained dialogue history above the system floor ---
        std::deque<TurnRecord> turn_history;
        std::size_t history_text_tokens = 0;    // sum of turn_history id counts
        // System floor + retained turns. Atomic ONLY for the cross-thread UI
        // invariant readout; the engine thread is its sole writer.
        std::atomic<int> history_base_pos{0};
    };

    // engine + tok are non-owning; both outlive this object (single-thread
    // doctrine). max_context is the PER-SLOT KV budget (each slot owns its own
    // zone of that many columns), not the engine's whole slab.
    // The forced-language atomics seed from the engine's RESOLVED tier-3 plan
    // (CLI/InferenceConfig defaults); the UI dropdowns override them at runtime.
    RealEngineControl(BlackwellEngine* engine, blackwell::ITokenizer* tok,
                      int max_context, const Config& cfg = {})
        : blackwell::bridge::EngineControlBridge(engine, cfg),
          tok_(tok), max_context_(max_context) {
        // Slot identity == slot index == KV zone selector, fixed for life.
        for (int i = 0; i < kNumPingPongSlots; ++i) slots_[i].seq_id = i;
        if (engine != nullptr) {
            const auto& plan = engine->get_impl()->m_runtime;
            src_lang_.store(rt::language_index_or_auto(plan.source_language),
                            std::memory_order_relaxed);
            tgt_lang_.store(rt::language_index_or_auto(plan.target_language),
                            std::memory_order_relaxed);
            // Live streaming toggle seeds from the resolved plan: ON iff the
            // CenterSlice geometry was armed at launch (the UI can flip it).
            live_center_.store(plan.audio_streaming.enabled &&
                               plan.audio_streaming.mode ==
                                   blackwell::AudioStreamingMode::CenterSlice,
                               std::memory_order_relaxed);
        }
    }

    // ---- Ping-pong slot roles (engine thread only) ----------------------------
    // Which slot currently GENERATES and which currently LISTENS. When ping-pong
    // is inactive both indices are 0 and every path degenerates to the original
    // single-sequence behaviour, byte for byte.
    int decode_slot() const noexcept { return decode_slot_; }
    int listen_slot() const noexcept { return listen_slot_; }
    bool ping_pong_active() const noexcept { return decode_slot_ != listen_slot_; }

    // THE ping-pong. Handing the microphone to the other slot is an INDEX SWAP —
    // no KV is copied, moved, or re-prefilled, because each slot's tokens already
    // live in its own physical zone and its `pos` is already local to that zone.
    // That is the entire reason the zone split exists.
    void swap_slots() noexcept { std::swap(decode_slot_, listen_slot_); }

    // Can this engine physically host two slots? Three hard requirements, checked
    // once at setup (capability gating, CLAUDE.md extension pattern #1) rather
    // than guessed at per step:
    //   * the KV slab must be wide enough for kNumPingPongSlots zones of the
    //     per-slot budget — otherwise slot 1's zone would overlap slot 0's;
    //   * ALL layers resident — the arena's offload control plane tracks one host
    //     mirror per layer, which a second zone would alias (the same restriction
    //     ContinuousKVManager enforces at the cache edge);
    //   * STATELESS context mode — the two slots keep INDEPENDENT dialogue
    //     histories, so under BoundedHistory alternating turns would each see only
    //     every other turn. Ping-pong is the live-translator feature; a voice
    //     assistant that wants continuous memory stays single-slot.
    bool ping_pong_available() const {
        if (engine_ == nullptr || kNumPingPongSlots < 2) return false;
        if (context_mode() != ContextMode::Stateless) return false;
        const auto* core = engine_->get_impl();
        if (core->arena.num_gpu_layers() < core->m_config.num_layers) return false;
        return core->arena.get_max_seq_len() >=
               static_cast<std::size_t>(max_context_) * kNumPingPongSlots;
    }

    // ---- The 2-lane step mode (the hardcoded state machine) -------------------
    // Exactly two operating modes, chosen per step from two observable facts:
    // whether the generating lane has a token to produce, and whether the
    // listening lane has audio waiting. There is no queue, no scheduler and no
    // arbitrary batch width — this is the whole policy.
    //
    //   generating | audio pending | mode
    //   -----------+---------------+--------------------------------------------
    //       no     |      no       | Idle
    //      YES     |      no       | Mode 1 — DecodeOnly   (decode slot A)
    //       no     |     YES       | Mode 1 — PrefillOnly  (hop into slot B)
    //      YES     |     YES       | Mode 2 — Dual         (both lanes, in turn)
    //
    // Mode 2 is SEQUENTIAL by design: the engine control plane is single-threaded,
    // so the two lanes interleave on one thread (one decode token, then one audio
    // hop when a whole hop has accumulated) rather than running concurrently. The
    // hop cadence self-throttles — a hop needs hop_tokens x 160 ms of new audio,
    // which is tens of decode tokens — so the decode lane keeps the GPU.
    enum class StepMode : int { Idle = 0, DecodeOnly = 1, PrefillOnly = 2, Dual = 3 };

    static const char* step_mode_name(StepMode m) noexcept {
        switch (m) {
            case StepMode::DecodeOnly:  return "Mode 1 (Single: decode)";
            case StepMode::PrefillOnly: return "Mode 1 (Single: prefill)";
            case StepMode::Dual:        return "Mode 2 (Dual: decode + prefill)";
            case StepMode::Idle:        break;
        }
        return "Idle";
    }

    // The transition table above, as one expression. `generating` is the decode
    // lane's liveness; `audio_pending` is the listening lane's queue depth
    // reduced to a bool (a whole hop's worth of samples has arrived).
    static StepMode select_mode(bool generating, bool audio_pending) noexcept {
        if (generating && audio_pending) return StepMode::Dual;
        if (generating)                  return StepMode::DecodeOnly;
        if (audio_pending)               return StepMode::PrefillOnly;
        return StepMode::Idle;
    }

    // The mode the LAST executed step ran in, for the UI readout.
    StepMode last_step_mode() const noexcept {
        return static_cast<StepMode>(last_step_mode_.load(std::memory_order_acquire));
    }

    // ---- IEngineControl: background-listening capability ----------------------
    // The pipeline asks this before choosing NOT to preempt an in-flight decode.
    // Answer yes only when there really is a second lane to put the speech in:
    // the slots must be armed AND the center-slice front-end (which is what the
    // Mode 2 interleave actually runs) must be live. Otherwise the classic
    // preempting barge-in is the only correct behaviour, and the pipeline's
    // toggle is inert no matter how the UI has it set.
    bool supports_background_listening() const noexcept override {
        // noexcept: the queries below only read atomics + already-resolved plan
        // fields, but they are not themselves marked noexcept, so contain them.
        // ping_pong_armed_ rather than ping_pong_active(): this runs on the
        // AUDIO thread, and the role indices are engine-thread state that
        // swap_slots() writes. The armed flag carries the same answer (a swap
        // exchanges the roles, it can never merge them) as a proper atomic.
        try {
            return ping_pong_armed_.load(std::memory_order_acquire) &&
                   center_streaming_live();
        } catch (...) {
            return false;
        }
    }

    // ---- Live streaming-mode toggle (UI thread writes, engine thread reads at
    //      UTTERANCE boundaries — an open utterance latches its mode, so a
    //      mid-speech flip applies from the next utterance) --------------------
    // Whether the CenterSlice plan geometry + audio frontend are armed at all
    // (static capability: resolved at launch; without it the toggle is inert).
    bool center_slice_available() const {
        if (engine_ == nullptr || !audio_head_loaded() || dsp_ == nullptr) return false;
        const auto& plan = engine_->get_impl()->m_runtime.audio_streaming;
        return plan.enabled && plan.mode == blackwell::AudioStreamingMode::CenterSlice;
    }
    void set_live_center_slice(bool on) noexcept {
        live_center_.store(on, std::memory_order_release);
    }
    bool live_center_slice() const noexcept {
        return live_center_.load(std::memory_order_acquire);
    }

    // Last utterance's TTFT — VAD trigger (commit command execution) to the first
    // decode token being available — in ms; 0 until the first utterance. Written
    // by the engine thread's commit paths, read by the UI readout. Both live
    // paths report it, so the toggle gives a direct A/B in the panel.
    float last_ttft_ms() const noexcept {
        return last_ttft_ms_.load(std::memory_order_acquire);
    }

    // ---- Text-context policy (Stateless vs Bounded dialogue history) ----------
    // UI-thread -> engine-thread handoff is a set of plain atomics read only at
    // TURN BOUNDARIES (finalize_turn / build_user_instruction) on the engine
    // thread, so a mid-decode change simply applies from the next turn — no
    // marshaling, no locks, doctrine intact.
    enum class ContextMode : int {
        Stateless      = 0,  // live translator: flush the whole turn after decode
        BoundedHistory = 1,  // voice assistant: retain last turns as text, <= budget
    };
    void set_context_mode(ContextMode m) noexcept {
        mode_.store(static_cast<int>(m), std::memory_order_release);
    }
    ContextMode context_mode() const noexcept {
        return static_cast<ContextMode>(mode_.load(std::memory_order_acquire));
    }
    void set_history_budget_tokens(int n) noexcept {
        history_budget_tokens_.store(n < 0 ? 0 : n, std::memory_order_release);
    }
    int history_budget_tokens() const noexcept {
        return history_budget_tokens_.load(std::memory_order_acquire);
    }

    // Forced languages as rt::kLanguages indices (0 = Auto). Out-of-range stores
    // clamp to Auto so a stale UI index can never read past the table.
    void set_languages(int src_idx, int tgt_idx) noexcept {
        auto clamp = [](int i) { return (i < 0 || i >= rt::kLanguageCount) ? 0 : i; };
        src_lang_.store(clamp(src_idx), std::memory_order_release);
        tgt_lang_.store(clamp(tgt_idx), std::memory_order_release);
    }
    int source_language_index() const noexcept {
        return src_lang_.load(std::memory_order_acquire);
    }
    int target_language_index() const noexcept {
        return tgt_lang_.load(std::memory_order_acquire);
    }

    // ---- Task selection (Transcribe / Translate) ------------------------------
    // Narrowing the task is the cheapest way to cut the 8B backbone's cognitive
    // load: asking for one output instead of two roughly halves the tokens a turn
    // must generate and removes the format the model most often drifts out of.
    // Same UI-thread -> engine-thread handoff as the languages: plain atomics read
    // only at TURN BOUNDARIES (build_user_instruction), so a mid-decode change
    // applies from the next utterance. Both false is coerced to transcribe-only —
    // an empty task would leave the model with no instruction at all.
    //
    // Nothing cached is invalidated by a flip: the task directive lives in the
    // per-turn user prefix, never in the frozen system prefix that
    // history_base_pos measures. (Even if it did, a ~40-token text re-prefill is
    // sub-millisecond.)
    void set_tasks(bool transcribe, bool translate) noexcept {
        task_transcribe_.store(transcribe, std::memory_order_release);
        task_translate_.store(translate, std::memory_order_release);
    }
    bool task_transcribe() const noexcept {
        return task_transcribe_.load(std::memory_order_acquire);
    }
    bool task_translate() const noexcept {
        return task_translate_.load(std::memory_order_acquire);
    }

    // ---- Barge-in continuation window (UI-configurable) -----------------------
    // How long a gap in speech may be and still count as the SAME utterance (a
    // breath) rather than a new thought. See is_continuation() for why this is
    // measured in silence rather than inferred from the decode state.
    //
    // Live testing at 2.0 s found the window far too generous for a live
    // translator: the user is left waiting out a stale generation before their
    // next sentence registers. The default is 0.5 s, and it is a UI slider
    // because the right value is a conversational-style judgement, not a
    // constant — a fast back-and-forth wants it shorter than dictation does.
    // Same UI-thread -> engine-thread handoff as the languages: one atomic, read
    // only at barge-in routing time, so a mid-decode change applies immediately
    // to the NEXT routing decision and can never tear.
    static constexpr float kMinContinuationTimeoutS = 0.05f;
    static constexpr float kMaxContinuationTimeoutS = 3.0f;
    void set_continuation_timeout_s(float s) noexcept {
        continuation_timeout_s_.store(
            std::clamp(s, kMinContinuationTimeoutS, kMaxContinuationTimeoutS),
            std::memory_order_release);
    }
    float continuation_timeout_s() const noexcept {
        return continuation_timeout_s_.load(std::memory_order_acquire);
    }

    // ---- Phase 6a: acoustic context overlap on the swap (UI-configurable) -----
    // A slot handed the microphone starts acoustically COLD: its first encoder
    // window begins at the user's first syllable, with no left context at all.
    // The bidirectional Whisper encoder is at its weakest exactly there, so after
    // a short pause the first word of the next phrase is the one most often lost
    // — which reads as "the swap dropped something" even when every soft token of
    // the previous utterance is accounted for.
    //
    // The fix carries the last K milliseconds of RAW PCM from the utterance that
    // just committed and prepends it to the new listening slot's audio buffer, so
    // the encoder sees overlap and new speech as ONE continuous signal.
    //
    // WHY PCM AND NOT SOFT TOKENS. A soft token is not a slice of audio; it is
    // the encoder's representation of a slice GIVEN THE WINDOW IT WAS ENCODED IN.
    // Conv1D receptive fields and full self-attention mean every row depends on
    // its neighbours in that window, so re-injecting rows computed in the old
    // utterance's window next to rows computed in the new one splices two
    // different acoustic contexts together — a seam exactly where the model is
    // being asked to recover the hardest word. Carrying the samples instead lets
    // the encoder build the boundary rows itself, with the receptive field they
    // are supposed to have. It costs one extra hop's worth of encoder work on
    // K ms of audio and nothing else.
    //
    // 640 ms covers a word plus the pause. 0 disables the carry-over (the
    // pre-Phase-6 cold start). Same UI-thread -> engine-thread handoff as the
    // languages: one atomic, read at the commit, so a change applies from the
    // next swap.
    static constexpr int kDefaultSwapCarryMs = 640;
    static constexpr int kMaxSwapCarryMs     = 2560;  // past this the "context"
                                                      // is a second utterance,
                                                      // not an edge
    void set_swap_carry_ms(int ms) noexcept {
        swap_carry_ms_.store(std::clamp(ms, 0, kMaxSwapCarryMs),
                             std::memory_order_release);
    }
    int swap_carry_ms() const noexcept {
        return swap_carry_ms_.load(std::memory_order_acquire);
    }

    // ---- Phase 6b: the deferred swap (generation-aware VAD) -------------------
    // Natural speech pauses far more often than it ends. Every pause past the VAD
    // hangover currently commits the listening slot and takes the swap, which cuts
    // a sentence in half whenever the speaker merely drew breath — and worse, the
    // resulting DECODE_TRANSLATING -> speech-resumes path issues a listen reset
    // that DISCARDS what the listening slot had buffered.
    //
    // So: while the generating slot is still early in its turn, a silence flush is
    // ignored and the listening slot keeps accumulating; the pipeline stays in
    // PREFILL_SPEAKING and the next stable silence boundary asks again. Once the
    // generating slot has produced defer_swap_token_limit tokens it is "dragging
    // on" — the user has been waiting long enough that a swap is the responsive
    // thing to do — and the commit goes through.
    //
    // The limit is in TOKENS, not seconds, because it is the generation's progress
    // we are willing to protect, and token rate varies with the model/backend far
    // more than the acceptable wait does. 0 disables the deferral (pre-Phase-6
    // behaviour: every silence flush commits).
    static constexpr int kDefaultDeferSwapTokenLimit = 30;
    void set_defer_swap_token_limit(int n) noexcept {
        defer_swap_token_limit_.store(n < 0 ? 0 : n, std::memory_order_release);
    }
    int defer_swap_token_limit() const noexcept {
        return defer_swap_token_limit_.load(std::memory_order_acquire);
    }
    // How many silence flushes have been deferred this session (panel readout /
    // test observable). Any thread.
    uint64_t deferred_swaps() const noexcept {
        return deferred_swaps_.load(std::memory_order_acquire);
    }

    // ---- IEngineControl: generation-aware VAD ---------------------------------
    // THE DEFERRAL DECISION, asked by SpeechPipelineController::on_silence_timeout
    // on the AUDIO/VAD thread — which is why it may only read atomics, never the
    // engine-thread-owned slot state. Answer yes only when all four hold:
    //   * ping-pong is armed AND the center-slice front-end is live — without a
    //     second lane there is nowhere for the deferred audio to keep going, so
    //     deferring would just stall the utterance;
    //   * a generation really is in flight (the bridge's own in-flight latch);
    //   * it has produced fewer than the limit — past it, the turn is dragging on
    //     and the user's new speech wins;
    //   * the listening lane still has room. Deferring grows the listening
    //     utterance without bound, and the encoder cannot address past its 30 s
    //     positional ceiling: at that point the audio would be lost by deferring,
    //     which is the very thing this is for.
    bool defer_silence_commit() const noexcept override {
        // noexcept containment, same reason as supports_background_listening.
        try {
            if (!ping_pong_armed_.load(std::memory_order_acquire)) return false;
            if (!center_streaming_live()) return false;
            if (!generation_in_flight()) return false;
            const int limit = defer_swap_token_limit();
            if (limit <= 0) return false;
            const int produced = live_decode_tokens_.load(std::memory_order_acquire);
            if (produced >= limit) return false;
            if (listen_buffered_samples_.load(std::memory_order_acquire) >=
                kMaxDeferredListenSamples)
                return false;
            deferred_swaps_.fetch_add(1, std::memory_order_relaxed);
            std::printf("[Deferred Swap] silence flush ignored: the generating slot "
                        "has produced %d/%d token(s) — the listening slot keeps "
                        "accumulating (deferrals: %llu)\n",
                        produced, limit,
                        static_cast<unsigned long long>(
                            deferred_swaps_.load(std::memory_order_relaxed)));
            std::fflush(stdout);
            return true;
        } catch (...) {
            return false;
        }
    }

    // The retained-history base (system prefix + retained turns) of the slot that
    // is currently generating: the KV floor a barge-in rewind honours in bounded
    // mode. Engine thread writes it at turn boundaries; any thread may read it
    // (UI/tests invariant readout).
    int history_base_pos() const noexcept {
        return dec().history_base_pos.load(std::memory_order_acquire);
    }

    // Engine-thread setup: prefill the frozen system prompt through the REAL
    // engine (BOS + system block via the checkpoint's chat template) and freeze
    // its length as the KV rewind floor. Returns the prefix token count.
    //
    // EVERY slot gets its OWN copy of the frozen prefix. The zones are physically
    // unaddressable to each other, so there is no cross-zone prefix sharing to
    // exploit (that is the CoW paged cache's trick, deliberately not ours) — and
    // the copy is cheap: a few dozen text tokens, prefilled once at startup.
    // Doing it HERE, up front, is what makes swap_slots() free at run time: a slot
    // handed the microphone mid-session is already primed and needs no re-prefill.
    //
    // This is also where ping-pong is ARMED: the second slot only becomes the
    // listening lane once its prefix is actually resident (and the engine can host
    // it at all — see ping_pong_available). If anything disqualifies the
    // configuration, listen_slot_ stays 0 and the whole app runs Mode 1 exactly as
    // the single-slot build did.
    uint32_t prefill_system_prompt(const std::string& system_prompt) {
        const std::vector<int> ids = tok_->encode_chat_prelude(system_prompt);
        const auto n = static_cast<uint32_t>(ids.size());
        set_system_prefix_tokens(n);   // KV rewind floor (barge-in never truncates it)

        const bool dual = ping_pong_available();
        const int slots = dual ? kNumPingPongSlots : 1;
        for (int i = 0; i < slots; ++i) {
            SlotState& s = slots_[i];
            int next = -1;
            for (const int id : ids) {
                if (engine_->forward_status(id, s.pos, /*temperature=*/0.0f, /*top_p=*/1.0f,
                                            s.seq_id, &next) != blackwell::EngineStatus::Success)
                    break;
                ++s.pos;
            }
            s.history_base_pos.store(s.pos, std::memory_order_relaxed);  // no history yet
        }
        // Arm the ping-pong only after both prefixes are actually in the KV.
        set_slot_roles(/*decode=*/0, /*listen=*/dual ? 1 : 0);

        std::printf("[Ping-Pong] %s — system prefix %u token(s) x %d slot(s); "
                    "decode=slot %d listen=slot %d\n",
                    dual ? "ARMED (2 KV zones)"
                         : "DISABLED (single zone; needs stateless mode, all layers "
                           "resident, and a slab >= 2x the per-slot context)",
                    n, slots, decode_slot_, listen_slot_);
        std::fflush(stdout);
        return n;
    }

    // The keep count the most recent barge-in rewind resolved to (after the floor
    // clamp), for the UI's prefix-cache invariant readout.
    uint32_t last_rewind_keep() const noexcept {
        return last_rewind_keep_.load(std::memory_order_acquire);
    }

    // Snapshot the generating slot's pointer + verified-prefix boundary. Engine
    // thread only (reads slot state without a lock).
    KVCheckpoint kv_cache_checkpoint() { return kv_cache_checkpoint(dec()); }

    // Roll the generating slot back to a checkpoint. See the slot-explicit
    // overload below for the contract.
    void kv_cache_rollback(const KVCheckpoint& cp,
                           const char* reason = "explicit checkpoint rollback") {
        kv_cache_rollback(dec(), cp, reason);
    }

    // Engine-thread setup: load the Whisper encoder + Ultravox projector weights
    // from the audio-head checkpoint dir (<audio_head>/model.safetensors) into the
    // async double-buffered pipeline, and size the ping-pong to one embeddings
    // frame. The projector output width is taken from the engine's OWN hidden_size,
    // so the audio soft-tokens always match the backbone they splice into. INIT
    // tier: throws (blackwell::cuda_error / runtime_error) on a missing file or
    // tensor. Idempotent per call (replaces any previous audio head).
    void load_audio_head(const std::string& audio_head) {
        const int hidden = static_cast<int>(engine_->get_impl()->m_config.hidden_dim);
        audio_pipeline_ = rt::load_audio_pipeline(audio_head, hidden);
        audio_pp_ = std::make_unique<blackwell::audio::PingPongAudioBuffer>(
            audio_pipeline_->embed_elems());
        audio_frame_ = 0;
        // Bind the resolved tier-3 streaming plan so the sliding-window hop path can
        // reconcile overlap (inert when the plan is disabled / capability-gated off).
        audio_pipeline_->configure_streaming(engine_->get_impl()->m_runtime.audio_streaming);
    }
    bool audio_head_loaded() const noexcept { return audio_pipeline_ != nullptr; }
    int  audio_out_frames() const {
        return audio_pipeline_ ? audio_pipeline_->out_frames() : 0;
    }

    // Bind the CPU log-mel front-end (non-owning; outlives this object) used by the
    // LIVE mic path to turn buffered utterance PCM into the encoder's [128,3000]
    // input. Without it (or without an audio head) do_commit_decode falls back to a
    // text-only decode. Engine-thread setup. NOTE: mel_filters.bin MUST be the
    // freq-major [n_freqs,n_mels] layout WhisperDSP expects (the Ultravox dump's is
    // the transpose — see the --wav diagnosis).
    void set_dsp(whisper::WhisperDSP* dsp) noexcept { dsp_ = dsp; }

    // One live audio frame end-to-end (requires load_audio_head): PRODUCE the
    // embeddings on Stream 1 (encode + project + stage into the ping-pong) then
    // CONSUME on Stream 2 (event-gated step_* prefill into the KV). d_mel is a
    // device pointer to the log-mel [num_mel_bins, conv_frames]. Returns the decode
    // position after the audio block. Engine-owning thread only.
    int prefill_audio(SlotState& s, const float* d_mel) {
        audio_pipeline_->process_frame(d_mel, *audio_pp_, audio_frame_);
        const int p = prefill_audio_embeddings(s, *audio_pp_, audio_frame_,
                                               audio_pipeline_->out_frames());
        ++audio_frame_;
        return p;
    }

    // Prefill one Ultravox user turn whose content is the audio in d_mel: the
    // audio soft-tokens ARE the placeholder, spliced between the user header and
    // the turn close, followed by the assistant generation cue. The frozen system
    // prompt (prefill_system_prompt) must already be prefilled. Advances pos and
    // writes the first assistant token to decode into *first_token. Returns
    // Success, or InvalidConfig if no audio head is loaded. Engine thread only.
    //
    //   [system prefix] <|start_header_id|>user<|end_header_id|>\n\n
    //     {188 audio soft-tokens}  <|eot_id|>
    //     <|start_header_id|>assistant<|end_header_id|>\n\n   -> decode
    blackwell::EngineStatus prefill_ultravox_turn(const float* d_mel, int* first_token) {
        if (!audio_head_loaded()) return blackwell::EngineStatus::InvalidConfig;
        // The whole-utterance path prefills AND decodes in one slot; it is the
        // non-streaming fallback and never ping-pongs, so it runs on the slot
        // that is generating.
        SlotState& s = dec();
        int next = -1;
        auto prefill_ids = [&](const std::vector<int>& ids) -> bool {
            for (const int id : ids) {
                if (s.pos >= max_context_) return false;
                if (engine_->forward_status(id, s.pos, /*temp=*/0.0f, /*top_p=*/1.0f,
                                            s.seq_id, &next) != blackwell::EngineStatus::Success)
                    return false;
                ++s.pos;
            }
            return true;
        };
        // Strict Llama-3 template with an explicit (language-directed) instruction;
        // the 188 audio soft-tokens occupy the <|audio|> placeholder slot (injected
        // as embeddings, not as a literal token). Special-token strings are
        // recognized by encode() (add_special=false: the BOS already lives in the
        // frozen system prefix).
        const TurnFrame frame = make_turn_frame();

        std::printf("[prompt] <sys:%d tok>%s<|audio x%d|><|eot_id|>%s\n", s.pos,
                    tok_->decode(frame.user_hdr, /*render_special=*/true).c_str(),
                    audio_pipeline_->out_frames(),
                    tok_->decode(frame.gen_cue, /*render_special=*/true).c_str());
        std::fflush(stdout);

        if (!prefill_ids(frame.user_hdr)) return blackwell::EngineStatus::StateMismatch;
        prefill_audio(s, d_mel);  // the 188 audio embeddings occupy the placeholder slot

        // DEBUG (env-gated; does a device sync, so keep it off the live hot path):
        // confirm the injected audio embeddings are real (not zeros/noise).
        if (std::getenv("BLACKWELL_AV_DEBUG")) {
            const int H = static_cast<int>(engine_->get_impl()->m_config.hidden_dim);
            std::vector<float> row(static_cast<size_t>(H));
            cudaDeviceSynchronize();
            cudaMemcpy(row.data(), audio_pp_->slot(audio_frame_ - 1),
                       row.size() * sizeof(float), cudaMemcpyDeviceToHost);
            double n2 = 0.0, amax = 0.0;
            for (float v : row) { n2 += static_cast<double>(v) * v; amax = std::max(amax, std::abs((double)v)); }
            std::printf("[audio-embed] frame row0: L2=%.4f absmax=%.4f  [%.4f %.4f %.4f %.4f]\n",
                        std::sqrt(n2), amax, row[0], row[1], row[2], row[3]);
            std::fflush(stdout);
        }

        if (!prefill_ids(frame.user_eot)) return blackwell::EngineStatus::StateMismatch;
        if (!prefill_ids(frame.gen_cue))  return blackwell::EngineStatus::StateMismatch;

        *first_token = next;
        return blackwell::EngineStatus::Success;
    }

    // Headless one-shot: prefill the audio turn (d_mel) and greedily decode up to
    // max_new_tokens of the assistant reply, returning the detokenized text. Used
    // by the --wav path; the live mic path streams the same decode via a sink.
    std::string transcribe(const float* d_mel, int max_new_tokens) {
        SlotState& s = dec();
        int next = -1;
        if (prefill_ultravox_turn(d_mel, &next) != blackwell::EngineStatus::Success)
            return std::string();
        std::string out;
        for (int i = 0; i < max_new_tokens && s.pos < max_context_; ++i) {
            if (tok_->is_stop(next)) break;
            out += tok_->decode(next, /*render_special=*/false);
            if (engine_->forward_status(next, s.pos, /*temp=*/0.0f, /*top_p=*/1.0f,
                                        s.seq_id, &next) != blackwell::EngineStatus::Success)
                break;
            ++s.pos;
        }
        return out;
    }

    // Streaming transcribe (dynamic overlap reconciliation). Frames the user turn,
    // then slides a [history + hop] window across the utterance's log-mel
    // [num_mel_bins, total_frames] (device, mel-major), feeding each window through
    // prefill_audio_hop -- cold-start seeds the whole first window, later hops append
    // only the (reconciled) delta -- then decodes the assistant reply. Requires the
    // resolved streaming plan to be enabled (else returns empty; the caller falls
    // back to transcribe()). Engine thread only.
    std::string transcribe_streaming(const float* d_mel_full, int num_mel_bins,
                                     int total_frames, int max_new_tokens) {
        const auto& plan = engine_->get_impl()->m_runtime.audio_streaming;
        if (!plan.enabled || !audio_head_loaded() || total_frames <= 0) return std::string();
        const int W   = plan.window_tokens * blackwell::audio::kMelFramesPerSoftToken;
        const int hop = plan.hop_tokens    * blackwell::audio::kMelFramesPerSoftToken;

        // Headless --wav path: one slot streams and decodes the whole utterance.
        SlotState& s = dec();
        int next = -1;
        auto prefill_ids = [&](const std::vector<int>& ids) -> bool {
            for (const int id : ids) {
                if (s.pos >= max_context_) return false;
                if (engine_->forward_status(id, s.pos, 0.0f, 1.0f, s.seq_id, &next) !=
                    blackwell::EngineStatus::Success) return false;
                ++s.pos;
            }
            return true;
        };
        const TurnFrame frame = make_turn_frame();
        if (!prefill_ids(frame.user_hdr)) return std::string();

        // Slide the window across [0, total_frames) in `hop`-frame steps. Per hop:
        //   Reconcile   — compare the overlap against the injected history and
        //                 append the delta (rollback+re-inject on divergence);
        //   CenterSlice — append only the NEW stable center rows (no cosine work,
        //                 no mid-speech rollbacks; pos only moves forward).
        const bool center =
            plan.mode == blackwell::AudioStreamingMode::CenterSlice;
        const std::size_t stage_elems = static_cast<std::size_t>(num_mel_bins) * W;
        if (d_window_stage_.count() != stage_elems) d_window_stage_.allocate(stage_elems);
        audio_pipeline_->reset_history();
        for (int e = std::min(W, total_frames); ; e += hop) {
            const int end    = std::min(e, total_frames);
            const int start  = std::max(0, end - W);
            const int frames = end - start;
            // Extract the contiguous [num_mel_bins, frames] window (mel-major slice).
            CUDA_CHECK_THROW(cudaMemcpy2D(
                d_window_stage_.get(), static_cast<std::size_t>(frames) * sizeof(float),
                d_mel_full + start,    static_cast<std::size_t>(total_frames) * sizeof(float),
                static_cast<std::size_t>(frames) * sizeof(float),
                static_cast<std::size_t>(num_mel_bins), cudaMemcpyDeviceToDevice));
            // `start` is the window's absolute mel-frame offset -> monotonic positions.
            if (center) prefill_audio_center_hop(s, d_window_stage_.get(), frames, start);
            else        prefill_audio_hop(s, d_window_stage_.get(), frames, start);
            if (end >= total_frames) break;
        }
        // End of utterance == the VAD pause: complete the phrase by committing the
        // withheld right-edge tokens before closing the turn frame.
        if (center) commit_audio_right_edge(s);

        if (!prefill_ids(frame.user_eot)) return std::string();
        if (!prefill_ids(frame.gen_cue))  return std::string();

        std::string out;
        for (int i = 0; i < max_new_tokens && s.pos < max_context_; ++i) {
            if (tok_->is_stop(next)) break;
            out += tok_->decode(next, /*render_special=*/false);
            if (engine_->forward_status(next, s.pos, 0.0f, 1.0f, s.seq_id, &next) !=
                blackwell::EngineStatus::Success) break;
            ++s.pos;
        }
        return out;
    }

    // The output tags the CURRENT task selection expects. The frozen system prompt
    // can only describe ONE format, so the per-turn instruction restates the
    // contract that matches the live toggles — asking for a [Translation] tag the
    // user turned off is exactly how the model learns to emit junk. Also drives
    // the panel's readout and encode_history_turn's parser. Any thread.
    std::string expected_output_format() const {
        const bool tr = task_transcribe_.load(std::memory_order_acquire);
        const bool tl = task_translate_.load(std::memory_order_acquire);
        if (tr && tl) return "[Speech] <transcript> | [Translation] <translation>";
        if (tl)       return "[Translation] <translation>";
        return "[Speech] <transcript>";
    }

    // Per-turn instruction carrying the TASK selection and the FORCED language
    // directives. It lives in the user turn (re-prefilled every utterance), NOT
    // the frozen system prompt, so a dropdown/checkbox change takes effect on the
    // very next turn. The explicit native-script constraint is what kills the
    // Latin-transliteration failure mode on short audio hops. Any thread (reads
    // four atomics).
    //
    // ORDER IS LOAD-BEARING: language constraints, then the output-tag contract,
    // then the task phrase LAST — it ends in ": " and must abut the audio
    // soft-tokens that occupy the placeholder slot immediately after this text.
    std::string build_user_instruction() const {
        const int si = src_lang_.load(std::memory_order_acquire);
        const int ti = tgt_lang_.load(std::memory_order_acquire);
        bool transcribe = task_transcribe_.load(std::memory_order_acquire);
        const bool translate = task_translate_.load(std::memory_order_acquire);
        // Both tasks off would produce an instruction with no verb; fall back to
        // transcription — the one task that needs no target language. Matches
        // expected_output_format(), which resolves the same case to [Speech].
        if (!transcribe && !translate) transcribe = true;

        std::string s;
        if (si > 0) {
            s += "The audio language is ";
            s += rt::kLanguages[si];
            s += ". Write the transcript in ";
            s += rt::kLanguages[si];
            s += " using its native script (never transliterate). ";
        }
        s += "Reply using exactly this format: ";
        s += expected_output_format();
        s += ". ";

        // " into <Target>" — empty when the target is Auto, so every phrasing
        // below stays grammatical without a second set of branches.
        std::string into;
        if (ti > 0) {
            into = " into ";
            into += rt::kLanguages[ti];
        }
        if (transcribe && translate) {
            s += "Translate" + into + ". Transcribe the following audio: ";
        } else if (translate) {
            s += "Translate the following audio" + into + ": ";
        } else {
            s += "Transcribe the following audio: ";
        }
        return s;
    }

    // End-of-turn context policy (engine thread, after the decode loop):
    //   Stateless      -> roll the KV back to the base (== system floor): the turn
    //                     leaves no trace, so long runs cannot accumulate
    //                     transliteration/error feedback across utterances.
    //   BoundedHistory -> close the assistant turn in place with <|eot_id|> (the
    //                     KV keeps the richer audio-soft-token form) and record
    //                     the turn as TEXT; the deque is pruned to the token
    //                     budget every turn, but the KV rebuild (rollback to the
    //                     floor + re-prefill of the retained turns) is AMORTIZED —
    //                     it only runs when the context headroom demands it, since
    //                     a rebuild costs one forward_status per retained token.
    // An interrupted (barge-in) or empty turn is never recorded — the rollback
    // here is idempotent with the barge-in's pending do_rewind.
    void finalize_turn(const std::string& reply, bool completed) {
        finalize_turn(dec(), reply, completed);
    }

    // Slot-explicit form: finalize the turn held by `s`.
    void finalize_turn(SlotState& s, const std::string& reply, bool completed) {
        s.pause_pending = false;   // the turn is over: the edge commit is resolved
        const bool bounded = context_mode() == ContextMode::BoundedHistory;
        if (!bounded) {
            // Also covers a live Bounded -> Stateless switch: drop the retained
            // text history and re-anchor the base to the frozen system prefix.
            s.turn_history.clear();
            s.history_text_tokens = 0;
            s.history_base_pos.store(static_cast<int>(system_prefix_tokens()),
                                     std::memory_order_relaxed);
        }
        if (!bounded || !completed || reply.empty()) {
            kv_cache_rollback(s,
                              {s.history_base_pos.load(std::memory_order_relaxed),
                               s.verified_prompt_tokens},
                              !bounded ? "end-of-turn stateless flush (by design: audio + "
                                         "generated text leave no trace)"
                                       : "incomplete/empty turn discarded");
            // Only the LISTENING slot owns the audio pipeline. Under ping-pong the
            // slot being finalized has already handed the microphone over, so
            // resetting here would wipe the state of an utterance that is being
            // streamed into the OTHER zone right now. open_utterance_if_needed
            // does the reset when a genuinely fresh utterance begins.
            if (audio_pipeline_ && &s == &lis()) audio_pipeline_->reset_history();
            return;
        }

        close_assistant_turn(s);  // <|eot_id|> keeps the in-place KV template-valid

        TurnRecord rec{encode_history_turn(reply)};
        s.history_text_tokens += rec.ids.size();
        s.turn_history.push_back(std::move(rec));
        // Prune the RECORDS to the budget every turn (cheap bookkeeping)...
        const auto budget = static_cast<size_t>(history_budget_tokens());
        while (!s.turn_history.empty() && s.history_text_tokens > budget) {
            s.history_text_tokens -= s.turn_history.front().ids.size();
            s.turn_history.pop_front();
        }
        // ...but rebuild the KV only when the next turn would not fit. The budget
        // is PER SLOT: each zone is its own context window.
        if (s.pos + kTurnHeadroomTokens > max_context_) {
            rebuild_history_kv(s);
        } else {
            s.history_base_pos.store(s.pos, std::memory_order_relaxed);
        }
        if (std::getenv("BLACKWELL_AV_DEBUG")) {
            std::printf("[context] slot %d bounded turn recorded: history=%zu turn(s)/%zu "
                        "text tok, base=%d pos=%d\n", s.seq_id, s.turn_history.size(),
                        s.history_text_tokens,
                        s.history_base_pos.load(std::memory_order_relaxed), s.pos);
            std::fflush(stdout);
        }
    }

protected:
    // ---- Slot resolution (engine thread only) --------------------------------
    // Every engine-facing primitive below takes an explicit SlotState& so the
    // slot is never implicit at a call site; these two resolve the ROLE to a
    // slot for the entry points (do_* hooks, public API) that start a flow.
    // Bind the two roles to slots. The ONLY place the roles are assigned rather
    // than exchanged: prefill_system_prompt calls it once, after each armed
    // slot's frozen prefix is resident, and nothing else may — a role pointing at
    // a slot whose zone has no system prefix would decode off the end of an empty
    // zone. Equal indices mean "ping-pong off" (single-zone behaviour).
    void set_slot_roles(int decode, int listen) noexcept {
        decode_slot_ = decode;
        listen_slot_ = listen;
        // Publish the armed state for the AUDIO-thread capability queries
        // (supports_background_listening / defer_silence_commit). Set once, here;
        // swap_slots() exchanges the roles and so cannot change it.
        ping_pong_armed_.store(decode != listen, std::memory_order_release);
    }

    SlotState&       dec()       noexcept { return slots_[decode_slot_]; }
    const SlotState& dec() const noexcept { return slots_[decode_slot_]; }
    SlotState&       lis()       noexcept { return slots_[listen_slot_]; }
    const SlotState& lis() const noexcept { return slots_[listen_slot_]; }

    // Snapshot one slot's pointer + verified-prefix boundary.
    KVCheckpoint kv_cache_checkpoint(const SlotState& s) const {
        const KVCheckpoint cp{s.pos, s.verified_prompt_tokens};
        if (std::getenv("BLACKWELL_AV_DEBUG")) {
            std::printf("[kv-ckpt] slot %d checkpoint pos=%d verified_tokens=%u\n",
                        s.seq_id, cp.pos, cp.verified_tokens);
            std::fflush(stdout);
        }
        return cp;
    }

    // Roll ONE slot back to a checkpoint, discarding every KV column above it
    // WITHIN THAT SLOT'S ZONE (the other slot is physically unreachable from
    // here, which is what makes a rollback during ping-pong safe). Enforces the
    // frozen system-prefix floor (a rollback may keep MORE than the checkpoint
    // but never truncate the system prompt), restores the slot's pointer +
    // verified boundary, then reconciles the arena's offload high-water marks
    // through the Continuous KV rewind. Engine thread only.
    //
    // EVERY KV drop in this app flows through here or do_rewind — the two choke
    // points — so each prints an UNCONDITIONAL, highly visible invalidation line
    // with its reason: any multi-second re-prefill must be traceable to a named
    // cause in the log, never a silent cache flush.
    void kv_cache_rollback(SlotState& s, const KVCheckpoint& cp,
                           const char* reason = "explicit checkpoint rollback") {
        const int floor    = static_cast<int>(effective_keep_tokens(0));
        const int safe_pos = std::max(cp.pos, floor);
        const int from_pos = s.pos;
        const auto t0      = std::chrono::steady_clock::now();

        s.pos = safe_pos;
        s.verified_prompt_tokens = cp.verified_tokens;
        // Continuous KV rewind() delegates to VRAMArena::truncate_kv; safe below the
        // engine's public API (single-thread doctrine) and a no-op for a fully
        // resident model (nothing offloaded), so regular decode is unaffected.
        // Positions are LOCAL: the manager re-applies this slot's zone base.
        engine_->get_impl()->kv_mgr->rewind(s.seq_id, safe_pos);

        const double us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count();
        std::printf("[KV CACHE INVALIDATION] Slot %d. Reason: %s. pos %d -> %d "
                    "(dropping %d KV tokens; floor=%d, verified=%u)  %.1f us\n",
                    s.seq_id, reason, from_pos, safe_pos, from_pos - safe_pos, floor,
                    cp.verified_tokens, us);
        std::fflush(stdout);
    }

    struct TurnFrame {
        std::vector<int> user_hdr;   // user header + forced-language instruction
        std::vector<int> user_eot;   // "<|eot_id|>"
        std::vector<int> gen_cue;    // assistant generation prompt
    };
    static constexpr const char* kUserHeader =
        "<|start_header_id|>user<|end_header_id|>\n\n";

    // One place frames EVERY audio user turn (whole-utterance and streaming paths
    // both), so the language directives can never drift between them.
    TurnFrame make_turn_frame() const {
        return TurnFrame{
            tok_->encode(std::string(kUserHeader) + build_user_instruction(),
                         /*add_special=*/false),
            tok_->encode("<|eot_id|>", false),
            tok_->encode_generation_prompt()};
    }

    // ---- Barge-in routing: TIME decides, not the decode state ------------------
    // The pipeline can sit in DECODE_TRANSLATING for a minute — a long reply, or a
    // degenerate repetition loop the guards below now cut short. So "speech
    // arrived while we were decoding" is NOT evidence that the user is continuing
    // the same sentence. What distinguishes the two cases is how long they were
    // SILENT:
    //   <= continuation_timeout_s() : they took a breath -> continuation; keep the
    //                              utterance's committed center tokens and resume
    //                              with a pointer-only rollback;
    //   >  continuation_timeout_s() : a new thought      -> FULL rewind down to
    //                              the slot's history base, flushing the stale (and
    //                              possibly hallucination-poisoned) audio, even
    //                              though a generation is still in flight.
    // The window itself is a UI slider (set_continuation_timeout_s, default
    // 0.5 s) — see the setter for why it is not a constant.

    // Engine thread. *out_silence_s (optional) receives the measured gap. A turn
    // with no recorded speech end — the very first utterance of the session — is
    // never a continuation: there is nothing to continue.
    bool is_continuation(float* out_silence_s = nullptr) const {
        if (!have_speech_end_) {
            if (out_silence_s != nullptr) *out_silence_s = 0.0f;
            return false;
        }
        const float s = static_cast<float>(
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          last_speech_end_).count());
        if (out_silence_s != nullptr) *out_silence_s = s;
        return s <= continuation_timeout_s();
    }

    // The user stopped speaking: the VAD's stable boundary handed us the
    // utterance. Stamped at the START of the commit, BEFORE any encoder / prefill
    // / decode work — deliberately not at the end of the decode, so a long or
    // runaway generation counts as silence instead of masking it.
    void mark_speech_end() noexcept {
        last_speech_end_ = std::chrono::steady_clock::now();
        have_speech_end_ = true;
    }

    // Barge-in micro-rewind. The 8B AWQ backbone runs Continuous KV: the resident
    // slabs are position-addressed and overwritten in place, so re-anchoring pos is
    // enough for the decode math. But when layers are offloaded, the host mirror /
    // staging slots keep a high-water mark that would otherwise leak stale KV above
    // the rewound position across the barge-in; ContinuousKVManager::rewind() now
    // reconciles those via VRAMArena::truncate_kv (a no-op when nothing is
    // offloaded, so the resident-only path is unaffected). We honour the frozen-
    // prefix floor (effective_keep_tokens) so the rewind never drops the system
    // prefix, and re-anchor pos to the resolved keep so the next utterance decodes
    // on top of the system prefix, not on top of the previous (superseded) answer.
    blackwell::EngineStatus do_rewind(const Command& cmd) override {
        // The utterance being interrupted lives in the LISTENING slot: that is
        // where the audio was streamed and where a rewind must land.
        SlotState& s = lis();

        // ROUTING: continuation vs fresh utterance is decided by the SILENCE
        // DURATION, never by "were we decoding?" — see is_continuation(). A
        // degenerate decode can hold the engine for a minute, and the speech that
        // finally arrives is then a new sentence, not a barge-in.
        float silence_s = 0.0f;
        const bool cont = is_continuation(&silence_s);
        if ((s.utterance_open || (ping_pong_active() && dec().pause_pending)) &&
            center_slice_available()) {
            std::printf("[Barge-in Route] %s (silence %.2f s vs %.2f s continuation "
                        "window)\n",
                        cont ? "CONTINUATION — keep the utterance's center tokens"
                             : "FRESH UTTERANCE — full rewind, flush the stale audio",
                        silence_s, continuation_timeout_s());
            std::fflush(stdout);
        }

        // PING-PONG cross-slot continuation. The commit swap already handed this
        // utterance to the decode lane, so the tokens to preserve are in dec(),
        // not in the (fresh) listening slot. Hand the microphone back and resume
        // there — the single-slot behaviour, reached across a swap.
        // Only while the fresh slot has NOT opened an utterance of its own: once
        // the interleave has started one, the microphone has genuinely moved on.
        if (ping_pong_active() && cont && center_slice_available() &&
            dec().pause_pending && !s.utterance_open) {
            swap_slots();                  // the utterance's slot listens again
            SlotState& u = lis();
            resume_after_pause(u);
            last_rewind_keep_.store(static_cast<uint32_t>(u.pos), std::memory_order_release);
            std::printf("[Ping-Pong] SWAP BACK on barge-in: slot %d resumes LISTEN at "
                        "pos=%d (0 KV bytes moved)\n", u.seq_id, u.pos);
            std::fflush(stdout);
            return blackwell::EngineStatus::Success;
        }

        // CenterSlice mid-utterance resume: a short-pause barge-in continues the
        // SAME user turn, so the committed center tokens are real audio context
        // and must survive. Any tentative state above the pause checkpoint (edge
        // tokens, turn-close template, generated text) was already discarded by
        // the interrupted decode's resume_after_pause(); this call is its
        // idempotent twin for the decode-not-yet-started case. A full rewind to
        // the floor here would throw the utterance's audio away mid-sentence.
        if (s.utterance_open && center_slice_available() && cont) {  // latch, not the live toggle
            resume_after_pause(s);
            last_rewind_keep_.store(static_cast<uint32_t>(s.pos), std::memory_order_release);
            if (std::getenv("BLACKWELL_AV_DEBUG")) {
                std::printf("[center] slot %d barge-in resume: utterance continues at pos=%d\n",
                            s.seq_id, s.pos);
                std::fflush(stdout);
            }
            return blackwell::EngineStatus::Success;
        }

        uint32_t keep = effective_keep_tokens(cmd.keep_prompt_tokens);
        // Bounded-history floor: retained dialogue turns sit directly above the
        // system prefix and are committed context — a barge-in must not truncate
        // them (they would silently vanish until the next rebuild). In stateless
        // mode the base equals the system floor, so this clamp is a no-op there.
        const auto hist_floor =
            static_cast<uint32_t>(s.history_base_pos.load(std::memory_order_relaxed));
        if (keep < hist_floor) keep = hist_floor;
        last_rewind_keep_.store(keep, std::memory_order_release);
        std::printf("[KV CACHE INVALIDATION] Slot %d. Reason: speech-start full rewind "
                    "(fresh utterance after %.2f s of silence). pos %d -> %u (dropping %d "
                    "KV tokens; system floor=%u, history base=%u)\n",
                    s.seq_id, silence_s, s.pos, keep, s.pos - static_cast<int>(keep),
                    system_prefix_tokens(), hist_floor);
        std::fflush(stdout);
        s.pos = static_cast<int>(keep);
        // Full host-mirror reconciliation (Phase 0 truncate_kv), safe below the
        // engine's public API on the single engine-owning thread. The position is
        // LOCAL; the KV manager re-applies this slot's zone base.
        engine_->get_impl()->kv_mgr->rewind(s.seq_id, static_cast<int>(keep));
        // The KV is rewound to (at most) the frozen system prefix, so no audio soft-
        // tokens survive: drop the overlap-reconciliation / center-slice history too
        // (reset_history covers both), any outstanding pause-edge commit, and the
        // live utterance accumulators (a fresh utterance starts here).
        if (audio_pipeline_) audio_pipeline_->reset_history();
        s.pause_pending = false;
        reset_utterance(s);
        drop_swap_carry();   // stale acoustics: see drop_swap_carry

        // HARD AUDIO FLUSH: a fresh utterance starts from THIS moment's audio.
        // Everything still buffered in the ring is pre-speech-start material —
        // in auto mode the background noise accumulated since the last commit
        // (unbounded between utterances), in manual mode anything that leaked in
        // before the press — and encoding it makes the LLM hallucinate over
        // noise. Discarded HERE because this runs on the engine thread, the only
        // consumer allowed to move the ring's read cursor (SPSC contract). The
        // few ms of samples pushed between the trigger and this command
        // executing are dropped with the noise (the engine is idle at speech
        // start, so that window is command-latency-small). The mid-utterance
        // resume branch above deliberately does NOT flush: there the ring holds
        // the freshly resumed speech.
        if (cmd.stream != nullptr) {
            blackwell::bridge::AudioRingBuffer& ring = cmd.stream->ring;
            const std::size_t stale = ring.available_samples();
            if (stale != 0) {
                pcm_stage_.resize(stale);
                const std::size_t got = ring.read_samples(pcm_stage_.data(), stale);
                if (std::getenv("BLACKWELL_AV_DEBUG")) {
                    std::printf("[flush] speech start: discarded %zu stale PCM samples"
                                " (%.0f ms of pre-press audio)\n",
                                got, static_cast<double>(got) / 16.0);
                    std::fflush(stdout);
                }
            }
        }

        if (std::getenv("BLACKWELL_AV_DEBUG")) {
            std::printf("[kv-ckpt] barge-in rewind -> keep=%u (floor=%u)\n",
                        keep, system_prefix_tokens());
            std::fflush(stdout);
        }
        return blackwell::EngineStatus::Success;
    }

    // Speculative warm-prefill — the CenterSlice LIVE feed. While the user is
    // still speaking (throttled by warm_prefill_interval_ms), drain the buffered
    // PCM, recompute the utterance log-mel, and advance the sliding window by
    // whole hops, appending only the stable center tokens. This grows the KV
    // DURING speech, which is what keeps the encoder off the TTFT critical path.
    // Falls back to the documented no-op (Success, state machine keeps warming)
    // when the center-slice live path is not armed.
    blackwell::EngineStatus do_warm_prefill(const Command& cmd) override {
        SlotState& s = lis();   // warm hops always grow the LISTENING slot's zone
        // utterance_open = the mode latch: an utterance the center path opened
        // keeps hopping even if the UI toggled mid-speech (flip applies next turn).
        if (cmd.stream == nullptr || (!center_streaming_live() && !s.utterance_open))
            return blackwell::EngineStatus::Success;
        drain_stream_pcm(s, cmd.stream->ring);
        open_utterance_if_needed(s);
        const int before = s.pos;
        run_pending_center_hops(s, /*flush_tail=*/false);
        // Nothing is generating here (a decode owns the engine thread for its
        // whole duration), so this lane alone is live: Mode 1, prefill side.
        log_step_mode(select_mode(/*generating=*/false, /*audio_pending=*/s.pos > before));
        return blackwell::EngineStatus::Success;
    }

    // Commit + decode: run a REAL greedy-ish decode on the engine and stream each
    // detokenized piece through the sink, checking cancelled(gen) BEFORE every
    // token so a barge-in aborts within one token. The user turn is a placeholder
    // (the audio-derived transcript is the marked seam — see the header preamble);
    // everything downstream is the genuine GPU decode path.
    blackwell::EngineStatus do_commit_decode(const Command& cmd) override {
        // The VAD's stable boundary IS the moment the user stopped speaking: start
        // the silence clock here, before the (possibly multi-second) commit work,
        // so a barge-in arriving later measures the true gap (see is_continuation).
        mark_speech_end();

        // CENTER-SLICE LIVE PATH: the audio was already streamed into the KV by
        // the warm hops; this commit only flushes the tail, completes the phrase
        // (right-edge commit), closes the turn frame, and decodes. An OPEN
        // utterance always commits here regardless of the live toggle (the mode
        // latch — only the center path ever opens one).
        if (cmd.stream != nullptr && (center_streaming_live() || lis().utterance_open))
            return commit_center_decode(cmd);

        // WHOLE-UTTERANCE LIVE PATH: with an audio head + DSP bound, transcribe
        // the buffered utterance (the SAME encode->project->prefill_audio->decode
        // path the --wav mode proves) instead of the text placeholder below.
        // ROUTING TELEMETRY: taking this path means a FULL utterance re-encode +
        // batch prefill (the multi-second <|audio x188|> event) — say WHY the
        // fast path was not taken, so a misrouted commit can never hide.
        if (audio_head_loaded() && dsp_ != nullptr && cmd.stream != nullptr) {
            std::printf("[Prefill Route] whole-utterance FALLBACK: %s\n",
                        center_slice_available()
                            ? "center-slice armed but live toggle = Whole utterance"
                            : "center-slice plan NOT armed (launch --stream-mode center)");
            std::fflush(stdout);
            return commit_audio_decode(cmd);
        }

        // Frame a user turn + assistant cue through the checkpoint's chat template,
        // then prefill it. Cycle a few prompts so the live GUI shows varied real
        // model output rather than one repeated answer.
        static constexpr const char* kPrompts[] = {
            "Briefly greet the user in Russian and English.",
            "Say one short encouraging sentence in Russian.",
            "Translate 'good morning' into Russian and use it in a short greeting.",
        };
        const std::size_t idx =
            turn_counter_.fetch_add(1, std::memory_order_relaxed) % 3;

        std::vector<int> turn = tok_->encode_chat_message(
            blackwell::ChatMessage{"user", kPrompts[idx]});
        const std::vector<int> gen = tok_->encode_generation_prompt();
        turn.insert(turn.end(), gen.begin(), gen.end());

        SlotState& s = dec();
        int next = -1;
        const auto t_turn0 = std::chrono::steady_clock::now();  // placeholder TTFT clock
        for (const int id : turn) {
            if (s.pos >= max_context_ ||
                engine_->forward_status(id, s.pos, 0.0f, 1.0f, s.seq_id, &next) !=
                    blackwell::EngineStatus::Success) {
                finalize_turn(s, std::string(), /*completed=*/false);  // drop partial prefill
                clear_in_flight();
                return finish(cmd, 0);
            }
            ++s.pos;
        }

        // Decode the assistant turn, streaming real detokenized tokens. t_turn0
        // seeds the per-token clock, so the first [Decode] line reports the
        // prefill-to-first-token wall time (no VAD trigger on this text path).
        const TurnDecode d = decode_assistant_turn(s, cmd, next, t_turn0,
                                                   /*temperature=*/0.7f, /*top_p=*/0.9f);
        finalize_turn(s, d.reply, d.completed());
        clear_in_flight();
        return finish(cmd, d.emitted);
    }

    // Consume audio embeddings that the audio pipeline (Stream 1: WhisperEncoder
    // -> UltravoxProjector, src/audio) has staged into pp.slot(frame) as
    // [num_audio, hidden] soft-tokens. This is the CONSUMER edge of the
    // double-buffered async handoff:
    //
    //   1. pp.consumer_acquire(frame, 0) makes the engine's own (default) stream
    //      WAIT on the producer's ready event -- pure cudaStreamWaitEvent, no host
    //      sync -- so Stream 1 can already be encoding the NEXT frame.
    //   2. Each embedding row is injected into the residual stream (d_X_accum) and
    //      prefilled into the KV via the white-box step_* sweep, exactly as the
    //      injected-embedding path (tests/integration/test_llama8b_fp8_integration).
    //      The engine's public API and decode loop are UNTOUCHED (hard rule).
    //   3. pp.consumer_release(frame, 0) frees the slot for the producer (frame+2).
    //
    // Returns the decode position after the audio block; the caller then decodes
    // the assistant turn from here with forward_status. NOTE: this is wired and
    // unit-tested at the buffer/handoff level (tests/integration/
    // test_audio_pingpong_pipeline), but not yet driven from the live UI loop --
    // the remaining seam is the DSP log-mel -> pipeline feed in main.cpp.
    int prefill_audio_embeddings(SlotState& s, blackwell::audio::PingPongAudioBuffer& pp,
                                 long long frame, int num_audio) {
        auto* core = engine_->get_impl();
        const int hidden = static_cast<int>(core->m_config.hidden_dim);
        const int num_layers = static_cast<int>(core->m_config.num_layers);

        pp.consumer_acquire(frame, /*engine default stream=*/nullptr);

        for (int a = 0; a < num_audio && s.pos < max_context_; ++a, ++s.pos) {
            CUDA_CHECK_THROW(cudaMemcpyAsync(
                core->d_X_accum, pp.slot(frame) + static_cast<size_t>(a) * hidden,
                static_cast<size_t>(hidden) * sizeof(float),
                cudaMemcpyDeviceToDevice, /*stream 0*/ nullptr));
            // Latches this slot's KV zone for the layer sweep below (the local pos
            // is what RoPE rotates by; the manager adds the zone base).
            core->kv_mgr->prepare_decode_step(s.seq_id, s.pos);

            bool ok = true;
            for (int l = 0; l < num_layers && ok; ++l) {
                using S = blackwell::EngineStatus;
                ok = core->step_attention_norm(l) == S::Success
                  && core->step_attention_qkv_projections(l) == S::Success
                  && core->step_attention_math(l, s.pos) == S::Success
                  && core->step_attention_out(l) == S::Success
                  && core->step_mlp_norm(l) == S::Success
                  && core->step_mlp_projections(l) == S::Success
                  && core->step_mlp_out(l) == S::Success;
            }
            // NO step_final_ops(): see inject_embedding_rows. An audio soft-token
            // exists to populate the KV; nothing ever samples from it.
            if (!ok) break;
        }

        pp.consumer_release(frame, /*stream 0*/ nullptr);
        return s.pos;
    }

    // Inject `count` projector soft-token rows starting at d_embeds[start_row] into
    // the KV via the white-box step_* sweep, advancing pos. d_embeds is the audio-
    // stream projector output; the caller must have synchronized that stream first.
    // Returns Success, or the first failing step's status.
    blackwell::EngineStatus inject_embedding_rows(SlotState& s, const float* d_embeds,
                                                  int start_row, int count) {
        auto* core = engine_->get_impl();
        const int hidden = static_cast<int>(core->m_config.hidden_dim);
        const int num_layers = static_cast<int>(core->m_config.num_layers);
        for (int a = 0; a < count && s.pos < max_context_; ++a, ++s.pos) {
            CUDA_CHECK_THROW(cudaMemcpyAsync(
                core->d_X_accum,
                d_embeds + static_cast<size_t>(start_row + a) * hidden,
                static_cast<size_t>(hidden) * sizeof(float),
                cudaMemcpyDeviceToDevice, /*stream 0*/ nullptr));
            // Latches this slot's KV zone for the layer sweep (local pos in, zone
            // base applied inside the manager).
            core->kv_mgr->prepare_decode_step(s.seq_id, s.pos);
            using S = blackwell::EngineStatus;
            bool ok = true;
            for (int l = 0; l < num_layers && ok; ++l) {
                ok = core->step_attention_norm(l) == S::Success
                  && core->step_attention_qkv_projections(l) == S::Success
                  && core->step_attention_math(l, s.pos) == S::Success
                  && core->step_attention_out(l) == S::Success
                  && core->step_mlp_norm(l) == S::Success
                  && core->step_mlp_projections(l) == S::Success
                  && core->step_mlp_out(l) == S::Success;
            }
            // NO step_final_ops(). An audio soft-token exists ONLY to populate the
            // KV — nothing ever samples from it (the turn's first decode token is
            // sampled by the gen-cue forward that follows the audio block). Running
            // it would add a final RMSNorm plus the lm_head GEMV per row, and the
            // lm_head is the single largest weight read in the model: [vocab,
            // hidden] = 128256 x 4096 half == ~1.05 GB streamed from VRAM, PER ROW.
            // This is the same saving run_token's want_logits=false prefill path
            // already takes for prompt tokens; the audio sweep just never had it.
            //
            // Side effect worth knowing: d_logits is consequently NOT clobbered by
            // an audio row any more (see the Mode 2 isolation test's note).
            if (!ok) return S::CudaRuntimeError;
            ++s.audio_rows;   // audio-loss accounting (see log_commit_audio)
        }
        return blackwell::EngineStatus::Success;
    }

    // One streaming hop with DYNAMIC OVERLAP RECONCILIATION. d_mel is [num_mel_bins,
    // mel_frames] for the CURRENT sliding window. Encode+project the window, compare
    // its overlapping prefix against the injected history, and either:
    //   * divergence -> kv_cache_rollback(rewind_to_pos) then re-inject the corrected
    //     overlap tail + the new hop (from refill_from), or
    //   * stable     -> inject only the tail delta (hop_tokens).
    // Then record what was committed. Returns pos after the hop. Engine thread only;
    // no-op reconcile (plan disabled) degenerates to Phase-1 tail-slicing.
    int prefill_audio_hop(SlotState& s, const float* d_mel, int mel_frames,
                          int mel_frame_offset = 0) {
        const auto win = audio_pipeline_->encode_project_window(d_mel, mel_frames,
                                                               mel_frame_offset);
        // The projector ran on the audio stream. This path KEEPS the host-side
        // sync (Phase 4 only replaced the CenterSlice one): reconcile() below does
        // a blocking D2H of the overlap and compares it on the CPU, so the host
        // genuinely has to wait here — an event gate orders streams, not the host.
        // The audio stream is non-blocking, so this sync is also what makes the
        // projector output visible to the stream-0 injection further down.
        CUDA_CHECK_THROW(cudaStreamSynchronize(audio_pipeline_->audio_stream()));

        const auto& plan = engine_->get_impl()->m_runtime.audio_streaming;
        // Cold start (no injected history yet): seed the ENTIRE window -- there is no
        // overlap to reconcile, and injecting only the tail delta would drop the
        // window's leading context. Subsequent hops append deltas / reconcile.
        const bool cold = audio_pipeline_->history_size() == 0;
        const blackwell::audio::ReconciliationPlan rec =
            cold ? blackwell::audio::ReconciliationPlan{}
                 : audio_pipeline_->reconcile(win.embeds, win.num_tokens);

        int start_row = 0, count = win.num_tokens;
        if (cold) {
            start_row = 0;
            count     = win.num_tokens;
        } else if (rec.diverged) {
            kv_cache_rollback(s, {rec.rewind_to_pos, s.verified_prompt_tokens},
                              "reconcile divergence (overlap cosine below threshold)");
            start_row = rec.refill_from;
            count     = win.num_tokens - rec.refill_from;
        } else {
            const int hop = plan.hop_tokens > 0 ? plan.hop_tokens : win.num_tokens;
            start_row = std::max(0, win.num_tokens - hop);
            count     = win.num_tokens - start_row;
        }

        const int hidden = static_cast<int>(engine_->get_impl()->m_config.hidden_dim);
        const int inject_pos = s.pos;
        inject_embedding_rows(s, win.embeds, start_row, count);
        audio_pipeline_->record_injected(
            win.embeds + static_cast<size_t>(start_row) * hidden, inject_pos, count);

        if (std::getenv("BLACKWELL_AV_DEBUG")) {
            if (rec.diverged)
                std::printf("[reconcile] divergence: rollback pos=%d, refill %d row(s) "
                            "(window %d tok) -> pos=%d\n",
                            rec.rewind_to_pos, count, win.num_tokens, s.pos);
            else
                std::printf("[reconcile] stable: appended delta %d row(s) (window %d tok) "
                            "-> pos=%d\n", count, win.num_tokens, s.pos);
            std::fflush(stdout);
        }
        return s.pos;
    }

    // ---- CenterSlice streaming (append-only during speech) -----------------------
    // One hop: encode+project the window, then inject ONLY the new stable center
    // rows (the pipeline drops both CNN-distorted edges and tracks the absolute
    // committed count). No cosine checks, no rollbacks — pos only moves forward
    // while speech is active. Engine thread only.
    int prefill_audio_center_hop(SlotState& s, const float* d_mel, int mel_frames,
                                 int mel_frame_offset) {
        const auto slice = audio_pipeline_->center_hop(d_mel, mel_frames, mel_frame_offset);
        // PHASE 4 — EVENT-GATED, NOT HOST-BLOCKED. The hop is enqueued on the audio
        // stream and the injection below runs on stream 0; ordering them with an
        // event instead of cudaStreamSynchronize keeps the host free and lets the
        // encoder start the NEXT window while this one is being injected. Called
        // unconditionally (even for an empty slice) because it also orders the
        // caller's next H2D into d_window_stage_ after this hop's read of it.
        audio_pipeline_->gate_consumer(/*stream 0*/ nullptr);
        if (slice.count > 0) {
            inject_embedding_rows(s, slice.embeds, slice.start_row, slice.count);
            // Consumer done with last_window_: let the next hop overwrite it.
            audio_pipeline_->release_window(/*stream 0*/ nullptr);
            // Visible proof the incremental path is alive DURING speech: if these
            // lines are absent before a commit, the commit will be a full re-prefill.
            std::printf("[Warm Hop] slot %d: +%d center token(s) (utterance committed: %d)"
                        " -> pos=%d\n", s.seq_id, slice.count,
                        audio_pipeline_->center_committed(), s.pos);
            std::fflush(stdout);
        } else if (std::getenv("BLACKWELL_AV_DEBUG")) {
            std::printf("[center] hop: window not grown yet (committed=%d, pos=%d)\n",
                        audio_pipeline_->center_committed(), s.pos);
            std::fflush(stdout);
        }
        return s.pos;
    }

    // Overload keeping the historical signature (listening slot), so white-box
    // consumers that drive one utterance at a time need not name a slot.
    int prefill_audio_center_hop(const float* d_mel, int mel_frames, int mel_frame_offset) {
        return prefill_audio_center_hop(lis(), d_mel, mel_frames, mel_frame_offset);
    }

    // VAD pause: capture the KV checkpoint, then commit the withheld right-edge
    // tokens to complete the phrase (they were persisted by the last hop — zero
    // encoder work here). If speech resumes before the turn finalizes,
    // resume_after_pause() undoes exactly this commit. pause_pending arms even
    // when the edge slice is empty: everything the caller prefills ABOVE the
    // checkpoint (turn-close template + generated tokens) is tentative until the
    // turn finalizes, and a resume must discard it either way. Engine thread only.
    int commit_audio_right_edge(SlotState& s) {
        s.pause_cp = kv_cache_checkpoint(s);
        s.pause_pending = true;
        const auto slice = audio_pipeline_->commit_pending_edge();
        if (slice.count > 0) {
            // Same persisted window, same gate: no encoder work runs here, but the
            // rows were written by the last hop on the audio stream, and this
            // injection reads them on stream 0.
            audio_pipeline_->gate_consumer(/*stream 0*/ nullptr);
            inject_embedding_rows(s, slice.embeds, slice.start_row, slice.count);
            audio_pipeline_->release_window(/*stream 0*/ nullptr);
        }
        if (std::getenv("BLACKWELL_AV_DEBUG")) {
            std::printf("[center] slot %d pause: committed %d edge row(s) -> pos=%d\n",
                        s.seq_id, slice.count, s.pos);
            std::fflush(stdout);
        }
        return s.pos;
    }

    // Historical signature (listening slot) — see prefill_audio_center_hop.
    int commit_audio_right_edge() { return commit_audio_right_edge(lis()); }

    // Speech resumed after a pause-commit (barge-in / micro-pause): pointer-only
    // rollback of the tentative edge tokens (pos -= K; truncate_kv is a no-op for
    // the resident model — 0 ms of GPU compute) and un-commit the pipeline's
    // counter, so the next hop overwrites the edge region with fresh,
    // context-complete center tokens. Idempotent. Engine thread only.
    void resume_after_pause(SlotState& s) {
        if (!s.pause_pending) return;
        s.pause_pending = false;
        kv_cache_rollback(s, s.pause_cp,
                          "barge-in resume (pointer-only: tentative edge/template/"
                          "generated tokens dropped, center tokens KEPT)");
        audio_pipeline_->uncommit_pending_edge();
        if (std::getenv("BLACKWELL_AV_DEBUG")) {
            std::printf("[center] slot %d resume: edge un-committed -> pos=%d "
                        "(committed=%d)\n",
                        s.seq_id, s.pos, audio_pipeline_->center_committed());
            std::fflush(stdout);
        }
    }

    // Historical signature (listening slot) — see prefill_audio_center_hop.
    void resume_after_pause() { resume_after_pause(lis()); }

    // ---- Phase 6a: the acoustic swap carry-over (RAW PCM) --------------------

    // Snapshot the last swap_carry_ms() of the committed utterance's PCM, so the
    // slot about to take the microphone can start with real acoustic left context
    // instead of cold. Call at the commit, while `s` still holds the utterance
    // and BEFORE the swap.
    //
    // Samples, not soft tokens: see set_swap_carry_ms for why the encoder must
    // build the boundary rows itself. That also makes this trivially safe — a
    // host-side copy of a few thousand floats, no stream, no event, no device
    // buffer lifetime to reason about.
    void capture_swap_carry(const SlotState& s) {
        carry_pcm_.clear();
        // Only across a genuine handover. In single-slot mode the panel's knob is
        // disabled, so carrying anyway would be a feature running behind a
        // greyed-out control — and the same slot's next utterance is a different
        // situation from a zone that has never heard this speaker's phrase.
        if (!ping_pong_active() || dsp_ == nullptr) return;
        const int ms = swap_carry_ms();
        if (ms <= 0 || s.utterance_pcm.empty()) return;

        const std::size_t want =
            static_cast<std::size_t>(ms) *
            static_cast<std::size_t>(dsp_->config().sample_rate) / 1000u;
        const std::size_t take = std::min(want, s.utterance_pcm.size());
        carry_pcm_.assign(s.utterance_pcm.end() - static_cast<std::ptrdiff_t>(take),
                          s.utterance_pcm.end());

        std::printf("[Swap Carry] slot %d: captured the last %.0f ms of PCM (%zu "
                    "samples) as acoustic context for the next utterance\n",
                    s.seq_id,
                    static_cast<double>(take) * 1000.0 / dsp_->config().sample_rate,
                    take);
        std::fflush(stdout);
    }

    // Seed a FRESH utterance's accumulator with the carried samples, so the very
    // first encoder window spans [carried context | new speech] and the boundary
    // rows are built with the receptive field they are supposed to have. Called
    // when the listening slot's buffer is empty and its first real samples are
    // about to land; consumed exactly once.
    //
    // The carried samples are ordinary utterance PCM from here on — they are
    // encoded, hopped and injected exactly like the rest, which is the whole
    // point. `carry_samples` only records how much of the front is context, for
    // the accounting readout.
    void seed_swap_carry(SlotState& s) {
        if (carry_pcm_.empty() || !s.utterance_pcm.empty()) return;
        s.utterance_pcm = carry_pcm_;
        s.carry_samples = carry_pcm_.size();
        carry_pcm_.clear();
        publish_listen_buffered(s.utterance_pcm.size());
        std::printf("[Swap Carry] slot %d: seeded the new utterance with %.0f ms of "
                    "carried audio (the encoder sees one continuous signal)\n",
                    s.seq_id,
                    dsp_ != nullptr
                        ? static_cast<double>(s.carry_samples) * 1000.0 /
                              dsp_->config().sample_rate
                        : 0.0);
        std::fflush(stdout);
    }

    // Drop an unconsumed carry. The fresh-utterance full rewind exists precisely
    // to flush audio that is no longer part of what the user is saying, and after
    // a gap longer than the continuation window that includes the carried tail:
    // prepending seconds-old acoustics to a new thought is worse than starting
    // cold, which is the one thing the carry-over is meant to avoid.
    void drop_swap_carry() noexcept { carry_pcm_.clear(); }

private:
    // Emit the final callback (clean supersede or cap/fault both report OK to the
    // stream) and return Success — a barge-in is not an error.
    blackwell::EngineStatus finish(const Command& cmd, int emitted) {
        cmd.sink.emit("", emitted, /*is_final=*/1, BRIDGE_OK);
        return blackwell::EngineStatus::Success;
    }

    // ---- degenerate-loop guards (the GPU's seatbelt) --------------------------
    // Live testing found the 8B backbone falling into exact phrase loops in a
    // quiet room, cooking the GPU for 2000+ tokens and pinning the pipeline in
    // DECODE_TRANSLATING for over a minute. Two INDEPENDENT brakes, because
    // either one alone can be defeated:
    //   * kRepetitionPenalty shapes the logits (in the sampler, before argmax /
    //     top-p) so an exact repeat becomes strictly less likely — this breaks
    //     the loop mathematically rather than just truncating it;
    //   * kMaxGeneratedTokens is the hard ceiling for when it does not. Hitting
    //     it force-closes the turn CLEANLY (counts as completed -> finalize_turn
    //     emits the EOT / stateless flush), so the pipeline returns to IDLE and
    //     the next utterance is a normal fresh start, not a wedged state.
    // The penalty window is per TURN and rolling: a penalty that leaked across
    // utterances would suppress legitimately repeated words forever, and an
    // unbounded window would suppress common words within one long reply.
    static constexpr float kRepetitionPenalty  = 1.15f;
    static constexpr int   kMaxGeneratedTokens = 256;
    static constexpr int   kRepetitionWindow   = 64;

protected:
    // TurnDecode + decode_assistant_turn are protected, not private, for the same
    // reason the slot state is (see the state block): the Tier-2 tests drive the
    // REAL decode loop — including its Mode 2 interleave — on the engine thread
    // rather than reimplementing it, which is the only way an interference test
    // proves anything about the shipping path.

    // What a decode loop produced. `completed` deliberately treats a max-token or
    // context-cap stop as CLEAN: only a barge-in or an engine fault leaves the
    // turn unusable.
    struct TurnDecode {
        std::string reply;
        int  emitted = 0;
        bool interrupted = false;   // barge-in superseded this generation
        bool faulted = false;       // run_token / sampling reported != Success
        bool completed() const noexcept { return !interrupted && !faulted; }
    };

    // THE decode loop — one implementation behind every live commit path
    // (center-slice, whole-utterance, text placeholder), so the guards above can
    // never drift between them. `first_token` is the token the prefill's last
    // forward_status already sampled; t_start seeds the per-token clock (the VAD
    // trigger on the audio paths), so the first [Decode] line reports true TTFT.
    // Engine thread only; advances pos.
    TurnDecode decode_assistant_turn(SlotState& s, const Command& cmd, int first_token,
                                     std::chrono::steady_clock::time_point t_start,
                                     float temperature, float top_p) {
        TurnDecode out;
        int next = first_token;
        const char* stop_reason = "max length hit (context budget)";
        reset_repetition_window();
        // Publish this turn's progress for the generation-aware VAD: the audio
        // thread reads it (and only it) to decide whether a silence flush may
        // preempt this turn. Reset per turn — the limit is per generation.
        live_decode_tokens_.store(0, std::memory_order_release);
        auto t_tok = t_start;
        while (s.pos < max_context_) {
            if (cancelled(cmd.gen)) {                              // wait-free barge-in
                out.interrupted = true;
                stop_reason = "barge-in detected (gen superseded)";
                break;
            }
            {   // telemetry: EVERY produced token, stop/special tokens included
                const auto now = std::chrono::steady_clock::now();
                log_decode_token(next,
                                 std::chrono::duration<double, std::milli>(now - t_tok).count());
                t_tok = now;
            }
            if (tok_->is_stop(next)) { stop_reason = "EOT token reached"; break; }
            // Checked AFTER the stop test so a natural EOT landing exactly on the
            // cap is still reported as an EOT, and BEFORE emitting so the turn
            // ends at exactly kMaxGeneratedTokens streamed tokens.
            if (out.emitted >= kMaxGeneratedTokens) {
                stop_reason = "Max turn tokens reached";
                break;
            }
            const std::string piece = tok_->decode(next, /*render_special=*/false);
            if (!piece.empty()) {
                cmd.sink.emit(piece.c_str(), out.emitted, /*is_final=*/0, BRIDGE_OK);
                out.reply += piece;
            }
            ++out.emitted;
            live_decode_tokens_.store(out.emitted, std::memory_order_release);
            push_repetition_token(next);   // this turn's rolling penalty window
            if (decode_step(s, next, s.pos, temperature, top_p, &next) !=
                blackwell::EngineStatus::Success) {
                out.faulted = true;
                stop_reason = "engine fault (run_token/sample != Success)";
                break;
            }
            ++s.pos;

            // ---- MODE 2: the listening lane, between decode tokens ------------
            // Sequential by design (one engine thread): the generation keeps the
            // GPU and yields only when a whole hop of audio has landed in the
            // OTHER zone. This is what "listen while translating" means here —
            // the user's next sentence is encoded into slot B's KV as they speak,
            // instead of sitting in the ring until this decode finishes.
            const bool prefilled = run_listen_lane(cmd);
            log_step_mode(select_mode(/*generating=*/true, prefilled));
        }
        log_decode_stop(stop_reason, s.pos, out.emitted);
        return out;
    }

private:
    // One PENALIZED decode step. Mirrors BlackwellEngine::forward_status — the
    // same run_token then sample_top_p pair — but shapes the logits with this
    // turn's repetition window in between. The engine's public API and its own
    // decode path stay UNTOUCHED (hard rule): the extra stage sits between two
    // calls the white-box tier already owns, exactly like the step_* audio
    // injection sweep above. RUNTIME error tier: noexcept, reports by status.
    blackwell::EngineStatus decode_step(const SlotState& s, int token_id, int pos,
                                        float temperature, float top_p,
                                        int* out_token) noexcept {
        auto* core = engine_->get_impl();
        try {
            const blackwell::EngineStatus st =
                core->run_token(token_id, pos, s.seq_id);
            if (st != blackwell::EngineStatus::Success) return st;
            launch_repetition_penalty_kernel(
                core->d_logits, core->m_config.vocab_size, d_penalty_ids_,
                std::min(penalty_count_, kRepetitionWindow), kRepetitionPenalty);
            *out_token = sample_top_p(core->d_logits, core->m_config.vocab_size,
                                      temperature, top_p);
            return blackwell::EngineStatus::Success;
        } catch (...) {
            // The decode hot loop never unwinds (hybrid error doctrine): the only
            // throwing callee is sample_top_p's scratch alloc / copy-back.
            return blackwell::EngineStatus::CudaRuntimeError;
        }
    }

    // Arm an empty penalty window for a new turn (lazily allocating the device
    // ring on first use). NOTHING here may throw: an exception escaping the
    // decode path skips finish()/clear_in_flight() and wedges the pipeline in
    // DECODE_TRANSLATING — the exact failure these guards exist to prevent. On a
    // failed allocation the penalty is simply off for the session (count()==0
    // makes push/launch no-ops); the hard token cap still holds the line.
    void reset_repetition_window() noexcept {
        penalty_count_ = 0;
        try {
            if (d_penalty_ids_.count() != static_cast<std::size_t>(kRepetitionWindow))
                d_penalty_ids_.allocate(static_cast<std::size_t>(kRepetitionWindow));
            penalty_ids_host_.assign(static_cast<std::size_t>(kRepetitionWindow), -1);
        } catch (...) {
            // allocate() reset the buffer before failing, so count() == 0 holds.
        }
    }

    // Record one generated id into the rolling window: a 4-byte H2D copy per
    // token (~microseconds against a ~30 ms decode step). Synchronous on purpose
    // — the source is a host member, and an async copy would race the next write.
    // A failed copy only weakens the penalty for one token; see above for why it
    // must not throw.
    void push_repetition_token(int token_id) noexcept {
        if (d_penalty_ids_.count() == 0) return;
        const std::size_t slot =
            static_cast<std::size_t>(penalty_count_ % kRepetitionWindow);
        penalty_ids_host_[slot] = token_id;
        if (cudaMemcpy(d_penalty_ids_.get() + slot, &penalty_ids_host_[slot],
                       sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess)
            return;
        ++penalty_count_;
    }

protected:
    // ---- raw decode telemetry (stdout diagnostics for the TRANSLATION stall) --
    // One line per generated token. The text is SPECIAL-rendered so invisible
    // tokens (<|eot_id|>, headers, hallucinated specials) are identifiable —
    // the piece the sink streams stays render_special=false as before. dt_ms is
    // the time this token took to produce; the FIRST token's clock is seeded at
    // the VAD trigger, so its line reports the true wall-clock TTFT.
    // Virtual + protected: this is the ONE hook called exactly once per produced
    // token with the RAW id, which makes it the natural seam for a Tier-2 test to
    // capture the generated sequence without reimplementing the decode loop.
    virtual void log_decode_token(int token_id, double dt_ms) {
        std::printf("[Decode] TokenID: %d | String: '%s' | Time: %.1f ms\n", token_id,
                    tok_->decode(token_id, /*render_special=*/true).c_str(), dt_ms);
        std::fflush(stdout);
    }

private:
    static void log_decode_stop(const char* reason, int pos, int emitted) {
        std::printf("[Decode Stop] Reason: %s (pos=%d, emitted=%d)\n", reason, pos, emitted);
        std::fflush(stdout);
    }

    // ---- bounded-history internals (engine thread only) -----------------------

    // Headroom the NEXT turn needs below max_context_: <=188 audio soft-tokens
    // (30 s), the template framing, and a decode budget. Crossing it triggers the
    // amortized history rebuild.
    static constexpr int kTurnHeadroomTokens = 320;

    // The decode loop breaks on is_stop BEFORE forwarding the stop token, so the
    // assistant turn is still open in the KV; feed one <|eot_id|> to close it.
    void close_assistant_turn(SlotState& s) {
        int next = -1;
        for (const int id : tok_->encode("<|eot_id|>", /*add_special=*/false)) {
            if (s.pos >= max_context_) break;
            if (engine_->forward_status(id, s.pos, 0.0f, 1.0f, s.seq_id, &next) !=
                blackwell::EngineStatus::Success)
                break;
            ++s.pos;
        }
    }

    // Recover the user-side text from the model's reply. Tolerates EVERY task
    // mode's tag set (see expected_output_format): "[Speech] X | [Translation] Y",
    // a bare "[Speech] X", or a translation-only reply with no transcript to
    // recover. Anything that does not match degrades to an "(audio)" placeholder
    // user turn rather than poisoning the retained history with the model's
    // formatting noise.
    std::vector<int> encode_history_turn(const std::string& reply) const {
        auto trim = [](const std::string& s) {
            const auto b = s.find_first_not_of(" \t\r\n");
            const auto e = s.find_last_not_of(" \t\r\n");
            return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
        };
        std::string user_text = "(audio)";
        constexpr const char* kSpeech = "[Speech]";
        const auto sp = reply.find(kSpeech);
        if (sp != std::string::npos) {
            const auto beg = sp + std::char_traits<char>::length(kSpeech);
            // The transcript runs to the translation separator, or to the end of
            // the reply in transcribe-only mode.
            const auto cut = reply.find(" | [Translation]", beg);
            const std::string t =
                trim(cut == std::string::npos ? reply.substr(beg)
                                              : reply.substr(beg, cut - beg));
            if (!t.empty()) user_text = t;
        }
        const std::string turn =
            std::string(kUserHeader) + user_text + "<|eot_id|>" +
            "<|start_header_id|>assistant<|end_header_id|>\n\n" + reply + "<|eot_id|>";
        return tok_->encode(turn, /*add_special=*/false);
    }

    // The amortized rebuild: rollback to the frozen system floor, then re-prefill
    // ONLY the retained text turns. Costs one forward_status per retained token
    // (<= the budget), which is why finalize_turn defers it until the context
    // headroom demands it.
    void rebuild_history_kv(SlotState& s) {
        const bool dbg = std::getenv("BLACKWELL_AV_DEBUG") != nullptr;
        const int floor = static_cast<int>(system_prefix_tokens());
        kv_cache_rollback(s, {floor, s.verified_prompt_tokens},
                          "bounded-history KV rebuild (context headroom exhausted)");
        if (audio_pipeline_) audio_pipeline_->reset_history();
        int next = -1;
        for (const TurnRecord& t : s.turn_history) {
            for (const int id : t.ids) {
                if (s.pos >= max_context_) break;
                if (engine_->forward_status(id, s.pos, 0.0f, 1.0f, s.seq_id, &next) !=
                    blackwell::EngineStatus::Success)
                    break;
                ++s.pos;
            }
        }
        s.history_base_pos.store(s.pos, std::memory_order_relaxed);
        if (dbg) {
            std::printf("[context] slot %d history rebuild: %zu turn(s), %zu text tok "
                        "-> base=%d\n", s.seq_id, s.turn_history.size(),
                        s.history_text_tokens, s.pos);
            std::fflush(stdout);
        }
    }

    // ---- CenterSlice LIVE internals (engine thread only) -----------------------

    // The encoder's positional-embedding ceiling: mel frames beyond 30 s cannot be
    // encoded at their true absolute offset, so the hop driver stops there (the
    // whole-utterance path has the same 30 s cap).
    static constexpr int kMaxUtteranceMelFrames = 3000;

    // Is the append-only live path selected RIGHT NOW? Static capability
    // (center_slice_available) AND the UI's live toggle. Callers that may run
    // mid-utterance must OR this with utterance_open (the mode latch): an open
    // utterance always finishes on the center path that started it, so a live
    // flip applies from the next utterance and can never corrupt an open turn.
    bool center_streaming_live() const {
        return center_slice_available() &&
               live_center_.load(std::memory_order_acquire);
    }

    // ---- ping-pong handoff + the interleaved listening lane -------------------

    // Ready the slot that has just been handed the microphone. Its system prefix
    // was prefilled at startup and is never touched, so there is nothing to
    // rebuild: this only drops the residue of the turn it generated previously
    // (pointer-only — the zone is position-addressed and overwritten in place)
    // and clears its utterance accumulators.
    //
    // Deliberately does NOT reset audio_pipeline_: the outgoing slot's
    // center-slice state must survive until fresh audio actually arrives, so a
    // continuation barge-in can still resume the utterance that was just handed
    // off. open_utterance_if_needed owns that reset.
    void prepare_listening_slot() {
        SlotState& n = lis();
        const int base = n.history_base_pos.load(std::memory_order_relaxed);
        if (n.pos > base) {
            kv_cache_rollback(n, {base, n.verified_prompt_tokens},
                              "ping-pong handoff (clearing the incoming listening slot)");
        }
        reset_utterance(n);
        n.pause_pending = false;
    }

    // Would the listening lane do real GPU work right now? A pure arithmetic
    // check on buffered samples: run_pending_center_hops is a no-op until a whole
    // hop of audio has landed, and calling it anyway would still pay for a full
    // utterance log-mel on the CPU. This is what keeps Mode 2 from stealing the
    // decode lane's cadence — a hop needs hop_tokens x 160 ms of speech, i.e.
    // tens of decode tokens' worth of wall time.
    bool listen_lane_has_work(const SlotState& s) const {
        if (!ping_pong_active() || dsp_ == nullptr || !center_streaming_live())
            return false;
        const auto& plan = engine_->get_impl()->m_runtime.audio_streaming;
        const int W   = plan.window_tokens * blackwell::audio::kMelFramesPerSoftToken;
        const int hop = plan.hop_tokens    * blackwell::audio::kMelFramesPerSoftToken;
        const int need_frames = (s.streamed_mel_end == 0) ? W : s.streamed_mel_end + hop;
        const auto need_samples =
            static_cast<std::size_t>(need_frames) * dsp_->config().hop_length;
        return s.utterance_pcm.size() >= need_samples;
    }

    // ONE step of the listening lane, run between decode tokens (Mode 2). Draining
    // the ring here is safe and correct: the engine thread is its only consumer
    // (SPSC), and audio moved into the slot is still discarded by a later
    // speech-start rewind, which clears the accumulator too. Returns true if the
    // lane actually prefilled — i.e. this step really was Mode 2.
    bool run_listen_lane(const Command& cmd) {
        if (!ping_pong_active()) return false;
        SlotState& n = lis();
        // A speech onset arrived while we were decoding (non-preempting barge-in).
        // Everything this lane buffered BEFORE it is room tone accumulated during
        // the translation, and feeding that to the model is how it learns to
        // hallucinate over noise — so drop it and start the utterance at the
        // onset. This is the ONLY place the epoch is consumed; missing several
        // bumps between two checks is harmless (the reset is idempotent), which
        // is why a monotone counter and not a queue.
        const uint64_t reset = listen_reset_epoch();
        if (reset != listen_reset_seen_) {
            listen_reset_seen_ = reset;
            discard_listening_utterance(n, "background-listening speech onset "
                                           "(dropping pre-onset room tone)");
        }
        if (cmd.stream != nullptr) drain_stream_pcm(n, cmd.stream->ring);
        if (!listen_lane_has_work(n)) return false;
        open_utterance_if_needed(n);
        run_pending_center_hops(n, /*flush_tail=*/false);
        return true;
    }

    // Throw away the listening slot's in-flight utterance: its KV above the slot's
    // own base, its accumulated PCM, and its open-turn latch. Touches ONLY that
    // slot — the generating slot's zone is physically unreachable from here, which
    // is exactly what makes this safe to do mid-decode.
    void discard_listening_utterance(SlotState& n, const char* reason) {
        const int base = n.history_base_pos.load(std::memory_order_relaxed);
        if (n.pos > base) kv_cache_rollback(n, {base, n.verified_prompt_tokens}, reason);
        reset_utterance(n);
        n.pause_pending = false;
    }

    // Publish + log the 2-lane state machine's mode. EDGE-TRIGGERED: one line per
    // transition, not per token — the decode loop already emits a [Decode] line
    // per token, and it is the transitions that the state machine is judged on.
    // The row counts are the step's lane widths: the decode lane is always
    // exactly 1 text token, the prefill lane exactly one hop of audio soft-tokens.
    void log_step_mode(StepMode m) {
        last_step_mode_.store(static_cast<int>(m), std::memory_order_release);
        if (m == last_logged_mode_) return;
        last_logged_mode_ = m;

        const bool decoding  = (m == StepMode::DecodeOnly || m == StepMode::Dual);
        const bool prefilling = (m == StepMode::PrefillOnly || m == StepMode::Dual);
        int hop_rows = 0;
        if (prefilling && engine_ != nullptr)
            hop_rows = engine_->get_impl()->m_runtime.audio_streaming.hop_tokens;

        std::printf("[Step] %s | decode=slot %d (pos %d, %d text row) | "
                    "listen=slot %d (pos %d, %d audio row%s)\n",
                    step_mode_name(m), dec().seq_id, dec().pos, decoding ? 1 : 0,
                    lis().seq_id, lis().pos, hop_rows, hop_rows == 1 ? "" : "s");
        std::fflush(stdout);
    }

    // Move every sample buffered in the ring into the slot's utterance accumulator.
    void drain_stream_pcm(SlotState& s, blackwell::bridge::AudioRingBuffer& ring) {
        const std::size_t avail = ring.available_samples();
        if (avail == 0) return;
        // THE CARRY-OVER SEAM: the listening slot's first samples of a fresh
        // utterance land on top of the previous utterance's tail, not on an empty
        // buffer. Here and not at open_utterance_if_needed because this is the
        // one place a slot's audio actually begins — it covers the post-swap
        // start and the post-listen-reset restart identically.
        if (&s == &lis()) seed_swap_carry(s);
        const std::size_t old = s.utterance_pcm.size();
        s.utterance_pcm.resize(old + avail);
        const std::size_t got = ring.read_samples(s.utterance_pcm.data() + old, avail);
        s.utterance_pcm.resize(old + got);
        if (&s == &lis()) publish_listen_buffered(s.utterance_pcm.size());
    }

    // Republish the listening lane's buffered depth for the audio thread. The
    // accumulator itself is a std::vector the engine thread resizes, so the VAD
    // thread may not touch it — this atomic is the only view it gets, and the
    // only reason it needs one is the deferral's saturation guard.
    void publish_listen_buffered(std::size_t samples) noexcept {
        listen_buffered_samples_.store(samples, std::memory_order_release);
    }

    // First audio of an utterance: prefill the user header (with the CURRENT
    // forced-language instruction) so the streamed soft-tokens land inside a
    // template-valid user turn. Idempotent per utterance.
    //
    // PIPELINE OWNERSHIP: audio_pipeline_ models exactly ONE utterance (its
    // center-slice commit counter and injected history), and under ping-pong the
    // utterance it models is whichever one is being STREAMED. Resetting it here,
    // on the closed->open edge, is what makes that true — and, critically, it is
    // the LATEST possible moment: a slot that has just handed its utterance off to
    // the decode lane keeps its pipeline state until fresh audio actually arrives,
    // so a continuation barge-in can still resume that utterance (see do_rewind).
    void open_utterance_if_needed(SlotState& s) {
        if (s.utterance_open) return;
        s.utterance_open = true;
        if (audio_pipeline_) audio_pipeline_->reset_history();
        int next = -1;
        for (const int id : make_turn_frame().user_hdr) {
            if (s.pos >= max_context_) break;
            if (engine_->forward_status(id, s.pos, 0.0f, 1.0f, s.seq_id, &next) !=
                blackwell::EngineStatus::Success)
                break;
            ++s.pos;
        }
    }

    // Recompute the utterance log-mel (whole-buffer WhisperDSP; incremental STFT
    // is a future optimization — CPU cost is ms-scale for seconds of audio) and
    // advance the sliding window by whole hops through prefill_audio_center_hop.
    // streamed_mel_end tracks the mel frames already covered; flush_tail also
    // commits a final short window at the commit boundary.
    void run_pending_center_hops(SlotState& s, bool flush_tail) {
        if (s.utterance_pcm.empty()) return;
        const auto& plan = engine_->get_impl()->m_runtime.audio_streaming;
        const int kTok = blackwell::audio::kMelFramesPerSoftToken;
        const int W   = plan.window_tokens * kTok;
        const int hop = plan.hop_tokens    * kTok;
        const int nmb = dsp_->config().n_mels;

        // ---- THE UTTERANCE TAIL (audio-loss fix) -------------------------------
        // The encoder consumes exactly kTok mel frames per soft-token, so a PARTIAL
        // trailing token cannot be encoded as-is. During speech that is harmless:
        // the remainder is not ready yet and the next hop picks it up.
        //
        // At the COMMIT it is not harmless. Truncating there (`total -= total %
        // kTok`, unconditionally, as this did) silently dropped up to kTok-1 = 15
        // mel frames — 150 ms — off the END of EVERY utterance. That is precisely
        // the audio that completes the phrase, and it went missing at the same
        // moment the slot handed over, which is what made it look like the swap was
        // losing window context. Pad the PCM with silence to a whole soft-token
        // instead, so the tail is ENCODED rather than discarded.
        //
        // Pad the PCM, NOT the mel: the DSP then produces genuine silence frames
        // (log-mel floor, carried through the utterance's own (max-8) compression)
        // rather than a fabricated mel constant the encoder has never seen. Same
        // approach stage_logmel uses to reach 30 s on the whole-utterance path.
        const std::vector<float>* pcm = &s.utterance_pcm;
        std::vector<float> padded;
        if (flush_tail) {
            const int frames = dsp_->predict_num_frames(s.utterance_pcm.size());
            const int want   = ((frames + kTok - 1) / kTok) * kTok;
            if (want > frames) {
                padded = s.utterance_pcm;
                // predict_num_frames(N) == N / hop_length exactly, so this many
                // samples yields exactly `want` frames.
                padded.resize(static_cast<std::size_t>(want) * dsp_->config().hop_length,
                              0.0f);
                pcm = &padded;
            }
        }

        const whisper::LogMel mel = dsp_->process(*pcm);
        int total = std::min(mel.n_frames, kMaxUtteranceMelFrames);
        // Whole soft-tokens. On the flush path the padding above already made this
        // exact; it still trims the 30 s ceiling case, where the encoder's
        // positional range — not the tail — is the binding limit.
        total -= total % kTok;

        const std::size_t cap = static_cast<std::size_t>(nmb) * W;
        if (d_window_stage_.count() < cap) d_window_stage_.allocate(cap);

        while (true) {
            int end;
            if (s.streamed_mel_end == 0)                       end = std::min(W, total);
            else if (s.streamed_mel_end + hop <= total)        end = s.streamed_mel_end + hop;
            else if (flush_tail && s.streamed_mel_end < total) end = total;
            else break;
            if (end <= s.streamed_mel_end) break;

            const int start  = std::max(0, end - W);
            const int frames = end - start;
            // Host-side mel window slice (mel-major) -> contiguous [nmb, frames].
            mel_stage_.resize(static_cast<std::size_t>(nmb) * frames);
            for (int m = 0; m < nmb; ++m)
                std::copy(mel.data.begin() + static_cast<std::size_t>(m) * mel.n_frames + start,
                          mel.data.begin() + static_cast<std::size_t>(m) * mel.n_frames + end,
                          mel_stage_.begin() + static_cast<std::size_t>(m) * frames);
            CUDA_CHECK_THROW(cudaMemcpy(d_window_stage_.get(), mel_stage_.data(),
                                        mel_stage_.size() * sizeof(float),
                                        cudaMemcpyHostToDevice));
            prefill_audio_center_hop(s, d_window_stage_.get(), frames,
                                     /*mel_frame_offset=*/start);
            s.streamed_mel_end = end;
        }
    }

    // Per-utterance live state reset (turn finalized, or a fresh utterance began).
    void reset_utterance(SlotState& s) {
        s.utterance_pcm.clear();
        s.streamed_mel_end = 0;
        s.utterance_open = false;
        s.audio_rows = 0;
        s.carry_samples = 0;
        if (&s == &lis()) publish_listen_buffered(0);
    }

protected:
    // Soft-tokens this slot's buffered PCM SHOULD yield once the tail is padded to
    // a whole token — i.e. what must be resident in its KV by the time the slot
    // hands over. Capped by the encoder's 30 s positional ceiling. Protected: the
    // Tier-2 audio-loss test asserts against exactly this number.
    int expected_audio_tokens(const SlotState& s) const {
        if (dsp_ == nullptr || s.utterance_pcm.empty()) return 0;
        const int kTok = blackwell::audio::kMelFramesPerSoftToken;
        const int frames = std::min(dsp_->predict_num_frames(s.utterance_pcm.size()),
                                    kMaxUtteranceMelFrames);
        return (frames + kTok - 1) / kTok;
    }

    // THE AUDIO-LOSS CHECK, at the one moment it matters: the utterance is closed
    // and the slot is about to hand the microphone over. If `injected` ever falls
    // short of `expected`, that difference IS lost audio context — printed
    // unconditionally and loudly, never swallowed, for exactly the same reason
    // every KV drop prints its reason.
    void log_commit_audio(const SlotState& s) const {
        const int expected = expected_audio_tokens(s);
        const bool complete = s.audio_rows >= expected;
        // The carried PCM is part of the buffer and part of the expectation — it
        // is encoded with everything else — so it does not net out of the loss
        // check the way a spliced soft token would have. It is reported only so
        // the line says how much of the buffer this slot heard for itself.
        const double sr = dsp_ != nullptr
                              ? static_cast<double>(dsp_->config().sample_rate)
                              : 16000.0;
        std::printf("[Commit Audio] Slot %d: %.2f s buffered (%.2f s carried context) "
                    "-> %d soft-token(s) expected, %d injected%s\n",
                    s.seq_id, static_cast<double>(s.utterance_pcm.size()) / sr,
                    static_cast<double>(s.carry_samples) / sr,
                    expected, s.audio_rows,
                    complete ? "" : "   <<< AUDIO CONTEXT LOST");
        std::fflush(stdout);
    }

private:

    // The CenterSlice commit: flush the mel tail, complete the phrase with the
    // right-edge commit, close the turn frame, decode. On a barge-in with the
    // pause checkpoint armed, the utterance CONTINUES: only the tentative state
    // above the checkpoint is discarded (pointer rollback) and the queued
    // do_rewind sees the open utterance and preserves the audio context.
    blackwell::EngineStatus commit_center_decode(const Command& cmd) {
        // The utterance was streamed into the LISTENING slot, and this commit
        // decodes the reply on top of it — in place, in that same zone. `s` stays
        // bound to that slot across the swap below (it is a reference to the slot
        // OBJECT, not to a role), which is precisely why the swap costs nothing.
        SlotState& s = lis();

        const auto t_vad = std::chrono::steady_clock::now();   // VAD trigger -> TTFT clock
        const int resident_kv = s.pos;           // tokens ALREADY in the KV at the trigger
        drain_stream_pcm(s, cmd.stream->ring);
        if (!s.utterance_open && s.utterance_pcm.empty()) {
            clear_in_flight();
            return finish(cmd, 0);
        }
        open_utterance_if_needed(s);
        // ORDER IS LOAD-BEARING, and it is the whole of the "no audio lost on
        // swap" contract: flush every whole soft-token of the buffered PCM (the
        // tail is padded up to a token, not truncated), THEN commit the withheld
        // right edge, THEN verify the accounting — all while this slot is still
        // the listening slot, and all strictly before the swap below.
        run_pending_center_hops(s, /*flush_tail=*/true);
        commit_audio_right_edge(s);              // pause checkpoint + K edge rows
        log_commit_audio(s);                     // expected vs injected soft-tokens
        // The utterance is now COMPLETE in this slot's KV, so its persisted window
        // holds the true end of the phrase: snapshot the tail as acoustic context
        // for whichever slot takes the microphone below. Strictly after the two
        // flushes above and strictly before the swap.
        capture_swap_carry(s);

        const TurnFrame frame = make_turn_frame();
        int next = -1;
        auto prefill_ids = [&](const std::vector<int>& ids) -> bool {
            for (const int id : ids) {
                if (s.pos >= max_context_) return false;
                if (engine_->forward_status(id, s.pos, 0.0f, 1.0f, s.seq_id, &next) !=
                    blackwell::EngineStatus::Success)
                    return false;
                ++s.pos;
            }
            return true;
        };
        if (!prefill_ids(frame.user_eot) || !prefill_ids(frame.gen_cue)) {
            finalize_turn(s, std::string(), /*completed=*/false);
            reset_utterance(s);
            clear_in_flight();
            return finish(cmd, 0);
        }
        // First decode token is sampled by the last gen-cue forward: TTFT closes.
        last_ttft_ms_.store(static_cast<float>(std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_vad).count()),
                            std::memory_order_release);

        // What actually hit the GPU on the critical path: the resident streamed
        // tokens were accepted as-is; only the delta was prefilled. If the delta
        // ever balloons toward the full utterance, the fast path is broken.
        std::printf("[Prefill Start] Mode: Center-Slice | Slot: %d | Resident KV: %d tokens"
                    " | Prefill Batch (Delta): %d tokens (tail hops + K edge + turn close)\n",
                    s.seq_id, resident_kv, s.pos - resident_kv);
        std::fflush(stdout);

        // ---- THE PING-PONG SWAP ------------------------------------------------
        // The prompt is complete and this slot is about to generate, so hand the
        // microphone to the other zone BEFORE the decode starts — that is what
        // lets the listening lane run during the (multi-second) generation. Two
        // ints are exchanged; not one byte of KV is copied, because `s`'s audio is
        // already sitting in the zone it will be decoded from, and the incoming
        // slot's system prefix was prefilled at startup.
        if (ping_pong_active()) {
            swap_slots();                 // `s` is now dec(); the other slot is lis()
            prepare_listening_slot();     // fresh zone, ready for the next utterance
            std::printf("[Ping-Pong] SWAP on commit: slot %d -> DECODE, slot %d -> LISTEN"
                        " (0 KV bytes moved)\n", s.seq_id, lis().seq_id);
            std::fflush(stdout);
        }

        // Seed the per-token clock at the VAD trigger: the FIRST [Decode] line
        // then reports the true wall-clock TTFT, not ~0.
        const TurnDecode d = decode_assistant_turn(s, cmd, next, t_vad,
                                                   /*temperature=*/0.0f, /*top_p=*/1.0f);

        if (d.interrupted && s.pause_pending) {
            // Speech returned before the turn finalized. WHICH kind of return it
            // is comes down to TIME, not to the fact that we were decoding: a
            // breath continues this utterance, a long gap means the user gave up
            // on whatever we were saying and started a new thought.
            //
            // Under ping-pong there is a second question: has the listening slot
            // already started an utterance of its own? If the interleave opened
            // one during this decode, the microphone has genuinely moved on and
            // `s` cannot be resumed — its audio would be a stale prefix of speech
            // that is now accumulating elsewhere.
            float silence_s = 0.0f;
            const bool handed_on = ping_pong_active() && lis().utterance_open;
            if (is_continuation(&silence_s) && !handed_on) {
                // Micro-pause resume: pointer-rollback the tentative edge +
                // template + generated tokens and keep the utterance open — the
                // next warm hop overwrites the edge region with fresh,
                // context-complete center tokens.
                if (ping_pong_active()) {
                    // Hand the microphone BACK: the utterance continues in the
                    // zone that already holds its center tokens. Index swap only.
                    swap_slots();
                    std::printf("[Ping-Pong] SWAP BACK on continuation: slot %d resumes "
                                "LISTEN (its center tokens survive)\n", s.seq_id);
                    std::fflush(stdout);
                }
                resume_after_pause(s);
                clear_in_flight();
                return finish(cmd, d.emitted);
            }
            // Fresh utterance: drop this one outright. finalize_turn's rollback to
            // the slot's history base resolves pause_pending, so the do_rewind the
            // barge-in queued finds a clean slate and only has to flush the ring.
            std::printf("[Barge-in Route] FRESH UTTERANCE after %.2f s of silence — "
                        "discarding the interrupted turn (no resume)\n", silence_s);
            std::fflush(stdout);
        }
        finalize_turn(s, d.reply, d.completed());
        reset_utterance(s);
        clear_in_flight();
        return finish(cmd, d.emitted);
    }

    // Drain the buffered utterance PCM from the stream ring (engine-thread consumer),
    // run WhisperDSP -> [128,3000] log-mel -> prefill_ultravox_turn (audio soft-tokens)
    // -> stream the assistant reply through the sink, checking cancelled(gen) before
    // every token for wait-free barge-in. Mirrors the proven --wav transcribe path.
    blackwell::EngineStatus commit_audio_decode(const Command& cmd) {
        SlotState& s = dec();   // whole-utterance fallback: prefill + decode, one slot
        const auto t_vad = std::chrono::steady_clock::now();   // VAD trigger -> TTFT clock
        blackwell::bridge::AudioRingBuffer& ring = cmd.stream->ring;
        const std::size_t avail = ring.available_samples();
        if (avail == 0) { clear_in_flight(); return finish(cmd, 0); }
        pcm_stage_.resize(avail);
        const std::size_t got = ring.read_samples(pcm_stage_.data(), avail);
        pcm_stage_.resize(got);

        // Announce the batch BEFORE the multi-second work so the log shows what
        // is about to hit the GPU (header + ALL audio soft-tokens + turn close).
        std::printf("[Prefill Start] Mode: Whole-Utterance | Slot: %d | Resident KV: %d "
                    "tokens | Prefill Batch: FULL utterance (~%d audio soft-tokens + turn "
                    "framing)\n", s.seq_id, s.pos, audio_out_frames());
        std::fflush(stdout);

        const float* d_mel = stage_logmel(pcm_stage_);
        int next = -1;
        if (prefill_ultravox_turn(d_mel, &next) != blackwell::EngineStatus::Success) {
            finalize_turn(s, std::string(), /*completed=*/false);  // drop the partial prefill
            clear_in_flight();
            return finish(cmd, 0);
        }
        // The whole utterance (DSP + encoder + 188-token prefill) sat on this
        // path — recording it makes the panel readout a direct A/B vs CenterSlice.
        last_ttft_ms_.store(static_cast<float>(std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_vad).count()),
                            std::memory_order_release);

        // Seed the per-token clock at the VAD trigger: the FIRST [Decode] line
        // then reports the true wall-clock TTFT, not ~0.
        const TurnDecode d = decode_assistant_turn(s, cmd, next, t_vad,
                                                   /*temperature=*/0.0f, /*top_p=*/1.0f);
        finalize_turn(s, d.reply, d.completed());
        clear_in_flight();
        return finish(cmd, d.emitted);
    }

protected:
    // PCM (any length) -> padded/trimmed 30 s -> WhisperDSP log-mel -> [n_mels,3000]
    // (mel-major, zero-pad time) -> device buffer d_mel_. Returns the device pointer.
    // Protected for the same reason the slot state is: the Tier-2 transcription
    // baseline drives PCM -> text through the REAL whole-utterance path rather
    // than reimplementing the staging.
    const float* stage_logmel(const std::vector<float>& pcm_in) {
        constexpr int kConvFrames = 3000;              // Whisper large-v3-turbo 30 s
        const int nmb = dsp_->config().n_mels;
        std::vector<float> pcm = pcm_in;
        pcm.resize(static_cast<std::size_t>(dsp_->config().sample_rate) * 30, 0.0f);
        const whisper::LogMel mel = dsp_->process(pcm);
        mel_stage_.assign(static_cast<std::size_t>(nmb) * kConvFrames, 0.0f);
        const int nf = std::min(mel.n_frames, kConvFrames);
        for (int m = 0; m < nmb; ++m)
            std::copy(mel.data.begin() + static_cast<std::size_t>(m) * mel.n_frames,
                      mel.data.begin() + static_cast<std::size_t>(m) * mel.n_frames + nf,
                      mel_stage_.begin() + static_cast<std::size_t>(m) * kConvFrames);
        if (d_mel_.count() != mel_stage_.size()) d_mel_.allocate(mel_stage_.size());
        CUDA_CHECK_THROW(cudaMemcpy(d_mel_.get(), mel_stage_.data(),
                                    mel_stage_.size() * sizeof(float), cudaMemcpyHostToDevice));
        return d_mel_.get();
    }

protected:
    // ---- state (protected, not private: the Tier-2 profiler/latency tests
    //      subclass this control and drive the SAME single-threaded flow the
    //      do_* overrides use — white-box tier, engine thread only) -----------
    blackwell::ITokenizer* tok_ = nullptr;   // non-owning
    int  max_context_ = 0;                    // PER-SLOT KV budget (one zone's width)

    // ---- the two ping-pong slots + their current roles (engine thread only) ---
    // Each slot owns an independent KV zone in the engine's Continuous cache, so
    // the roles below are pure bookkeeping: swap_slots() hands the microphone
    // over by exchanging two ints, never by moving a token of KV.
    std::array<SlotState, kNumPingPongSlots> slots_{};
    int decode_slot_ = 0;   // generating
    int listen_slot_ = 0;   // listening — armed to 1 by prefill_system_prompt when
                            // ping_pong_available(); stays 0 (every path collapses
                            // to the original single-sequence behaviour) otherwise.

    // The 2-lane state machine's last mode. The atomic is the UI readout; the
    // plain member is the engine thread's edge detector for the [Step] log.
    std::atomic<int> last_step_mode_{static_cast<int>(StepMode::Idle)};
    StepMode last_logged_mode_ = StepMode::Idle;

    // Last listen-reset epoch this thread acted on (engine thread only).
    uint64_t listen_reset_seen_ = 0;

    std::atomic<uint32_t> last_rewind_keep_{0};
    std::atomic<std::size_t> turn_counter_{0};

    // ---- text-context policy (UI thread writes, engine thread reads at turn
    //      boundaries; see the ContextMode section) ----------------------------
    std::atomic<int> mode_{static_cast<int>(ContextMode::Stateless)};
    std::atomic<int> history_budget_tokens_{256};
    std::atomic<int> src_lang_{0};            // rt::kLanguages index (0 = Auto)
    std::atomic<int> tgt_lang_{0};            // rt::kLanguages index (0 = Auto)
    std::atomic<bool> task_transcribe_{true}; // emit [Speech]      (see set_tasks)
    std::atomic<bool> task_translate_{true};  // emit [Translation] (see set_tasks)
    std::atomic<bool> live_center_{false};    // UI streaming toggle (utterance-latched)
    std::atomic<float> last_ttft_ms_{0.0f};   // VAD->first-token, panel readout (0 = none)
    // Barge-in continuation window in seconds (UI slider; see the setter for why
    // 0.5 s and not the old 2.0 s constant).
    std::atomic<float> continuation_timeout_s_{0.5f};

    // ---- Phase 6 policy knobs + the audio-thread-visible facts they read -----
    std::atomic<int> swap_carry_ms_{kDefaultSwapCarryMs};
    std::atomic<int> defer_swap_token_limit_{kDefaultDeferSwapTokenLimit};
    // Is a second KV zone armed? Published ONCE by set_slot_roles so the audio
    // thread never reads the engine thread's role indices (see
    // supports_background_listening).
    std::atomic<bool> ping_pong_armed_{false};
    // Tokens the CURRENT generation has emitted so far (engine thread writes per
    // token, audio thread reads at a silence boundary) and how many samples the
    // listening lane is holding. Both exist solely so defer_silence_commit() can
    // decide from atomics alone.
    std::atomic<int> live_decode_tokens_{0};
    std::atomic<std::size_t> listen_buffered_samples_{0};
    // Deferral counter. mutable: defer_silence_commit() is a const capability
    // query by IEngineControl's contract, but counting what it decided is
    // observability, not state the caller can see through the interface.
    mutable std::atomic<uint64_t> deferred_swaps_{0};
    // The listening lane's saturation point: past the encoder's 30 s positional
    // ceiling, deferring would itself destroy audio (see defer_silence_commit).
    static constexpr std::size_t kMaxDeferredListenSamples = 16000u * 30u;

    // Audio frontend (owned; loaded lazily via load_audio_head). Both are driven
    // only from the engine-owning thread; the pipeline runs on its own stream.
    std::unique_ptr<blackwell::audio::AudioEmbeddingPipeline> audio_pipeline_;
    std::unique_ptr<blackwell::audio::PingPongAudioBuffer>    audio_pp_;
    long long audio_frame_ = 0;              // producer/consumer frame counter

    // Live mic log-mel (non-owning DSP + reused staging buffers, engine thread only).
    whisper::WhisperDSP*        dsp_ = nullptr;
    std::vector<float>          pcm_stage_;
    std::vector<float>          mel_stage_;
    blackwell::DeviceBuffer<float> d_mel_;
    blackwell::DeviceBuffer<float> d_window_stage_;   // contiguous sliding-window slice
    // The swap carry-over: the tail of the committed utterance's PCM, waiting to
    // seed the next utterance's buffer. Host-side and tiny (640 ms == 10240
    // floats); it is raw audio precisely so the encoder — not a splice — builds
    // the boundary's soft tokens (see capture_swap_carry).
    std::vector<float> carry_pcm_;

    // Barge-in routing clock (engine thread only): when the user last stopped
    // speaking, stamped at the VAD commit. See is_continuation().
    std::chrono::steady_clock::time_point last_speech_end_{};
    bool have_speech_end_ = false;

    // Rolling repetition-penalty window for the CURRENT turn (engine thread
    // only): the device ring the sampler reads, its host mirror, and the total
    // pushed this turn (the live length is min(count, kRepetitionWindow)).
    blackwell::DeviceBuffer<int> d_penalty_ids_;
    std::vector<int> penalty_ids_host_;
    int penalty_count_ = 0;
};

}  // namespace rt
