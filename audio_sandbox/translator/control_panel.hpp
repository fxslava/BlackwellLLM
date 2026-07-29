#pragma once
// -----------------------------------------------------------------------------
// translator/control_panel.hpp — the "Translator Settings" ImGui panel for
// audio_translator: context-mode toggle (Live Translator / Voice Assistant),
// forced source/target language dropdowns, the auto-commit silence-timeout
// slider, and the push-to-talk hotkey.
//
// THREADING (single-thread engine doctrine, CLAUDE.md)
//   draw() runs ONLY on the UI thread inside the ImGui frame. It never touches
//   the engine, CUDA, or the KV cache: every control lands either in a
//   RealEngineControl atomic (read by the engine thread at turn boundaries) or
//   in a lock-free speech_pipeline_* C call (documented callable from any
//   thread). The push-to-talk key maps 1:1 onto the pipeline's existing
//   boundary events: press -> on_speech_start (barge-in if decoding), release ->
//   on_silence_timeout (immediate commit + decode) — both no-op safely when the
//   state machine is not in a matching state.
// -----------------------------------------------------------------------------
#include <cstdint>

#include "imgui.h"

#include "bridge/speculative_bridge_api.h"  // speech_pipeline_* boundary events
#include "language_table.hpp"               // rt::kLanguages
#include "real_engine_control.hpp"          // RealEngineControl atomics (setters)
#include "silero_vad.hpp"                   // blackwell::vad::SileroVAD (live readout)

namespace rt {

class ControlPanel {
public:
    // All non-owning; the app guarantees they outlive the UI loop. The initial
    // widget values are read back from the control's atomics so CLI defaults
    // (--context-mode/--src-lang/...) show up pre-selected.
    //
    // `vad` + `vad_fn` are the neural-VAD seam and may be null/null (the app
    // failed to load the model, or --no-neural-vad): the panel then reports that
    // the built-in RMS threshold detector is running and disables the controls.
    // The panel only READS the SileroVAD's published atomics — it never calls
    // feed() or reset_state(), which belong to the DSP worker thread.
    ControlPanel(RealEngineControl* control, SpeechPipelineHandle pipe,
                 int initial_silence_ms, blackwell::vad::SileroVAD* vad = nullptr,
                 SpeechVadScoreFn vad_fn = nullptr) noexcept
        : control_(control), pipe_(pipe), silence_ms_(initial_silence_ms), vad_(vad),
          vad_fn_(vad_fn) {
        neural_vad_on_ = (vad_ != nullptr && vad_fn_ != nullptr);
        if (vad_ != nullptr) vad_threshold_ = vad_->threshold();
        mode_bounded_ = control_->context_mode() ==
                        RealEngineControl::ContextMode::BoundedHistory;
        history_budget_ = control_->history_budget_tokens();
        src_idx_ = control_->source_language_index();
        tgt_idx_ = control_->target_language_index();
        task_transcribe_ = control_->task_transcribe();
        task_translate_ = control_->task_translate();
        continuation_s_ = control_->continuation_timeout_s();
        swap_carry_ms_ = control_->swap_carry_ms();
        defer_swap_ = control_->defer_swap_token_limit();
    }

    // UI thread, once per ImGui frame.
    void draw() {
        ImGui::SetNextWindowPos(ImVec2(444.0f, 12.0f), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f), ImGuiCond_FirstUseEver);
        ImGui::Begin("Translator Settings");

        draw_mode_section();
        ImGui::Separator();
        draw_streaming_section();
        ImGui::Separator();
        draw_vad_section();
        ImGui::Separator();
        draw_task_section();
        ImGui::Separator();
        draw_language_section();
        ImGui::Separator();
        draw_timing_section();
        ImGui::Separator();
        draw_hotkey_section();

        ImGui::End();

        // The hotkey must work even when this window is not focused; poll it at
        // frame scope, but never while a text widget owns the keyboard.
        poll_push_to_talk();
    }

private:
    void draw_mode_section() {
        ImGui::TextUnformatted("Context mode");
        // The two ping-pong slots keep INDEPENDENT dialogue histories, so under
        // bounded memory alternating turns would each see only every other turn.
        // Ping-pong therefore arms only in stateless mode (at startup, from the
        // resolved config) — and once armed, the mode is locked rather than
        // silently producing a half-remembered conversation. Relaunch with
        // --context-mode bounded to run the voice-assistant mode instead.
        const bool locked = control_->ping_pong_active();
        if (locked) ImGui::BeginDisabled();
        bool changed = false;
        if (ImGui::RadioButton("Live Translator (stateless)", !mode_bounded_)) {
            mode_bounded_ = false;
            changed = true;
        }
        if (ImGui::RadioButton("Voice Assistant (bounded memory)", mode_bounded_)) {
            mode_bounded_ = true;
            changed = true;
        }
        if (locked) {
            ImGui::EndDisabled();
            ImGui::TextDisabled("locked: ping-pong is armed (slots keep separate "
                                "histories); relaunch with --context-mode bounded");
        }
        if (changed) {
            control_->set_context_mode(mode_bounded_
                                           ? RealEngineControl::ContextMode::BoundedHistory
                                           : RealEngineControl::ContextMode::Stateless);
        }
        if (mode_bounded_) {
            ImGui::SetNextItemWidth(160.0f);
            if (ImGui::SliderInt("History budget (tokens)", &history_budget_, 64, 1024)) {
                control_->set_history_budget_tokens(history_budget_);
            }
        }
        // Live invariant readout: where the KV floor currently sits.
        ImGui::TextDisabled("KV floor: sys=%u  base=%d",
                            control_->system_prefix_tokens(),
                            control_->history_base_pos());
    }

    void draw_streaming_section() {
        ImGui::TextUnformatted("Audio streaming (applies from the next utterance)");
        if (!control_->center_slice_available()) {
            // The CenterSlice geometry is resolved at launch (tier-3 plan); without
            // it the toggle would be a lie, so say how to arm it instead.
            ImGui::TextDisabled("center-slice plan not armed — launch with"
                                " --streaming --stream-mode center");
        } else {
            bool center = control_->live_center_slice();
            if (ImGui::RadioButton("Whole utterance (encode at pause)", !center)) {
                control_->set_live_center_slice(false);
            }
            if (ImGui::RadioButton("Center-slice streaming (append-only)", center)) {
                control_->set_live_center_slice(true);
            }
        }
        // Live latency readout: both commit paths record it, so flipping the mode
        // above gives a direct A/B on the very next utterance.
        const float ttft = control_->last_ttft_ms();
        if (ttft > 0.0f) {
            ImGui::TextDisabled("last TTFT (VAD -> first token): %.0f ms", ttft);
        } else {
            ImGui::TextDisabled("last TTFT: n/a (no utterance yet)");
        }

        // Ping-pong readout: which slot holds which role right now, and the mode
        // the 2-lane state machine last ran in. Slot roles swap on every commit,
        // so this is the quickest way to see the handoff actually happening.
        if (control_->ping_pong_active()) {
            ImGui::TextDisabled("ping-pong: decode=slot %d  listen=slot %d  |  %s",
                                control_->decode_slot(), control_->listen_slot(),
                                RealEngineControl::step_mode_name(
                                    control_->last_step_mode()));
        } else {
            ImGui::TextDisabled("ping-pong: off (single KV zone)");
        }
    }

    // Voice activity detection: which detector decides "is this speech?", and how
    // readily it says yes. Everything downstream of that verdict — the silence
    // timeout below, push-to-talk, background listening, the ping-pong swap
    // policy — is unchanged by this choice and keeps running either way.
    //
    // The toggle is live: installing or clearing the scorer is one atomic store
    // in the pipeline, effective on the next 10 ms block, so the two detectors
    // can be A/B'd mid-conversation.
    void draw_vad_section() {
        ImGui::TextUnformatted("Voice activity detection");
        if (vad_ == nullptr || vad_fn_ == nullptr) {
            ImGui::TextDisabled("neural VAD unavailable — RMS threshold detector active");
            ImGui::TextDisabled("(launch without --no-neural-vad, and check "
                                "--vad-model points at silero_vad.onnx)");
            return;
        }

        if (ImGui::Checkbox("Neural VAD (Silero)", &neural_vad_on_)) {
            (void)speech_pipeline_set_vad_scorer(pipe_, neural_vad_on_ ? vad_fn_ : nullptr,
                                                 neural_vad_on_ ? vad_ : nullptr);
        }

        // SENSITIVITY. The slider is the probability a block must exceed to count
        // as a speech onset. The pipeline derives the release threshold 0.15
        // below it, so utterances in progress survive a dip without chattering.
        if (!neural_vad_on_) ImGui::BeginDisabled();
        ImGui::SetNextItemWidth(200.0f);
        if (ImGui::SliderFloat("VAD sensitivity", &vad_threshold_, 0.1f, 0.9f, "%.2f")) {
            vad_->set_threshold(vad_threshold_);
            (void)speech_pipeline_set_vad_threshold(pipe_, vad_threshold_);
        }
        ImGui::TextDisabled("lower = triggers on quieter/less certain speech; "
                            "higher = rejects more non-speech");

        // Live readout. A sensitivity slider is untunable without seeing what it
        // is being compared against, so show the probability and where the
        // threshold sits on the same bar.
        const float p = vad_->last_probability();
        ImGui::ProgressBar(p, ImVec2(200.0f, 0.0f));
        ImGui::SameLine();
        ImGui::TextUnformatted(p > vad_threshold_ ? "SPEECH" : "silence");
        if (!neural_vad_on_) ImGui::EndDisabled();

        const uint64_t errors = vad_->inference_errors();
        if (errors != 0) {
            // Non-zero means inferences are failing and the last-good probability
            // is being reported instead — the detector is degraded, not dead.
            ImGui::TextDisabled("WARNING: %llu failed inference(s); running degraded",
                                static_cast<unsigned long long>(errors));
        } else if (!neural_vad_on_) {
            ImGui::TextDisabled("off: the built-in RMS threshold detector decides boundaries");
        }
    }

    // Narrowing the task is the cheapest cognitive-load cut available for the 8B
    // backbone: one output instead of two. The toggles only flip atomics the
    // engine thread reads when it builds the NEXT user turn's prefix — nothing
    // cached is invalidated (the task directive never enters the frozen system
    // prefix), so a flip costs nothing.
    void draw_task_section() {
        ImGui::TextUnformatted("Task (applies from the next utterance)");
        bool changed = ImGui::Checkbox("Transcribe", &task_transcribe_);
        ImGui::SameLine();
        changed = ImGui::Checkbox("Translate", &task_translate_) || changed;
        if (changed) {
            // The control coerces "neither" to transcribe-only; mirror that back
            // into the widgets so the panel never displays an impossible state.
            if (!task_transcribe_ && !task_translate_) task_transcribe_ = true;
            control_->set_tasks(task_transcribe_, task_translate_);
        }
        // The exact tags the model is being held to — the live answer to "do the
        // expected output tags match the selected mode?".
        ImGui::TextDisabled("expects: %s", control_->expected_output_format().c_str());
    }

    void draw_language_section() {
        ImGui::TextUnformatted("Languages (apply from the next utterance)");
        ImGui::SetNextItemWidth(160.0f);
        const bool s = ImGui::Combo("Source", &src_idx_, kLanguages, kLanguageCount);
        ImGui::SetNextItemWidth(160.0f);
        const bool t = ImGui::Combo("Target", &tgt_idx_, kLanguages, kLanguageCount);
        if (s || t) control_->set_languages(src_idx_, tgt_idx_);
    }

    void draw_timing_section() {
        ImGui::TextUnformatted("Auto-generation");
        ImGui::SetNextItemWidth(200.0f);
        if (ImGui::SliderInt("Silence timeout (ms)", &silence_ms_, 200, 2000)) {
            (void)speech_pipeline_set_silence_hangover_ms(
                pipe_, static_cast<uint32_t>(silence_ms_));
        }
        // Manual mode mutes the WHOLE auto-VAD (onset + barge-in + auto-commit)
        // in the pipeline, not just the hangover: state transitions then come
        // exclusively from the push-to-talk press/release events, so a
        // threshold trigger can never race a hotkey mid-utterance. The slider
        // value is preserved for when auto mode is re-enabled.
        if (ImGui::Checkbox("Manual only (push-to-talk, auto-VAD muted)", &manual_only_)) {
            (void)speech_pipeline_set_manual_mode(pipe_, manual_only_);
        }

        // Barge-in routing window: how long a gap may be and still count as the
        // SAME sentence. Above it, incoming speech preempts whatever is being
        // generated. This is the knob that decides how quickly a user can cut in,
        // so it belongs in the panel rather than in a constant — the right value
        // is a conversational-style judgement (fast back-and-forth wants it much
        // shorter than dictation does).
        ImGui::SetNextItemWidth(200.0f);
        if (ImGui::SliderFloat("Continuation window (s)", &continuation_s_,
                               RealEngineControl::kMinContinuationTimeoutS,
                               RealEngineControl::kMaxContinuationTimeoutS,
                               "%.2f")) {
            control_->set_continuation_timeout_s(continuation_s_);
        }
        ImGui::TextDisabled("silence <= %.2f s continues the utterance; longer "
                            "preempts and starts a new one", continuation_s_);

        draw_background_listening();
    }

    // The barge-in POLICY switch. Off (the default) is the classic behaviour the
    // app has always had: speech mid-translation cancels the translation. On, the
    // translation is allowed to finish while the new speech streams into the
    // second KV slot — which only exists when ping-pong is armed, so the checkbox
    // is disabled (and the flag inert) otherwise.
    void draw_background_listening() {
        ImGui::Separator();
        ImGui::TextUnformatted("Barge-in policy");
        const bool armed = control_->ping_pong_active();
        if (!armed) ImGui::BeginDisabled();
        if (ImGui::Checkbox("Allow background listening during decode "
                            "(non-preempting ping-pong)", &background_listening_)) {
            (void)speech_pipeline_set_background_listening(pipe_, background_listening_);
        }
        if (!armed) {
            ImGui::EndDisabled();
            ImGui::TextDisabled("needs ping-pong armed (a second KV slot to listen "
                                "into); speech always preempts the decode");
        } else if (background_listening_) {
            ImGui::TextDisabled("speech mid-translation opens a SECOND lane: the "
                                "translation finishes, the new speech buffers in "
                                "slot %d", control_->listen_slot());
        } else {
            ImGui::TextDisabled("classic: speech mid-translation cancels the "
                                "translation immediately");
        }
        draw_ping_pong_policy();
    }

    // The two Phase 6 accommodations for natural speech. Both are pure atomics on
    // the control (read by the engine thread at the swap and by the audio thread
    // at a silence boundary), so a change costs nothing and applies immediately.
    // Disabled wholesale without ping-pong: neither knob has any meaning when
    // there is only one KV zone and therefore no swap.
    void draw_ping_pong_policy() {
        ImGui::Separator();
        ImGui::TextUnformatted("Ping-pong swap policy");
        const bool armed = control_->ping_pong_active();
        if (!armed) ImGui::BeginDisabled();

        ImGui::SetNextItemWidth(200.0f);
        if (ImGui::SliderInt("Acoustic carry-over (ms)", &swap_carry_ms_, 0,
                             RealEngineControl::kMaxSwapCarryMs)) {
            control_->set_swap_carry_ms(swap_carry_ms_);
        }
        if (swap_carry_ms_ > 0) {
            ImGui::TextDisabled("the slot taking the mic re-hears the last %d ms of the "
                                "previous utterance (raw PCM, re-encoded with the new "
                                "speech)", swap_carry_ms_);
        } else {
            ImGui::TextDisabled("off: each new listening slot starts acoustically cold");
        }

        ImGui::SetNextItemWidth(200.0f);
        if (ImGui::SliderInt("Defer swap below (tokens)", &defer_swap_, 0, 200)) {
            control_->set_defer_swap_token_limit(defer_swap_);
        }
        if (defer_swap_ > 0) {
            ImGui::TextDisabled("a pause does not swap while the translation is under "
                                "%d token(s) in; deferred so far: %llu", defer_swap_,
                                static_cast<unsigned long long>(control_->deferred_swaps()));
        } else {
            ImGui::TextDisabled("off: every silence flush commits and swaps");
        }

        if (!armed) {
            ImGui::EndDisabled();
            ImGui::TextDisabled("needs ping-pong armed (there is no swap to shape)");
        }
    }

    void draw_hotkey_section() {
        ImGui::TextUnformatted("Push-to-talk");
        ImGui::SetNextItemWidth(120.0f);
        ImGui::Combo("Hotkey", &hotkey_idx_, kHotkeyNames, kHotkeyCount);
        ImGui::TextDisabled(ptt_down_ ? "[%s] HELD — release to translate"
                                      : "hold [%s] to capture, release to translate; "
                                        "tap to flush now",
                            kHotkeyNames[hotkey_idx_]);
    }

    void poll_push_to_talk() {
        ImGuiIO& io = ImGui::GetIO();
        if (io.WantTextInput) return;  // a text widget owns the keyboard
        const ImGuiKey key = kHotkeys[hotkey_idx_];
        const bool down = ImGui::IsKeyDown(key);
        if (down && !ptt_down_) {
            // Press: mute the auto-VAD FIRST, then open (or barge into) an
            // utterance boundary. Ordering matters — while the key is held the
            // hold is exclusively key-driven, so a threshold onset/auto-commit
            // can never fire in parallel and race this press (even in auto mode).
            (void)speech_pipeline_set_manual_mode(pipe_, true);
            (void)speech_pipeline_on_speech_start(pipe_);
        } else if (!down && ptt_down_) {
            // Release: flush the buffered audio and decode immediately (a no-op
            // unless the pipeline is PREFILL_SPEAKING, so a stray tap is safe),
            // THEN restore the checkbox's mode — the release event itself must
            // still be the one that commits, never a revived auto-trigger.
            (void)speech_pipeline_on_silence_timeout(pipe_);
            (void)speech_pipeline_set_manual_mode(pipe_, manual_only_);
        }
        ptt_down_ = down;
    }

    static constexpr const char* kHotkeyNames[] = {"Space", "F2", "F4", "RCtrl"};
    static constexpr ImGuiKey kHotkeys[] = {ImGuiKey_Space, ImGuiKey_F2, ImGuiKey_F4,
                                            ImGuiKey_RightCtrl};
    static constexpr int kHotkeyCount =
        static_cast<int>(sizeof(kHotkeys) / sizeof(kHotkeys[0]));

    RealEngineControl*  control_ = nullptr;  // non-owning
    SpeechPipelineHandle pipe_ = nullptr;    // non-owning
    // Neural VAD seam (both null when it is unavailable). The panel reads the
    // detector's atomics and installs/clears it; the DSP worker owns feeding it.
    blackwell::vad::SileroVAD* vad_ = nullptr;  // non-owning
    SpeechVadScoreFn vad_fn_ = nullptr;

    // UI-thread-only widget state.
    bool mode_bounded_ = false;
    int  history_budget_ = 256;
    int  src_idx_ = 0;
    int  tgt_idx_ = 0;
    bool task_transcribe_ = true;
    bool task_translate_ = true;
    int  silence_ms_ = 800;
    float continuation_s_ = 0.5f;   // seeded from the control's atomic in the ctor
    bool background_listening_ = false;  // OFF = classic preempting barge-in
    int  swap_carry_ms_ = 0;        // Phase 6a: seeded from the control in the ctor
    int  defer_swap_ = 0;           // Phase 6b: seeded from the control in the ctor
    bool manual_only_ = false;
    int  hotkey_idx_ = 0;
    bool ptt_down_ = false;
    bool  neural_vad_on_ = false;    // seeded in the ctor from whether the seam exists
    float vad_threshold_ = 0.5f;     // seeded from the detector's own threshold
};

}  // namespace rt
