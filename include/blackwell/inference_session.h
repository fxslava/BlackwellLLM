#pragma once
#include "blackwell/inference_config.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stop_token>
#include <string>
#include <string_view>

namespace blackwell {

// Called synchronously for each visible token. The view borrows the token's
// bytes only during the call and may contain a partial UTF-8 code point.
// Streamed output is provisional until the turn commits.
using TokenStream = std::function<void(uint32_t, std::string_view)>;

struct GenerationResult {
    size_t prompt_tokens = 0;    // Includes newly ingested template tokens.
    size_t generated_tokens = 0; // Visible tokens, excluding EOS.
    double prefill_ms = 0;
    double decode_ms = 0;
    bool eos = false;
    bool cancelled = false;
    std::string text;
    // Qwen4 diagnostics, zero on cancellation or when disabled. Width is the
    // largest actual decoder tile. TTFT ends at the first token selection.
    size_t physical_width = 0;
    double ttft_ms = 0, first_decode_ms = 0;
    size_t prefill_hits = 0, prefill_misses = 0, prefill_saved = 0;
    size_t prefill_upload = 0, prefill_download = 0;
    size_t stream_bytes = 0, stream_useful_bytes = 0, stream_wait_ns = 0;
    size_t kv_requests=0, kv_hits=0, kv_faults=0, kv_ns=0, kv_h2d=0, kv_d2h=0, kv_payload=0;
    size_t predicted=0, useful=0, tiled=0, kv_device=0, expert_device=0, changes=0, failures=0, expert_wait_ns=0;
    size_t direct_bytes = 0, staged_bytes = 0;
    size_t decode_hits = 0, decode_misses = 0, decode_upload = 0, decode_download = 0;
};

// In-process C++ API. One session owns one model and one conversation.
// Use on its owning thread. Another thread can request cancellation through
// the supplied stop token. Do not move or destroy during a call.
// Construction and operation failures throw. Cancellation discards the
// current turn and returns cancelled=true. reset() clears prior turns.
class InferenceSession {
public:
    explicit InferenceSession(ChatOptions options = {});
    ~InferenceSession();
    InferenceSession(InferenceSession&&) noexcept;
    InferenceSession& operator=(InferenceSession&&) noexcept;
    InferenceSession(const InferenceSession&) = delete;
    InferenceSession& operator=(const InferenceSession&) = delete;

    const EffectiveConfig& effective() const;
    size_t position() const; // Committed token count, including consumed EOS.
    GenerationResult generate(std::string_view user, const TokenStream& stream = {},
                              std::stop_token stop = {});
    // Qwen4 only. Resume a length-limited reply without injecting a user
    // message, changing the sampling sequence or overriding EOS.
    GenerationResult continue_generation(const TokenStream& stream = {}, std::stop_token stop = {});
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Impl& state() const;
};

} // namespace blackwell
