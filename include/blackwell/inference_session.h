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
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Impl& state() const;
};

} // namespace blackwell
