#pragma once
#include "blackwell/inference_session.h"

namespace blackwell::inference_detail {

// Dispatch once per turn. Backend-specific cache, threading and device
// resources stay private. The effective plan outlives the backend.
struct Backend {
    virtual ~Backend() = default;
    virtual size_t position() const noexcept = 0;
    virtual void reset() = 0;
    virtual GenerationResult generate(std::string_view user, const TokenStream& stream,
                                      std::stop_token stop) = 0;
};

#ifdef BLACKWELL_Q4_DRAFTS
std::unique_ptr<Backend> make_q4_backend(const EffectiveConfig& config);
#endif

} // namespace blackwell::inference_detail
