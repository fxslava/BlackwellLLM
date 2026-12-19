#pragma once
#include <stdexcept>

namespace blackwell {

// Only explicit cooperative stop checks throw this type. Drain and replay
// failures must still surface as errors even if cancellation was requested.
struct OperationCancelled final : std::runtime_error {
    using std::runtime_error::runtime_error;
};

} // namespace blackwell
