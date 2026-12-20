#pragma once

namespace blackwell::qwen4 {

// A batch may supply disjoint status slots already zeroed before the
// consumer stream's input fence. Never reuse a slot until the host join.
enum class StatusInit { reset, precleared };

} // namespace blackwell::qwen4
