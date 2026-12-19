#pragma once

// Borrowed device descriptors. Ownership and visibility stay on the host.
namespace blackwell::kv {
enum class Format : unsigned { bf16, int8, reconstructed };
enum class Phase : unsigned { prefill, decode };
struct PageView {
    const void* data;
    int rows;
    Format format;
};
} // namespace blackwell::kv
