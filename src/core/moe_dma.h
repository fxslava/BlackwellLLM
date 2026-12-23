#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string_view>

namespace blackwell::moe::detail {

inline size_t decode_chunk(const char* setting) {
    if (!setting || !*setting) return 0;
    const std::string_view value(setting);
    if (value=="64") return 64*1024;
    if (value=="128") return 128*1024;
    if (value=="256") return 256*1024;
    if (value=="512") return 512*1024;
    if (value=="1024") return 1024*1024;
    throw std::invalid_argument("BW18_CHUNK_KIB must be 64, 128, 256, 512 or 1024");
}

// One record owns one overwrite wait and one completion record. Enqueue
// all contiguous pieces on that FIFO, including a possibly tiny tail.
template<class Issue>
inline void upload_pieces(size_t stride, size_t chunk, Issue issue) {
    if (!chunk || chunk>=stride) {
        issue(0,stride);
        return;
    }
    for (size_t offset=0;offset<stride;) {
        const size_t n=(std::min)(chunk,stride-offset);
        issue(offset,n);
        offset+=n;
    }
}

} // namespace blackwell::moe::detail
