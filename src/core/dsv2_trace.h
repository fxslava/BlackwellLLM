#pragma once

#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <nvtx3/nvToolsExt.h>
#include <cstddef>

namespace blackwell::dsv2::trace {

// Only the opt-in harness activates ranges on its submitting thread.
// No new CUDA events or synchronization inside a layer or a swap.
inline thread_local bool enabled = false;

class Range {
    const bool active_ = enabled;
public:
    explicit Range(const char* label, size_t layer = 0) {
        if (!active_) return;
        nvtxEventAttributes_t attr{};
        attr.version = NVTX_VERSION;
        attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
        attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
        attr.message.ascii = label;
        attr.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
        attr.payload.ullValue = layer;
        nvtxRangePushEx(&attr);
    }
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;
    ~Range() { if (active_) nvtxRangePop(); }
};

} // namespace blackwell::dsv2::trace
