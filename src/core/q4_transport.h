#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "memory_pool.h"
#include "moe_storage.h"
#include <span>

namespace blackwell::qwen4 {

// One decoder owner. Workers borrow the spans until batch collection. The
// caller joins all accepted workers before upload, drain or destruction.
class HybridTransport {
    static constexpr size_t width = 2048;
    static constexpr size_t rows = moe::ExpertCache::kBatch;
    static constexpr size_t bytes = width * sizeof(float);
    public:
    static constexpr size_t staging_bytes = (1 + rows) * bytes;
private:
    PinnedHostPool host_{staging_bytes};
    cudaEvent_t ready_{};
    enum class Phase { Idle, Downloading, Ready, Uploading, NeedsDrain };
    Phase phase_ = Phase::Idle;

    float* base() const { return static_cast<float*>(host_.base()); }

    void wait_input() {
        if (phase_ == Phase::Downloading) {
            // The same legacy stream also orders the previous output upload
            // before this event. One wait makes both spans safe to reuse.
            phase_ = Phase::NeedsDrain;
            CUDA_CHECK_THROW(cudaEventSynchronize(ready_));
            phase_ = Phase::Ready;
        }
        if (phase_ != Phase::Ready) throw std::logic_error("No Q4 activation");
    }

public:
    HybridTransport() {
        CUDA_CHECK_THROW(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
    }
    ~HybridTransport() {
        if (phase_ != Phase::Idle && phase_ != Phase::Ready)
            cudaStreamSynchronize(nullptr);
        cudaEventDestroy(ready_);
    }

    size_t pinned_bytes() const { return host_.capacity(); }

    void download(const float* x) {
        if (!x) throw std::invalid_argument("Null Q4 activation");
        if (phase_ != Phase::Idle && phase_ != Phase::Uploading)
            throw std::logic_error("Q4 activation in use");
        phase_ = Phase::NeedsDrain;
        CUDA_CHECK_THROW(cudaMemcpyAsync(base(), x, bytes, cudaMemcpyDeviceToHost, nullptr));
        CUDA_CHECK_THROW(cudaEventRecord(ready_, nullptr));
        phase_ = Phase::Downloading;
    }

    std::span<const float> input() {
        wait_input();
        return {base(), width};
    }
    std::span<float> output() {
        wait_input();
        return {base() + width, rows * width};
    }

    void upload(float* dst, size_t count) {
        if (!dst || !count || count > rows)
            throw std::invalid_argument("Invalid Q4 result batch");
        if (phase_ != Phase::Ready) throw std::logic_error("Q4 activation not consumed");
        phase_ = Phase::NeedsDrain;
        CUDA_CHECK_THROW(cudaMemcpyAsync(dst, base() + width, count * bytes,
                                         cudaMemcpyHostToDevice, nullptr));
        phase_ = Phase::Uploading;
    }

    void drain() {
        if (phase_ != Phase::Idle && phase_ != Phase::Ready) {
            phase_ = Phase::NeedsDrain;
            CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
        }
        phase_ = Phase::Idle;
    }
};

} // namespace blackwell::qwen4
#endif
