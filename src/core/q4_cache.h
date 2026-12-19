#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "kv_pages.h"
#include "kernels/kv_int8.cuh"
#include "kernels/q4_paged_attention.cuh"

namespace blackwell::qwen4 {

// Internal opt-in only. A RAM mode keeps sealed originals in pinned memory.
// The compressed copy, if requested, is always a separate device allocation.
enum class KvMode { legacy, gpu, ram, gpu_int8, ram_int8 };

class QsaCache {
    static constexpr int page_rows = 16;
    static constexpr size_t layers = 10;
    static kv::Geometry geometry(int capacity, KvMode mode) {
        if (capacity < 4 || capacity > 4096 ||
            (mode != KvMode::gpu && mode != KvMode::ram &&
             mode != KvMode::gpu_int8 && mode != KvMode::ram_int8))
            throw std::invalid_argument("QSA cache geometry");
        const bool pack = mode == KvMode::gpu_int8 || mode == KvMode::ram_int8;
        return {layers,size_t(capacity),page_rows,1024*sizeof(__nv_bfloat16),
                pack ? sizeof(kv::Int8Row) : 0,tile,mode == KvMode::ram || mode == KvMode::ram_int8};
    }

    const kv::Geometry geometry_;
    kv::PageStore store_;
    // Host upload slots remain immutable until the tile fence. A single
    // device table can be reused because uploads and reads share a stream.
    DeviceBuffer<kv::PageView> table_;
    DeviceBuffer<int> invalid_{1};
    PinnedHostPool host_;
    kv::Phase phase_ = kv::Phase::prefill;
    size_t descriptors_ = 0, checks_ = 0;

    int* result() const {
        return reinterpret_cast<int*>(static_cast<unsigned char*>(host_.base())+
            host_.capacity()-sizeof(int));
    }

public:
    static constexpr size_t tile = 64;
    QsaCache(int capacity, KvMode mode)
        : QsaCache(capacity,mode,estimate(capacity,mode)) {}

    QsaCache(int capacity, KvMode mode, kv::Budget limit)
        : geometry_(geometry(capacity, mode)), store_(geometry_,admit(geometry_,limit)),
          table_(1+(capacity-1)/page_rows),
          host_(table_.size_bytes()*layers*tile + sizeof(int)) {}

    // Drain before freeing descriptors and pinned upload sources.
    ~QsaCache() { store_.cancel(); }

    static kv::Budget estimate(int capacity, KvMode mode) {
        return estimate(geometry(capacity, mode));
    }
    kv::Budget budget() const { return estimate(geometry_); }

private:
    static kv::Budget admit(const kv::Geometry& g, kv::Budget limit) {
        const auto total = estimate(g);
        if (total.device > limit.device || total.pinned > limit.pinned || total.host > limit.host)
            throw std::length_error("QSA cache budget");
        return kv::PageStore::estimate(g);
    }

    static kv::Budget estimate(const kv::Geometry& g) {
        auto b = kv::PageStore::estimate(g);
        const size_t descriptors = (1+(g.capacity-1)/page_rows)*sizeof(kv::PageView);
        b.device += descriptors + sizeof(int);
        b.pinned += descriptors*layers*tile + sizeof(int);
        b.host += sizeof(QsaCache)-sizeof(kv::PageStore);
        return b;
    }

public:
    kv::Traffic stats() const {
        auto t = store_.stats();
        t.h2d += descriptors_;
        t.d2h += checks_;
        return t;
    }

    void reset() { store_.reset(); }
    void begin(size_t start, size_t count, kv::Phase phase) {
        if (phase != kv::Phase::prefill && !(phase == kv::Phase::decode && count == 1))
            throw std::invalid_argument("QSA phase");
        store_.begin(start,count);
        phase_ = phase;
        CUDA_CHECK_THROW(cudaMemsetAsync(invalid_.get(),0,sizeof(int),nullptr));
    }

    void attend(size_t layer, int position, const float* k, const float* v,
                const float* q, const int* ids, const float* gate, float* out) {
        auto* row = static_cast<__nv_bfloat16*>(store_.append(layer,position));
        CUDA_CHECK_THROW(launch_append_bf16({k,512},{v,512},{row,1024},nullptr));

        const size_t slot = (size_t(position)-store_.position())*layers + layer;
        auto* views = static_cast<kv::PageView*>(host_.base()) + slot*table_.count();
        const bool mixed = phase_ == kv::Phase::decode && geometry_.packed_row_bytes;
        store_.describe(layer,position+1,mixed,views);
        const size_t count = 1+position/page_rows;
        for (size_t i=0; i<count; ++i) {
            const auto& page = views[i];
            const bool packed = page.format == kv::Format::int8;
            const int rows = i+1 == count ? 1+position%page_rows : page_rows;
            if (!page.data || page.rows != rows ||
                (packed ? !mixed || rows != page_rows : page.format != kv::Format::bf16) ||
                reinterpret_cast<uintptr_t>(page.data) % (packed ? alignof(kv::Int8Row) : alignof(__nv_bfloat16)))
                throw std::logic_error("Invalid QSA history");
        }
        const size_t bytes = count*sizeof(kv::PageView);
        CUDA_CHECK_THROW(cudaMemcpyAsync(table_.get(),views,bytes,cudaMemcpyHostToDevice,nullptr));
        descriptors_ += bytes;
        CUDA_CHECK_THROW(launch_paged_attention({position,1,int(geometry_.capacity),page_rows,
            {table_.get(),count},{q,4096},{ids,2051},{gate,4096},{out,4096},phase_,
            {invalid_.get(),1}},nullptr));
    }

    void seal() {
        store_.seal([](const void* original,void* dest,int rows,int* status,cudaStream_t stream) {
            return kv::launch_pack_int8(static_cast<const __nv_bfloat16*>(original),
                                       static_cast<kv::Int8Row*>(dest),rows,status,stream);
        },[this](cudaStream_t stream) {
            CUDA_CHECK_THROW(cudaMemcpyAsync(result(),invalid_.get(),sizeof(int),cudaMemcpyDeviceToHost,stream));
            checks_ += sizeof(int);
        });
    }
    void commit() { store_.commit(result()); }
    bool cancel() noexcept { return store_.cancel(); }
};

} // namespace blackwell::qwen4
#endif
