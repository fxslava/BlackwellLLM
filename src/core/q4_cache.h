#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "kv_pages.h"
#include "q4_spill.h"
#include <span>
#include "kernels/q4_wide.h"
#include "kernels/kv_int8.cuh"
#include "kernels/q4_paged_attention.cuh"

namespace blackwell::qwen4 {

// Wide RAM sessions keep sealed originals in pageable backing. Legacy RAM uses pinned originals.
// The compressed copy, if requested, is always a separate device allocation.
enum class KvMode { legacy, gpu, ram, gpu_int8, ram_int8 };

inline constexpr int wide_capacity = 1048576;

inline bool valid_wide_path(QsaPath path) {
#ifdef BLACKWELL_QSA_RESEARCH
    if (path == QsaPath::physical) return true;
#endif
    return compact_path(path);
}

// Check dispatch before either decoder or page storage starts allocating.
inline bool qsa_wide_path(QsaPath path, KvMode mode) {
    if (path == QsaPath::normal) return false;
    if (!valid_wide_path(path) || (mode != KvMode::gpu && !(mode == KvMode::ram && compact_path(path))))
        throw std::invalid_argument("Wide QSA requires a known path and original BF16");
    return true;
}

class QsaCache {
    static constexpr int page_rows = 16;
    static constexpr size_t layers = 10;
    static kv::Geometry geometry(int capacity, KvMode mode, bool research = false) {
        if (research && mode != KvMode::gpu && mode != KvMode::ram) throw std::invalid_argument("Wide QSA requires BF16");
        if (capacity < 4 || capacity > (research ? wide_capacity : 4096) ||
            (mode != KvMode::gpu && mode != KvMode::ram &&
             mode != KvMode::gpu_int8 && mode != KvMode::ram_int8))
            throw std::invalid_argument("QSA cache geometry");
        const bool pack = mode == KvMode::gpu_int8 || mode == KvMode::ram_int8;
        return {layers,size_t(capacity),page_rows,1024*sizeof(__nv_bfloat16),
                pack ? sizeof(kv::Int8Row) : 0,research ? size_t(1024) : tile,mode == KvMode::ram || mode == KvMode::ram_int8};
    }

    const kv::Geometry geometry_;
    std::unique_ptr<kv::PageStore> store_;
    std::unique_ptr<SpillStore> spill_;
    // Host upload slots remain immutable until the tile fence. A single
    // device table can be reused because uploads and reads share a stream.
    DeviceBuffer<kv::PageView> table_;
    DeviceBuffer<int> invalid_{1};
    PinnedHostPool host_;
    kv::Phase phase_ = kv::Phase::prefill;
    size_t descriptors_used_ = 0, descriptors_ = 0, checks_ = 0;

    int* result() const {
        return reinterpret_cast<int*>(static_cast<unsigned char*>(host_.base())+
            host_.capacity()-sizeof(int));
    }

    explicit QsaCache(const kv::Geometry& g)
        : QsaCache(g,estimate(g)) {}

    QsaCache(const kv::Geometry& g, kv::Budget limit)
        : geometry_(g), store_(std::make_unique<kv::PageStore>(geometry_,admit(geometry_,limit))),
          table_(1+(g.capacity-1)/page_rows),
          host_(table_.size_bytes()*layers*tile + sizeof(int)) {}

    QsaCache(const kv::Geometry& g, size_t slots, bool async)
        : geometry_(g),
          store_(managed(g) ? nullptr : std::make_unique<kv::PageStore>(g)),
          spill_(managed(g) ? std::make_unique<SpillStore>(int(g.capacity),slots,async) : nullptr),
          table_(1+(g.capacity-1)/page_rows),
          host_((spill_ ? 0 : table_.size_bytes()*layers*tile) + sizeof(int)) {}
    static bool managed(const kv::Geometry& g) { return g.ram && g.tile_rows==1024; }
public:
    static constexpr size_t tile = 64;
    QsaCache(int capacity, KvMode mode)
        : QsaCache(geometry(capacity,mode)) {}

    QsaCache(int capacity, KvMode mode, kv::Budget limit)
        : QsaCache(geometry(capacity,mode),limit) {}

    QsaCache(int capacity, KvMode mode, QsaPath path, size_t kv_slots = 128, bool kv_async = false)
        : QsaCache(geometry(capacity,mode,qsa_wide_path(path,mode)),kv_slots,kv_async) {}
    static kv::Budget estimate(int capacity, KvMode mode, bool research,
                               size_t kv_slots = 128, bool /*kv_async*/ = false) {
        return estimate(geometry(capacity, mode, research),kv_slots);
    }
    void resize(size_t slots) {
        if (!spill_) throw std::logic_error("QSA resizing requires wide RAM");
        spill_->resize(slots);
    }
    void prefetch(int layer) {
        if (spill_) spill_->prefetch(layer);
    }
    // Drain before freeing descriptors and pinned upload sources.
    ~QsaCache() { cancel(); }

    static kv::Budget estimate(int capacity, KvMode mode) {
        return estimate(geometry(capacity, mode));
    }
    kv::Budget budget() const { return estimate(geometry_,spill_ ? spill_->slots() : 0); }

private:
    static kv::Budget admit(const kv::Geometry& g, kv::Budget limit) {
        const auto total = estimate(g);
        if (total.device > limit.device || total.pinned > limit.pinned || total.host > limit.host)
            throw std::length_error("QSA cache budget");
        return kv::PageStore::estimate(g);
    }

    static kv::Budget estimate(const kv::Geometry& g, size_t kv_slots = 128) {
        auto b = managed(g) ? SpillStore::estimate(int(g.capacity),kv_slots) : kv::PageStore::estimate(g);
        const size_t descriptors = (1+(g.capacity-1)/page_rows)*sizeof(kv::PageView);
        b.device += descriptors + sizeof(int);
        b.pinned += (managed(g) ? 0 : descriptors*layers*tile) + sizeof(int);
        b.host += sizeof(QsaCache);
        return b;
    }

public:
    kv::Traffic stats() const {
        auto t = spill_ ? spill_->stats() : store_->stats();
        t.h2d += descriptors_;
        t.d2h += checks_;
        return t;
    }

    void reset() { if (spill_) spill_->reset(); else store_->reset(); }
    void begin(size_t start, size_t count, kv::Phase phase) {
        if (phase != kv::Phase::prefill && !(phase == kv::Phase::decode && count == 1))
            throw std::invalid_argument("QSA phase");
        if (spill_) spill_->begin(start,count);
        else store_->begin(start,count);
        descriptors_used_ = 0;
        phase_ = phase;
        CUDA_CHECK_THROW(cudaMemsetAsync(invalid_.get(),0,sizeof(int),nullptr));
    }

private:
    void append(size_t layer, int position, const float* k, const float* v) {
        auto* row = static_cast<__nv_bfloat16*>(spill_ ? spill_->append(layer,position) : store_->append(layer,position));
        CUDA_CHECK_THROW(launch_append_bf16({k,512},{v,512},{row,1024},nullptr));
    }

    size_t describe(size_t layer, int position) {
        if (spill_) return 1+position/page_rows;
        // Wide batches use one descriptor table per <=64-query slice.
        const size_t slot = descriptors_used_++;
        if (slot >= layers*tile) throw std::logic_error("QSA descriptor staging exhausted");
        auto* views = static_cast<kv::PageView*>(host_.base()) + slot*table_.count();
        const bool mixed = phase_ == kv::Phase::decode && geometry_.packed_row_bytes;
        store_->describe(layer,position+1,mixed,views);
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
        return count;
    }

public:
    void attend(size_t layer, int position, const float* k, const float* v,
                const float* q, const int* ids, const float* gate, float* out) {
        append(layer,position,k,v);
        const size_t count = describe(layer,position);
        PagedAttention op{position,1,int(geometry_.capacity),page_rows,
            {table_.get(),count},{q,4096},{ids,2051},{gate,4096},{out,4096},phase_,
            {invalid_.get(),1}};
        if (spill_) {
            spill_->attend(int(layer),op,table_.get(),[](PagedAttention sparse,float* scratch) {
                pointed(sparse,scratch,nullptr);
                CUDA_CHECK_THROW(cudaGetLastError());
            });
        } else CUDA_CHECK_THROW(launch_paged_attention(op,nullptr));
    }

    void begin_decode_attention(int layer, int position, bool building) {
        if (!spill_) throw std::logic_error("QSA graph requires wide RAM pages");
        if (!building) {
            spill_->prefetch(layer);
            (void)spill_->append(layer,position);
        }
    }

    void capture_append(int layer, const float* k, const float* v,
                        const int* position, cudaStream_t stream) {
        spill_->capture_append(layer,k,v,position,stream);
    }

    bool continuous_prefix(int position) {
        return spill_ && phase_==kv::Phase::decode && spill_->continuous_prefix(position,table_.get());
    }
    void capture_descriptors(const int* position, cudaStream_t stream, int layer=0) {
        spill_->capture_descriptors(table_.get(),position,stream,layer);
    }

    // The second graph binds stable device and optional mapped tables.
    // Resolve page payloads anew, then launch behind the original upload wait.
    template<class Launch>
    bool decode_attention(size_t layer, int position, const float* q, const int* ids,
                          const float* gate, float* out, bool building, bool prefix, Launch&& launch) {
        PagedAttention op{position,1,int(geometry_.capacity),page_rows,
            {table_.get(),table_.count()},{q,4096},{ids,2051},{gate,4096},{out,4096},
            phase_,{invalid_.get(),1},true};
        if (building) {
            launch(op);
            return true;
        }
        op.pages.count = describe(layer,position);
        if (prefix && spill_->resident_prefix(int(layer),op,table_.get(),true)) {
            QSA_RANGE("QSA.kv_service");
            launch(op);
            return true;
        }
        bool launched = false;
        spill_->attend(int(layer),op,table_.get(),[&](PagedAttention sparse,float*) {
            launch(sparse);
            launched = true;
        },true);
        // The ordered overflow gather already wrote out if no callback ran.
        return launched;
    }

    void connected(size_t layer, int position, int rows, const float* k, const float* v,
                   const float* q, const int* ids, const float* gate, float* out,
                   std::span<float> scratch, QsaPath path) {
        if (rows < 1 || rows > 64 || position < 0 || position > int(geometry_.capacity)-rows ||
            !valid_wide_path(path) ||
            (geometry_.ram && !spill_) || geometry_.packed_row_bytes ||
            scratch.size_bytes() < attention_scratch(path,rows,geometry_.capacity)) throw std::invalid_argument("QSA tile");
        size_t count;
        {
            QSA_RANGE("QSA.append");
            for (int i=0; i<rows; ++i) append(layer,position+i,k+i*512,v+i*512);
            count = describe(layer,position+rows-1);
        }
        QSA_RANGE("QSA.attention");
        // Only BF16 originals are admitted. Decode still retains its explicit
        // transaction phase and one-row restriction in DecoderSession.
        const int stride = compact_path(path) ? rows : 1;
        const size_t t = size_t(stride);
        for (int i=0; i<rows; i+=stride) {
            const size_t pages = stride == rows ? count : size_t(1+(position+i)/page_rows);
            PagedAttention op{position+i,stride,int(geometry_.capacity),page_rows,
                {table_.get(),pages},{q+i*4096,t*4096},{ids+i*2051,t*2051},
                {gate+i*4096,t*4096},{out+i*4096,t*4096},phase_,{invalid_.get(),1}};
            if (spill_) {
                spill_->attend(int(layer),op,table_.get(),[&](PagedAttention selected,float* normal) {
                    // Batch the ordered overflow fallback with the existing
                    // full-slice scratch, including for explicit tensor plans.
                    dispatch(selected,scratch,normal ? path : QsaPath::pointer);
                });
            } else dispatch(op,scratch,path);
        }
    }

    static void dispatch(PagedAttention op, std::span<float> scratch, QsaPath path) {
            if (path == QsaPath::tensor && op.phase == kv::Phase::prefill) tensor_prefill(op,scratch.data(),nullptr);
            else if (wide_prefill_path(path)) pointed(op,scratch.data(),nullptr);
            else if (path == QsaPath::intra_heads) intra(op,scratch.data(),nullptr);
#ifdef BLACKWELL_QSA_RESEARCH
            else physical(op,scratch.data(),nullptr);
#endif
            CUDA_CHECK_THROW(cudaGetLastError());
    }

    void seal() {
        if (spill_) {
            CUDA_CHECK_THROW(cudaMemcpyAsync(result(),invalid_.get(),sizeof(int),cudaMemcpyDeviceToHost,nullptr));
            checks_ += sizeof(int);
            spill_->seal();
            return;
        }
        store_->seal([](const void* original,void* dest,int rows,int* status,cudaStream_t stream) {
            return kv::launch_pack_int8(static_cast<const __nv_bfloat16*>(original),
                                       static_cast<kv::Int8Row*>(dest),rows,status,stream);
        },[this](cudaStream_t stream) {
            CUDA_CHECK_THROW(cudaMemcpyAsync(result(),invalid_.get(),sizeof(int),cudaMemcpyDeviceToHost,stream));
            checks_ += sizeof(int);
        });
    }
    void commit() { if (spill_) spill_->commit(result()); else store_->commit(result()); }
    bool cancel() noexcept { return spill_ ? spill_->cancel() : store_->cancel(); }
};

} // namespace blackwell::qwen4
#endif
