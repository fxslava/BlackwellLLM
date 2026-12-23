#pragma once
#ifdef BLACKWELL_Q4_DRAFTS
#include "kv_pages.h"
#include "kernels/q4_wide.h"
#include <array>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <span>

namespace blackwell::qwen4 {

// One writer. A sealed page has a single immutable pageable original and
// zero or one clean GPU replica. Mutable pages live in the append ring until
// the whole transaction is durable. Readers can never observe staged writes.
class SpillStore {
    using Clock = std::chrono::steady_clock;
    static constexpr int page_rows = 16, row_bytes = 2048, bytes = page_rows*row_bytes;
    static constexpr int layers = 10, ranks = 2051, slice = 64, block = 128;
    static constexpr int max_slots = 655360;
    static constexpr size_t support = ranks*row_bytes;
    struct Page {
        uint64_t generation = 0;
        int slot = -1, prev = -1, next = -1;
        bool predicted = false;
    };
    struct Replica {
        uint64_t generation = 0;
        int key = -1;
    };
    struct Event {
        cudaEvent_t value = nullptr;
        Event() { CUDA_CHECK_THROW(cudaEventCreateWithFlags(&value,cudaEventDisableTiming)); }
        ~Event() { cudaEventDestroy(value); }
        void record(cudaStream_t s) { CUDA_CHECK_THROW(cudaEventRecord(value,s)); }
        void wait(cudaStream_t s) { CUDA_CHECK_THROW(cudaStreamWaitEvent(s,value)); }
        void sync() { CUDA_CHECK_THROW(cudaEventSynchronize(value)); }
    };
    struct Layout {
        int capacity, pages, stride, chunk;
        size_t dirty, sealed, descriptor, upload;
        kv::Budget budget;
    };
    static Layout plan(int capacity, size_t slots) {
        if (capacity < 4 || capacity > 1048576 || !slots || slots > max_slots)
            throw std::invalid_argument("QSA RAM cache capacity or slot count");
        const int n = (capacity+15)/16;
        const int stride = (std::min)(65,n); // 1024 appends starting in an open tail
        const int chunk = 1+int((slots-1)%block);
        const size_t dirty = size_t(stride)*layers*bytes;
        const size_t count = size_t(n)*layers;
        const size_t sealed = count*bytes;
        const auto* window=std::getenv("BW18_LAYERS");
        const size_t descriptor = n*sizeof(kv::PageView)*(window && *window ? layers : 1);
        const size_t upload = (std::min)(block,n)*bytes;
        // Reserve metadata for the maximum physical pool once. Resizing
        // changes only whole device blocks, never the pinned or host charge.
        const size_t host = sizeof(SpillStore)+sealed+count*(sizeof(Page)+sizeof(int))+
            ((n+block-1)/block)*sizeof(std::unique_ptr<unsigned char[]>)+
            n*(sizeof(int)+1)+ranks*sizeof(int)+max_slots*sizeof(Replica)+
            (1+max_slots/block)*sizeof(DeviceBuffer<unsigned char>);
        return {capacity,n,stride,chunk,dirty,sealed,descriptor,upload,
                {dirty+support+slots*bytes+8720,dirty+upload+support+descriptor+
                 size_t(slice)*ranks*sizeof(int),host}};
    }

    Layout l_;
    bool async_;
    // Admission charges the entire logical store. Commit host blocks on
    // demand, before starting a transaction. Each block contains the same
    // range for all layers. Its final layer may end at a clipped boundary.
    std::vector<std::unique_ptr<unsigned char[]>> backing_;
    int backed_pages_ = 0;
    void ensure_backing(int pages) {
        while (backed_pages_<pages) {
            const int span = (std::min)(block,l_.pages-backed_pages_);
            backing_.emplace_back(new unsigned char[size_t(span)*layers*bytes]);
            backed_pages_ += span;
        }
    }
    unsigned char* original(int key) {
        const int page = key%l_.pages, layer = key/l_.pages;
        if (page>=backed_pages_) throw std::logic_error("Uncommitted QSA page");
        const int span = (std::min)(block,l_.pages-page/block*block);
        return backing_[page/block].get()+size_t(layer*span+page%block)*bytes;
    }
    DeviceBuffer<unsigned char> ring_, fallback_;
    DeviceBuffer<float> scratch_{8720/sizeof(float)};
    PinnedHostPool dirty_, upload_, packed_, table_, ids_;
    const kv::PageView* mapped_descriptors_ = nullptr;
    // Keep host descriptor rows separate while a graph spans KV layers.
    size_t descriptor_offset(int layer) const {
        if (layer<0 || layer>=layers) throw std::logic_error("Invalid descriptor layer");
        return table_.capacity()>size_t(l_.pages)*sizeof(kv::PageView) ? size_t(layer)*l_.pages : 0;
    }
    std::vector<Page> pages_;
    std::vector<Replica> owners_{size_t(max_slots)};
    std::vector<DeviceBuffer<unsigned char>> blocks_;
    std::vector<unsigned char> selected_;
    std::vector<int> demand_, trace_pages_;
    std::array<std::vector<int>,layers> last_;
    std::ofstream trace_, groups_;
    int slots_ = 0, used_ = 0, oldest_ = -1, newest_ = -1;
    int position_ = 0, end_ = 0;
    uint64_t generation_ = 0;
    std::array<int,layers> next_{};
    bool active_ = false, sealed_ = false, healthy_ = true;
    kv::Traffic t_;
    cudaStream_t transfer_ = nullptr;
    Event read_, ready_, consumed_, uploaded_;
    size_t cursor_ = 0;
    size_t run_start_ = 0;
    int run_slot_ = -1;

    static uint64_t ns(Clock::time_point start) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    }
    unsigned char* active(int layer, int page) {
        return ring_.get()+(layer*l_.stride+page%l_.stride)*bytes;
    }
    unsigned char* replica(int key) {
        const auto& p = pages_[key];
        if (p.slot < 0 || p.slot >= slots_) throw std::logic_error("Missing QSA replica");
        const auto& owner = owners_[p.slot];
        if (!p.generation || owner.key != key || owner.generation != p.generation)
            throw std::logic_error("Stale QSA replica");
        if (p.slot < l_.chunk) return blocks_[0].get()+bytes*p.slot;
        const int offset = p.slot-l_.chunk;
        return blocks_[1+offset/block].get()+bytes*(offset%block);
    }
    void unlink(int key) {
        auto& p = pages_[key];
        if (p.prev >= 0) pages_[p.prev].next = p.next;
        else oldest_ = p.next;
        if (p.next >= 0) pages_[p.next].prev = p.prev;
        else newest_ = p.prev;
        p.prev = p.next = -1;
    }
    void touch(int key) {
        auto& p = pages_[key];
        if (newest_ == key) return;
        if (p.prev >= 0 || p.next >= 0) unlink(key);
        if (newest_ >= 0) pages_[newest_].next = key;
        else oldest_ = key;
        p.prev = newest_;
        newest_ = key;
    }
    void clear_replicas() noexcept {
        for (int i=0; i<used_; ++i) {
            auto& p = pages_[owners_[i].key];
            p.prev = p.next = p.slot = -1;
            p.predicted = false;
        }
        oldest_ = newest_ = -1;
        used_ = 0;
    }
    void flush_run() {
        if (run_slot_<0) return;
        const auto* src = static_cast<unsigned char*>(upload_.base())+run_start_;
        CUDA_CHECK_THROW(cudaMemcpyAsync(replica(owners_[run_slot_].key),src,
            cursor_-run_start_,cudaMemcpyHostToDevice,transfer_));
        run_slot_ = -1;
    }
    void restore(int key, bool predicted) {
        auto& p = pages_[key];
        if (!p.generation || p.slot != -1) throw std::logic_error("Invalid QSA restore");
        if (used_ == slots_) {
            auto& victim = pages_[oldest_];
            p.slot = std::exchange(victim.slot,-1);
            unlink(oldest_);
            ++t_.evictions;
        } else p.slot = used_++;
        owners_[p.slot] = {p.generation,key};
        touch(key);
        p.predicted = predicted;
        // One DMA lane. Only the producer can advance the upload cursor.
        // Never overwrite pinned bytes still owned by an earlier transfer.
        if (cursor_ == l_.upload) {
            flush_run();
            uploaded_.record(transfer_);
            uploaded_.sync();
            cursor_ = 0;
        }
        // A run may never cross a slab boundary, even when two separate
        // allocations happen to have adjacent virtual addresses. The LRU
        // protects every admitted slot until this entire slice is submitted.
        if (run_slot_>=0 && (p.slot!=run_slot_+int((cursor_-run_start_)/bytes) ||
            (p.slot>=l_.chunk && (p.slot-l_.chunk)%block==0))) flush_run();
        if (run_slot_<0) {
            run_start_ = cursor_;
            run_slot_ = p.slot;
        }
        auto* src = static_cast<unsigned char*>(upload_.base())+cursor_;
        cursor_ += bytes;
        QSA_RANGE("QSA.kv_pack");
        std::memcpy(src,original(key),bytes);
        t_.payload_h2d += bytes;
        t_.h2d += bytes;
        if (predicted) ++t_.prefetches;
        else ++t_.faults;
    }
    void select(int layer, const PagedAttention& op) {
        if (!active_ || sealed_ || layer<0 || layer>=layers || op.capacity!=l_.capacity ||
            op.start<position_ || op.tokens<1 || op.tokens>slice ||
            op.start!=next_[layer]-op.tokens || op.page_rows!=page_rows ||
            !op.pages.data || op.pages.count!=size_t((next_[layer]+page_rows-1)/page_rows) ||
            !op.ids.data || op.ids.count!=size_t(op.tokens)*ranks)
            throw std::logic_error("QSA RAM coverage");
        const size_t n = size_t(op.tokens)*ranks*sizeof(int);
        CUDA_CHECK_THROW(cudaMemcpyAsync(ids_.base(),op.ids.data,n,cudaMemcpyDeviceToHost,nullptr));
        t_.d2h += n;
        // This is also the read fence for the previous descriptor table and
        // any replicas it leased, and joins a possible prediction transfer.
        read_.record(nullptr);
        read_.sync();
        QSA_RANGE("QSA.kv_lookup");
        cursor_ = 0;
        const auto* ids = static_cast<const int*>(ids_.base());
        auto* views = static_cast<kv::PageView*>(table_.base());
        const int count = int(op.pages.count);
        std::fill_n(selected_.begin(),count,0);
        const int cutoff = position_/page_rows;
        for (int i=0; i<op.tokens; ++i) {
            if (trace_.is_open()) trace_pages_.clear();
            if (groups_.is_open()) {
                // Each selected complete group and the incomplete causal tail
                // include their first row. Keep selector order, including ties.
                std::array<int,517> record;
                record.fill(-1);
                record[0] = layer;
                record[1] = op.start+i;
                record[2] = position_;
                record[3] = op.phase==kv::Phase::decode;
                size_t next = 4;
                for (int j=0; j<ranks; ++j) {
                    const int id = ids[i*ranks+j];
                    if (id>=0 && id<=op.start+i && id%4==0) {
                        if (next==record.size()) throw std::logic_error("Invalid QSA group count");
                        record[next++] = id/4;
                    }
                }
                groups_.write(reinterpret_cast<const char*>(record.data()),sizeof(record));
                if (!groups_) throw std::runtime_error("Cannot write BW_QSA_GROUP_TRACE");
            }
            for (int j=0; j<ranks; ++j) {
                const int id = ids[i*ranks+j];
                if (id<0 || id>op.start+i) continue;
                const int page = id/page_rows;
                selected_[page] = 1;
                if (trace_.is_open()) trace_pages_.push_back(page);
            }
            if (trace_.is_open()) {
                std::sort(trace_pages_.begin(),trace_pages_.end());
                trace_ << layer << ',' << op.start+i << ',';
                int prev = -1;
                for (int page : trace_pages_) if (page != prev) {
                    if (prev != -1) trace_ << ' ';
                    trace_ << page;
                    prev = page;
                }
                trace_ << ',' << position_ << ',' << (op.phase==kv::Phase::decode?"decode":"prefill") << '\n';
            }
        }
        demand_.clear();
        for (int p=0; p<count; ++p) {
            const int rows = (std::min)(page_rows,op.start+op.tokens-p*page_rows);
            views[p] = {nullptr,rows,kv::Format::bf16};
            if (!selected_[p]) continue;
            if (p>=cutoff) views[p].data = active(layer,p);
            else demand_.push_back(p);
        }
        last_[layer] = demand_;
    }
    // With more distinct pages than slots, process one query at a time.
    // Upload at most 2051 BF16 rows by rank. Device code still indexes
    // normal pages on hits and retains a single global softmax domain.
    void overflow(int layer, PagedAttention op) {
        const auto* views = static_cast<const kv::PageView*>(table_.base());
        const auto* ids = static_cast<const int*>(ids_.base());
        auto* dst = static_cast<unsigned char*>(packed_.base());
        std::array<int,ranks> sorted;
        for (int i=0; i<op.tokens; ++i) {
            const auto start = Clock::now();
            std::copy_n(ids+i*ranks,ranks,sorted.begin());
            std::sort(sorted.begin(),sorted.end());
            auto last = std::unique(sorted.begin(),sorted.end());
            int rank = 0, end = 0, first = ranks;
            for (auto it=sorted.begin(); it!=last; ++it) {
                int id = *it;
                if (id<0 || id>op.start+i) continue;
                const int page = id/page_rows;
                if (!views[page].data) {
                    int key = layer*l_.pages+page;
                    if (!pages_[key].generation) throw std::logic_error("Missing QSA host original");
                    std::memcpy(dst+rank*row_bytes,original(key)+(id%16)*row_bytes,row_bytes);
                    first = (std::min)(first,rank);
                    end = rank+1;
                }
                ++rank;
            }
            if (end) {
                const size_t size = (end-first)*row_bytes;
                CUDA_CHECK_THROW(cudaMemcpyAsync(fallback_.get()+first*row_bytes,dst+first*row_bytes,
                    size,cudaMemcpyHostToDevice,nullptr));
                t_.payload_h2d += size;
                t_.h2d += size;
                uploaded_.record(nullptr);
                uploaded_.sync();
                t_.fault_ns += ns(start);
            }
            const size_t off = size_t(i)*4096;
            PagedAttention one{op.start+i,1,op.capacity,page_rows,op.pages,
                {op.q.data+off,4096},{op.ids.data+i*ranks,ranks},
                {op.gate.data+off,4096},{op.output.data+off,4096},op.phase,op.invalid,true};
            spill_pointed(one,scratch_.get(),reinterpret_cast<const __nv_bfloat16*>(fallback_.get()));
            CUDA_CHECK_THROW(cudaGetLastError());
            ++t_.tiled_queries;
        }
    }
public:
    static kv::Budget estimate(int capacity, size_t slots) { return plan(capacity,slots).budget; }
    SpillStore(int capacity, size_t slots, bool async)
        : l_(plan(capacity,slots)),async_(async),
          ring_(l_.dirty),fallback_(support),dirty_(l_.dirty),upload_(l_.upload),
          packed_(support),table_(l_.descriptor),ids_(size_t(slice)*ranks*sizeof(int)),
          pages_(layers*l_.pages),selected_(l_.pages) {
        if (const char* flag = std::getenv("BW161_DESCRIPTOR"); flag && std::strcmp(flag,"1")==0) {
            void* ptr = nullptr;
            CUDA_CHECK_THROW(cudaHostGetDevicePointer(&ptr,table_.base(),0));
            mapped_descriptors_ = static_cast<const kv::PageView*>(ptr);
        }
        backing_.reserve((l_.pages+block-1)/block);
        blocks_.reserve(1+max_slots/block);
        demand_.reserve(l_.pages);
        trace_pages_.reserve(ranks);
        for (auto& v:last_) v.reserve(l_.pages);
        resize(slots);
        if (const char* path = std::getenv("BW_QSA_TRACE"); path && *path) {
            trace_.open(path,std::ios::out|std::ios::app);
            if (!trace_) throw std::runtime_error("Cannot append BW_QSA_TRACE");
            if (trace_.tellp()==0) trace_ << "layer,start,pages,chunk,phase\n";
        }
        if (const char* path = std::getenv("BW_QSA_GROUP_TRACE"); path && *path) {
            groups_.open(path,std::ios::binary|std::ios::app);
            if (!groups_) throw std::runtime_error("Cannot append BW_QSA_GROUP_TRACE");
        }
        if (async_) CUDA_CHECK_THROW(cudaStreamCreateWithFlags(&transfer_,cudaStreamNonBlocking));
    }
    ~SpillStore() {
        cancel();
        if (transfer_) cudaStreamDestroy(transfer_);
    }

    void resize(size_t slots) {
        const auto next = plan(l_.capacity,slots);
        if (active_ || !healthy_ || next.chunk != l_.chunk)
            throw std::invalid_argument("Resize idle QSA pool in steps of 128 slots");
        const size_t count = 1+(slots-l_.chunk)/block;
        const auto old = blocks_.size();
        if (count < old) {
            t_.evictions += used_;
            clear_replicas();
            blocks_.resize(count);
        }
        try {
            while (blocks_.size()<count)
                blocks_.emplace_back(size_t(bytes)*(blocks_.empty()?l_.chunk:block));
        } catch (...) {
            blocks_.resize(old);
            throw;
        }
        slots_ = int(slots);
        l_ = next;
    }
    size_t slots() const { return slots_; }
    size_t committed_bytes() const { return size_t(backed_pages_)*layers*bytes; }
    kv::Traffic stats() const {
        auto result = t_;
        result.live_device = size_t(used_)*bytes + l_.dirty;
        result.peak_device = (std::max)(result.live_device,t_.peak_device);
        result.available_device = size_t(slots_-used_)*bytes;
        result.live_pinned = result.peak_pinned = l_.budget.pinned;
        return result;
    }

    void begin(size_t start, size_t count) {
        if (active_ || !healthy_ || start!=size_t(position_) || !count || count>1024 ||
            count>size_t(l_.capacity-position_)) throw std::logic_error("Invalid RAM KV transaction");
        ensure_backing((position_+int(count))/page_rows);
        end_ = position_+int(count);
        next_.fill(position_);
        active_ = true;
    }
    void* append(size_t layer, int pos) {
        if (!active_ || sealed_ || layer>=layers || pos!=next_[layer] || pos>=end_)
            throw std::logic_error("QSA RAM append");
        ++next_[layer];
        return active(int(layer),pos/16)+(pos%16)*row_bytes;
    }

    // Ring geometry depends only on capacity. Replica pool resizes never
    // change this binding. The owner calls append() before replay to reserve
    // exactly one row and validate the absolute position in the transaction.
    void capture_append(int layer, const float* k, const float* v,
                        const int* position, cudaStream_t stream) {
        if (layer<0 || layer>=layers) throw std::logic_error("QSA RAM graph layer");
        auto* base = reinterpret_cast<__nv_bfloat16*>(active(layer,0));
        CUDA_CHECK_THROW(decode_append(k,v,base,l_.stride*page_rows,position,stream));
    }

    // Graph address is immutable for the store lifetime. The owner writes
    // this pinned table before attentionOut and joins its readers at the
    // same router/readback fences that allow the asynchronous copy source
    // to be reused. No wait changes and no graph updates on replay.
    bool continuous_prefix(int position, kv::PageView* table) {
        if (!active_ || sealed_ || position!=position_ || position<0 || end_!=position+1 || !table ||
            !mapped_descriptors_ || !descriptor_offset(1) || position>=2048 ||
            trace_.is_open() || groups_.is_open() || pending_>=0) return false;
        // A missing page needs the original selection/readback and eviction
        // protocol. Check every layer before making any reservation.
        for (int l=0;l<layers;++l)
            for (int p=0;p<position/page_rows;++p)
                if (pages_[l*l_.pages+p].slot<0) return false;
        for (int l=0;l<layers;++l) {
            append(l,position);
            PagedAttention op{};
            op.start=position;
            op.tokens=1;
            op.capacity=l_.capacity;
            op.page_rows=page_rows;
            op.pages={table,size_t(1+position/page_rows)};
            op.phase=kv::Phase::decode;
            if (!resident_prefix(l,op,table,true)) throw std::logic_error("Lost continuous KV prefix");
        }
        return true;
    }
    void capture_descriptors(kv::PageView* table, const int* position, cudaStream_t stream, int layer=0) {
        if (mapped_descriptors_)
            CUDA_CHECK_THROW(decode_descriptors(table,mapped_descriptors_+descriptor_offset(layer),position,stream));
    }

    // Mask-31 decode only. The previous layer's mapped router event has
    // joined every earlier attention reader, including any overflow gather
    // and transfer. No replica is restored or evicted here. Supply a superset
    // of valid page views, leaving the actual sparse IDs and reduction order
    // entirely on device. Traced selections always take the regular path.
    bool resident_prefix(int layer, const PagedAttention& op, kv::PageView* table,
                         bool attention_graph = false) {
        if (!active_ || sealed_ || layer<0 || layer>=layers || pending_>=0 ||
            trace_.is_open() || groups_.is_open() || op.phase!=kv::Phase::decode ||
            position_>=2048 || op.start!=position_ || op.tokens!=1 ||
            end_!=position_+1 || next_[layer]!=end_ || op.capacity!=l_.capacity ||
            op.page_rows!=page_rows || !table || op.pages.data!=table ||
            op.pages.count!=size_t(1+position_/page_rows)) return false;
        const int cutoff = position_/page_rows;
        for (int p=0; p<cutoff; ++p)
            if (pages_[layer*l_.pages+p].slot<0) return false;

        // Through 512 complete groups all causal pages fit the selection.
        // The normal no-fault path touches them in ascending physical order.
        QSA_RANGE("QSA.kv_lookup");
        auto* views = static_cast<kv::PageView*>(table_.base())+descriptor_offset(layer);
        auto& last = last_[layer];
        last.clear();
        for (int p=0; p<cutoff; ++p) {
            const int key = layer*l_.pages+p;
            views[p] = {replica(key),page_rows,kv::Format::bf16};
            last.push_back(p);
            touch(key);
            ++t_.requests;
            ++t_.hits;
            if (std::exchange(pages_[key].predicted,false)) ++t_.useful;
        }
        views[cutoff] = {active(layer,cutoff),1+position_%page_rows,kv::Format::bf16};
        const size_t size = op.pages.count*sizeof(kv::PageView);
        if (!attention_graph || !mapped_descriptors_)
            CUDA_CHECK_THROW(cudaMemcpyAsync(table,views,size,cudaMemcpyHostToDevice,nullptr));
        t_.h2d += size;
        t_.peak_device = (std::max)(t_.peak_device,l_.dirty+size_t(used_)*bytes);
        return true;
    }

    // Called before the projections, on the decoder's single owner thread.
    // Only earlier observed selections can predict a future working set.
    void prefetch(int layer) {
        QSA_RANGE("QSA.kv_predict");
        if (!active_ || sealed_ || layer<0 || layer>=layers || pending_>=0)
            throw std::logic_error("QSA RAM prefetch ordering");
        if (!async_ || last_[layer].empty() || last_[layer].size()>size_t(slots_)) return;
        bool started = false;
        for (int p:last_[layer]) {
            int key = layer*l_.pages+p;
            if (pages_[key].slot>=0) touch(key);
        }
        for (int p:last_[layer]) {
            int key = layer*l_.pages+p;
            if (pages_[key].slot>=0) continue;
            if (!started) {
                consumed_.record(nullptr);
                consumed_.wait(transfer_);
                // Previous attend joins demand DMA before dispatch. The
                // CPU-side wait on its ticket releases the pinned lane.
                if (cursor_) uploaded_.sync();
                cursor_ = 0;
                started = true;
            }
            restore(key,true);
        }
        if (started) {
            flush_run();
            ready_.record(transfer_);
        }
        pending_ = started ? layer : -1;
    }

    template<class Launch>
    void attend(int layer, PagedAttention op, kv::PageView* table, Launch launch,
                bool attention_graph = false) {
        if (table!=op.pages.data || (pending_>=0 && pending_!=layer))
            throw std::logic_error("QSA RAM mismatched prediction or table");
        if (pending_>=0) {
            ready_.wait(nullptr);
            pending_ = -1;
        }
        select(layer,op);
        QSA_RANGE("QSA.kv_service");
        const auto faults = t_.faults;
        const auto start = Clock::now();
        auto* views = static_cast<kv::PageView*>(table_.base());
        const bool tiled = demand_.size()>size_t(slots_);
        // Touch all hits first. No page in this slice can be chosen as a
        // victim while admitting faults when its union fits the slot count.
        for (int p:demand_) {
            int key = layer*l_.pages+p;
            auto& page = pages_[key];
            ++t_.requests;
            if (page.slot>=0) {
                touch(key);
                ++t_.hits;
                if (std::exchange(page.predicted,false)) ++t_.useful;
                views[p].data = replica(key);
            }
        }
        for (int p:demand_) {
            if (views[p].data) continue;
            if (tiled) {
                ++t_.faults;
                continue;
            }
            int key = layer*l_.pages+p;
            restore(key,false);
            views[p].data = replica(key);
        }
        flush_run();
        const auto missing = t_.faults-faults;
        // Reuse the existing rank buffer as a transient page union. It
        // has exactly one reader epoch, fenced by the next ID readback.
        // Keep decode on the row gather to avoid full-page amplification.
        const bool shared = tiled && op.tokens>=8 && missing<=support/bytes;
        if (shared) {
            size_t used = 0;
            auto* dst = static_cast<unsigned char*>(packed_.base());
            for (int p:demand_) {
                if (views[p].data) continue;
                const int key = layer*l_.pages+p;
                if (!pages_[key].generation) throw std::logic_error("Missing sealed page");
                std::memcpy(dst+used,original(key),bytes);
                views[p].data = fallback_.get()+used;
                used += bytes;
            }
            CUDA_CHECK_THROW(cudaMemcpyAsync(fallback_.get(),dst,used,cudaMemcpyHostToDevice,nullptr));
            t_.payload_h2d += used;
            t_.h2d += used;
        }
        const size_t size = op.pages.count*sizeof(kv::PageView);
        // Tiled overflow bypasses attentionOut and still needs its table.
        if (!attention_graph || !mapped_descriptors_ || tiled)
            CUDA_CHECK_THROW(cudaMemcpyAsync(table,views,size,cudaMemcpyHostToDevice,nullptr));
        else if (const auto offset=descriptor_offset(layer))
            std::memcpy(views+offset,views,size);
        t_.h2d += size;
        t_.peak_device = (std::max)(t_.peak_device,l_.dirty+size_t(used_)*bytes);
        op.sparse = true;
        if (tiled && !shared) {
            overflow(layer,op);
            return;
        }
        if (missing) {
            uploaded_.record(shared ? nullptr : transfer_);
            if (async_) uploaded_.wait(nullptr);
            else uploaded_.sync();
            t_.fault_ns += ns(start);
        }
        if (shared) {
            t_.tiled_queries += op.tokens;
            // A null scratch tag requests ordered overflow arithmetic.
            launch(op,nullptr);
            return;
        }
        launch(op,scratch_.get());
    }
    void seal() {
        QSA_RANGE("QSA.kv_persist");
        if (!active_ || sealed_ || pending_>=0 || !std::all_of(next_.begin(),next_.end(),
                [&](int n){return n==end_;})) throw std::logic_error("Incomplete QSA RAM tile");
        // Preserve the tail in the ring. Even the largest unaligned tile
        // touches at most 65 distinct pages. Cancel never changes visible rows.
        for (int i=0;i<layers;++i)
            for (int p=position_/16;p<end_/16;) {
                const int span = (std::min)(end_/16-p,l_.stride-p%l_.stride);
                auto* dst = static_cast<unsigned char*>(dirty_.base())+
                    (i*l_.stride+p%l_.stride)*bytes;
                CUDA_CHECK_THROW(cudaMemcpyAsync(dst,active(i,p),span*bytes,cudaMemcpyDeviceToHost,nullptr));
                t_.d2h += span*bytes;
                p += span;
            }
        consumed_.record(nullptr);
        sealed_ = true;
    }
    void commit(const int* status) {
        QSA_RANGE("QSA.kv_publish");
        if (!sealed_) throw std::logic_error("Unsealed QSA RAM tile");
        CUDA_CHECK_THROW(cudaEventQuery(consumed_.value));
        if (*status) throw std::runtime_error("Invalid QSA RAM consumer");
        if (generation_>UINT64_MAX-layers*l_.stride) throw std::overflow_error("QSA RAM generation");
        for (int i=0;i<layers;++i)
            for (int p=position_/16;p<end_/16;++p) {
                const auto* src = static_cast<const unsigned char*>(dirty_.base())+
                    (i*l_.stride+p%l_.stride)*bytes;
                const int key = i*l_.pages+p;
                std::memcpy(original(key),src,bytes);
                pages_[key].generation = ++generation_;
            }
        if (trace_.is_open()) trace_.flush();
        if (groups_.is_open()) groups_.flush();
        position_=end_;
        active_=sealed_=false;
    }
    bool cancel() noexcept {
        if (active_) {
            if (cudaStreamSynchronize(nullptr)!=cudaSuccess) healthy_=false;
            if (transfer_ && cudaStreamSynchronize(transfer_)!=cudaSuccess) healthy_=false;
            clear_replicas();
            for (auto& v:last_) v.clear();
            pending_=-1;
            run_slot_=-1;
            active_=sealed_=false;
            cursor_=0;
        }
        return healthy_;
    }
    void reset() {
        if (!cancel()) throw std::runtime_error("QSA RAM stream drain");
        clear_replicas();
        for (auto& v:last_) v.clear();
        std::fill(pages_.begin(),pages_.end(),Page{});
        position_=end_=0;
        cursor_=0;
    }
private:
    int pending_ = -1;
};
} // namespace blackwell::qwen4
#endif
