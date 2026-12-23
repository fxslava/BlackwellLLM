#pragma once
#include "common.h"
#include "q4_dma.h"
#include <array>
#include <chrono>
#include <cstdio>

namespace blackwell::qwen4::decoder_detail {

enum class Region { front, after_attention, router, shared, residents, before_ple, head,
                    attention, attentionPool, attentionLong, attentionLongPool, attentionOut, count };

#include "q4_continuous.h"

// One immutable dispatch table per generation owner. Graphs bind that owner's
// weights, decoder workspace, cache and shadow state. Only the engine thread
// touches this table. Capture on a private stream, replay on the same legacy
// FIFO as eager producers and their existing event hand-offs.
class NativeGraphs {
    using Clock = std::chrono::steady_clock;
    static constexpr int layers = 40;
    static constexpr int regions = static_cast<int>(Region::count);
    std::array<cudaGraphExec_t, 2*layers*regions> exec_{};
    unsigned mask_, fusion_;
    std::unique_ptr<OracleDma> dma_;
    int posted_front_ = -1, posted_shared_ = -1;
    std::unique_ptr<Continuous> continuous_;
    size_t before_ = 0;
    const int* position_;
    int* mirror_;
    cudaStream_t capture_ = nullptr;
    bool building_ = true;
    const float* first_;
    const float* second_ = nullptr;
    int plane_ = 0;
    size_t graphs_ = 0, nodes_ = 0;
    double capture_ms_ = 0, instantiate_ms_ = 0, upload_ms_ = 0;
    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }
    struct Definition {
        cudaGraph_t graph = nullptr;
        ~Definition() { if (graph) cudaGraphDestroy(graph); }
    };

public:
    NativeGraphs(unsigned mask, const int* position, const float* first, int* mirror = nullptr, unsigned fusion = 0, ExclusiveExperts* experts = nullptr)
        : mask_(mask), fusion_(fusion), position_(position), mirror_(mirror), first_(first) {
        const auto mode = Forecast::option("BW17_DMA");
        const auto submission = Forecast::option("BW18_ORDER");
        if (!submission.empty()) {
            if (mask!=31 || fusion!=7095 || !mirror || !mode.empty() ||
                !Forecast::option("BW18_LAYERS").empty() ||
                Forecast::option("BW15_MODE")!="oracle" || Forecast::knob("BW15_H",2,1,39)!=2)
                throw std::invalid_argument("BW18_ORDER requires independent Oracle +2 max14");
            if (submission=="compute") order=Order::compute;
            else if (submission=="dma") order=Order::dma;
            else if (submission=="interleave") order=Order::interleave;
            else if (submission=="advance") order=Order::advance;
            else if (submission=="flush") order=Order::flush;
            else throw std::invalid_argument("Invalid BW18_ORDER");
            std::fprintf(stderr,"[wave18-order] mode=%s\n",submission.c_str());
        }
        if (!mode.empty()) {
            if (mask!=31 || fusion!=7095) throw std::invalid_argument("BW17_DMA needs max14");
            dma_ = std::make_unique<OracleDma>(mode);
        }
        const auto width=Forecast::knob("BW18_LAYERS",0,1,39);
        if (width) {
            if (mask!=31 || fusion!=7095 || dma_ || !experts || !mirror)
                throw std::invalid_argument("BW18_LAYERS requires max14 without DMA graphs");
            continuous_=std::make_unique<Continuous>(int(width),experts->oracle_rows());
        }
        size_t total;
        CUDA_CHECK_THROW(cudaMemGetInfo(&before_,&total));
        CUDA_CHECK_THROW(cudaStreamCreateWithFlags(&capture_,cudaStreamNonBlocking));
    }
    NativeGraphs(const NativeGraphs&) = delete;
    NativeGraphs& operator=(const NativeGraphs&) = delete;
    ~NativeGraphs() {
        if (building_) cudaStreamSynchronize(capture_);
        for (auto handle : exec_) if (handle) cudaGraphExecDestroy(handle);
        cudaStreamDestroy(capture_);
    }
    Continuous* continuous() const { return continuous_.get(); }
    int plane() const { return plane_; }
    OracleDma* dma() const { return dma_.get(); }
    enum class Order { original, compute, dma, interleave, advance, flush };
    Order order=Order::original;
    bool projected(int layer) const { return posted_front_==layer || (dma_ && dma_->ahead==layer); }
    void post(Region region,int layer) {
        if (building_ || layer<2 || layer>=40 || (region!=Region::front && region!=Region::shared))
            throw std::logic_error("Invalid early launch");
        run(region,layer,[](cudaStream_t){});
        (region==Region::front ? posted_front_ : posted_shared_)=layer;
    }
    int* mirror() const { return mirror_; }
    bool fused(unsigned bit) const { return (fusion_ & bit) != 0; }
    bool hc() const { return mask_ & 1; }
    bool shared() const { return mask_ & 2; }
    bool experts() const { return mask_ & 4; }
    bool attention() const { return mask_ & 8; }
    bool building() const { return building_; }
    const int* position() const { return position_; }
    void select(const float* pending) {
        if (building_ && pending != first_ && !second_) second_ = pending;
        if (!pending || (pending != first_ && pending != second_))
            throw std::logic_error("Stale native graph state");
        plane_ = pending != first_;
        posted_front_ = posted_shared_ = -1;
        if (dma_) {
            dma_->plane = plane_;
            dma_->ahead = -1;
        }
    }

    template<class Emit>
    void run(Region region, int layer, Emit&& emit) {
        // Only recurrent and indexer nodes can reference a rotating plane.
        const bool rotates = (region == Region::front && layer%4 != 3) ||
            (region >= Region::attention && region < Region::attentionOut);
        if (building_ && plane_ && !rotates) return;
        auto& handle = exec_.at(((rotates ? plane_ : 0)*layers+layer)*regions+int(region));
        if (!building_) {
            if (region==Region::front && posted_front_==layer) { posted_front_=-1; return; }
            if (region==Region::shared && posted_shared_==layer) { posted_shared_=-1; return; }
            if (dma_ && dma_->ahead==layer) {
                if (region==Region::front) return;
                if (region==Region::shared && dma_->shared(layer)) {
                    dma_->join_shared(layer);
                    return;
                }
            }
            if (!handle) throw std::logic_error("Missing native graph binding");
            CUDA_CHECK_THROW(cudaGraphLaunch(handle,nullptr));
            return;
        }
        if (handle) throw std::logic_error("Duplicate native graph binding");
        Definition def;
        auto start = Clock::now();
        CUDA_CHECK_THROW(cudaStreamBeginCapture(capture_,cudaStreamCaptureModeThreadLocal));
        try {
            emit(capture_);
        } catch (...) {
            cudaStreamEndCapture(capture_,&def.graph);
            throw;
        }
        CUDA_CHECK_THROW(cudaStreamEndCapture(capture_,&def.graph));
        size_t count = 0;
        CUDA_CHECK_THROW(cudaGraphGetNodes(def.graph,nullptr,&count));
        if (!count) throw std::logic_error("Empty native graph");
        capture_ms_ += elapsed(start);
        start = Clock::now();
        CUDA_CHECK_THROW(cudaGraphInstantiate(&handle,def.graph,0));
        instantiate_ms_ += elapsed(start);
        if (dma_ && dma_->unified()) {
            if (region==Region::front)
                dma_->front[layer+40*(rotates ? plane_ : 0)] = std::exchange(def.graph,nullptr);
            else if (region==Region::shared)
                dma_->resident[layer] = std::exchange(def.graph,nullptr);
        }
        if (continuous_)
            continuous_->keep(((rotates ? plane_ : 0)*layers+layer)*regions+int(region),std::exchange(def.graph,nullptr));
        nodes_ += count;
        ++graphs_;
    }

    void upload() {
        if (!building_) throw std::logic_error("Native graphs already uploaded");
        const auto start = Clock::now();
        for (auto handle : exec_) if (handle) CUDA_CHECK_THROW(cudaGraphUpload(handle,capture_));
        CUDA_CHECK_THROW(cudaStreamSynchronize(capture_));
        upload_ms_ = elapsed(start);
        if (continuous_) continuous_->build(capture_);
        building_ = false;
        size_t after, total;
        CUDA_CHECK_THROW(cudaMemGetInfo(&after,&total));
        std::fprintf(stderr,"[graph-memory] free_delta_bytes=%lld table_bytes=%zu\n",
                     static_cast<long long>(before_)-static_cast<long long>(after),sizeof(*this));
        std::fprintf(stderr,"[native-graphs] mask=%u graphs=%zu nodes=%zu capture_ms=%.3f instantiate_ms=%.3f upload_ms=%.3f\n",
                     mask_,graphs_,nodes_,capture_ms_,instantiate_ms_,upload_ms_);
    }
};

} // namespace blackwell::qwen4::decoder_detail
