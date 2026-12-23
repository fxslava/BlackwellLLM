#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "kernels/moe_router.cuh"
#include "kernels/q4_gemm.cuh"
#include "moe_storage.h"
#include "q4_record.h"
#include "q4_wave16.h"
#include "memory_pool.h"
#include "q4_hybrid.h"
#include <cstring>
#include <cfloat>
#include <stop_token>
#include <stdexcept>
#include <bitset>
#include <cmath>
#include <functional>
#include <type_traits>
#include <span>

namespace blackwell::qwen4 {

// Q4 validates the entire route before dispatch. ExpertCache owns all
// residency, staging, last-use ordering, reset and cancellation state.
class ExclusiveExperts {
public:
    static constexpr size_t flags_per_expert = 7; // block scales + three quantize/GEMM pairs
    static constexpr size_t batch_flags = moe::ExpertCache::kBatch * flags_per_expert;
    // One owner validates all eight ranks before dispatch. The host arrays
    // are reused after each synchronous permutation upload, never by workers.
    struct Route {
        std::array<int,8> ids;
        std::array<float,8> scores;
    };
    static_assert(std::is_trivially_copyable_v<Route> && sizeof(Route) == 16*sizeof(float));
    struct OracleBinding {
        alignas(16) Route route;
        moe::ExpertCache::OracleRow projection;
        ResidencyPacket packet;
        int invalid;
    };
    static size_t oracle_pinned() {
        return Forecast::option("BW18_LAYERS").empty() ? 0 : sizeof(OracleBinding)*40;
    }
    struct Routes {
        static constexpr int capacity = 8*1024;
        std::array<int,capacity> selected, order;
        std::array<float,capacity> probabilities;
    };

    static size_t projection_bytes(unsigned mask) {
        const size_t extra=Forecast::option("BW161_DELIVERY").empty() ? 0 : 8*sizeof(int);
        return mask & 512 ? sizeof(ResidencyPacket)+256*sizeof(int)*(mask&1024 ? 40 : 1)+extra : 0;
    }

private:
    using Cache = moe::ExpertCache;
    struct Batch {
        // Only the six immutable scalar launch arguments per expert. The
        // cache owns the exclusive full record including these scalars.
        std::vector<std::array<float,6>> factors;
        cudaStream_t compute = nullptr;
        cudaEvent_t inputs = nullptr;
        PinnedHostPool flags{batch_flags*sizeof(int)};
        int* mapped = nullptr;
        Routes routes;
        PinnedHostPool route;
        PinnedHostPool projection;
        PinnedHostPool oracle_rows{oracle_pinned()};
        DeviceBuffer<BankGroup> provisional;
        DeviceBuffer<int> directory;
        ResidencyView view{};
        DeviceBuffer<DeliveryStage> stage;
        std::array<const uint8_t*,40> mapped_layers{};
        std::array<std::bitset<256>,40> recent{};
        cudaEvent_t visible = nullptr;
        bool posted_route = false;
        std::unique_ptr<DecodeGraph> graph;
        std::unique_ptr<NativeExpertGraphs> native;
        bool early_shared = false;
        ScatterPlacement scatter = ScatterPlacement::expert;

        Batch(const Cache::Preload& source, const Cache::MigrationConfig& config) {
            if (config.early_shared && !config.async_route)
                throw std::invalid_argument("Q4 early shared needs pinned route");
            early_shared = config.early_shared;
            if (config.async_route && !config.group_decode)
                throw std::invalid_argument("Q4 pinned route needs grouped decode");
            if (source.raw_bytes != Nvfp4Record::raw || !source.read ||
                source.records > source.host_budget / Nvfp4Record::stride)
                throw std::invalid_argument("Q4 async record geometry");
            factors.resize(source.records);
            if (config.async_route) route.reserve(sizeof(Route)+Forecast::hidden_bytes()+Wave16::bytes());
            if (config.mapped_status) {
                if (!config.group_decode)
                    throw std::invalid_argument("Q4 mapped status needs grouped decode");
                void* device = nullptr;
                CUDA_CHECK_THROW(cudaHostGetDevicePointer(&device,flags.base(),0));
                if (!device) throw std::runtime_error("Q4 missing mapped status address");
                mapped = static_cast<int*>(device);
            }
            CUDA_CHECK_THROW(cudaStreamCreateWithFlags(&compute,cudaStreamNonBlocking));
            try {
                CUDA_CHECK_THROW(cudaEventCreateWithFlags(&inputs,cudaEventDisableTiming));
                if (config.async_route)
                    CUDA_CHECK_THROW(cudaEventCreateWithFlags(&visible,cudaEventDisableTiming));
            } catch (...) {
                if (inputs) cudaEventDestroy(inputs);
                cudaStreamDestroy(compute);
                throw;
            }
        }
        ~Batch() {
            cudaStreamSynchronize(compute);
            native.reset();
            if (visible) cudaEventDestroy(visible);
            cudaEventDestroy(inputs);
            cudaStreamDestroy(compute);
        }
        Cache::Preload bind(Cache::Preload source) {
            source.read = [this,read=source.read](size_t key, std::span<uint8_t> dst) {
                read(key,dst);
                std::memcpy(factors.at(key).data(),dst.data()+Nvfp4Record::pair_offset(0),6*sizeof(float));
            };
            return source;
        }
    };
public:
    ExclusiveExperts(const moe::ExpertCache::Preload& source, size_t slots)
        : experts_(checked_count(source.experts_per_layer)), cache_(source, slots) {}

    ExclusiveExperts(const Cache::Preload& source, size_t slots, Cache::MigrationConfig config)
        : stream_layers_(config.stream_layers), group_decode_(config.group_decode), skip_clear_(config.skip_merge_clear), experts_(checked_count(source.experts_per_layer)), batch_(std::make_unique<Batch>(source,config)),
          cache_(batch_->bind(source),slots,config) {
        if (config.graph_decode) {
            if (!config.group_decode) throw std::invalid_argument("Q4: graph requires grouped decode");
            batch_->graph = std::make_unique<DecodeGraph>();
            CUDA_CHECK_THROW(batch_->graph->initialize(batch_->compute));
        }
        if (config.routing & 512) {
            if (Forecast::enabled()) {
                if (config.routing!=6656 || !config.direct_budget || !config.async_route ||
                    !config.native_experts || !config.defer_status || !config.split_decode || config.elastic)
                    throw std::invalid_argument("Wave 15 requires the fixed max14 plan");
                forecast_ = std::make_unique<Forecast>();
            }
            if (Wave16::enabled()) {
                if (config.routing!=6656 || !config.direct_budget || !config.async_route ||
                    !config.native_experts || !config.defer_status || !config.split_decode || config.elastic ||
                    (forecast_ && forecast_->mode!="baseline"))
                    throw std::invalid_argument("Wave 16 requires pinned max14 without prediction");
                wave_=std::make_unique<Wave16>(features(),batch_->compute);
            }
            auto& b = *batch_;
            b.projection.reserve(projection_bytes(config.routing));
            void* ptr = nullptr;
            CUDA_CHECK_THROW(cudaHostGetDevicePointer(&ptr,b.projection.base(),0));
            auto* packet = static_cast<ResidencyPacket*>(ptr);
            b.provisional.allocate(1);
            if (config.routing & 1024) b.directory.allocate(40*256);
            b.view = {reinterpret_cast<int*>(packet+1), b.directory.get(),packet,
                      cache_.projected_base(),int(slots),b.provisional.get()};
            const auto delivery=Forecast::option("BW161_DELIVERY");
            if (!delivery.empty()) {
                if (config.routing!=6656 || !config.direct_budget || !config.async_route ||
                    !config.native_experts || !config.defer_status || !config.split_decode || config.elastic ||
                    wave_ || (forecast_ && forecast_->mode!="baseline"))
                    throw std::invalid_argument("Wave 16.1 delivery requires pinned max14 without prediction or CPU");
                if (delivery=="direct") b.view.delivery=Delivery::direct;
                else if (delivery=="sm") b.view.delivery=Delivery::sm;
                else if (delivery=="adaptive") b.view.delivery=Delivery::adaptive;
                else if (delivery=="promote") b.view.delivery=Delivery::promote;
                else throw std::invalid_argument("Invalid BW161_DELIVERY");
                b.stage.allocate(1);
                b.view.stage=b.stage.get();
                for (size_t i=0;i<40;++i) b.mapped_layers[i]=cache_.mapped_layer(i);
                std::fprintf(stderr,"[expert-delivery] mode=%s stage_bytes=%zu updates=0\n",
                             delivery.c_str(),b.stage.size_bytes());
            }
        }
        const auto placement=Forecast::option("BW17_SCATTER");
        if (!placement.empty()) {
            if (config.routing!=6656 || !config.direct_budget || !config.async_route ||
                !config.native_experts || !config.defer_status || !config.split_decode || config.elastic ||
                !config.mapped_status || wave_ || batch_->view.delivery!=Delivery::dma)
                throw std::invalid_argument("Wave 17 scatter requires pinned max14 GPU decode");
            if (placement=="s7") batch_->scatter=ScatterPlacement::s7;
            else if (placement=="trim") batch_->scatter=ScatterPlacement::trim;
            else if (placement=="graph") batch_->scatter=ScatterPlacement::graph;
            else if (placement=="fused") batch_->scatter=ScatterPlacement::fused;
            else if (placement=="early") batch_->scatter=ScatterPlacement::early;
            else throw std::invalid_argument("Invalid BW17_SCATTER");
            std::fprintf(stderr,"[scatter] placement=%s updates=0\n",placement.c_str());
        }
        if (config.native_experts) {
            size_t before, after, total;
            CUDA_CHECK_THROW(cudaMemGetInfo(&before,&total));
            batch_->native = std::make_unique<NativeExpertGraphs>();
            CUDA_CHECK_THROW(batch_->native->initialize(batch_->compute,config.inline_scales,batch_->scatter));
            CUDA_CHECK_THROW(cudaMemGetInfo(&after,&total));
            std::fprintf(stderr,"[expert-memory] free_delta_bytes=%lld\n",
                         static_cast<long long>(before)-static_cast<long long>(after));
        }
    }

    ExclusiveExperts(const Cache::Preload& source, size_t slots, Cache::MigrationConfig config,
                     HybridConfig mode) : ExclusiveExperts(source,slots,config) {
        if (mode.mode != HybridMode::gpu) hybrid_ = std::make_unique<HybridRuntime>(mode);
    }
    // Phase changes preserve cache ownership, teams, streams and pinned buffers.
    // GPU phases take the original dispatch path even on a hybrid owner.
    void set_mode(HybridMode mode) {
        if (tile_active_) throw std::logic_error("Active Q4 tile");
        if (!hybrid_) {
            if (mode != HybridMode::gpu) throw std::invalid_argument("GPU-only Q4 owner");
            return;
        }
        (void)cache_.free_slots(); // reject a reentrant migration callback
        hybrid_->set_mode(mode);
    }
    bool hybrid() const { return hybrid_ && hybrid_->enabled(); }
    const HybridRow& last_row() const {
        if (!hybrid()) throw std::logic_error("No active hybrid mode");
        return hybrid_->last();
    }
    [[nodiscard]] moe::HostLease lease_host(size_t layer, int expert) {
        return cache_.lease_host(layer, expert);
    }
    size_t host_completions(size_t layer, int expert) const {
        return cache_.host_completions(layer, expert);
    }
    size_t pinned_bytes() const {
        return cache_.pinned_bytes() + (hybrid_ ? hybrid_->pinned_bytes() : 0)
             + (batch_ ? batch_->oracle_rows.capacity() : 0)
             + (batch_ ? batch_->flags.capacity() + batch_->route.capacity() + batch_->projection.capacity() : 0);
    }
    static size_t auxiliary_pinned(bool hybrid, bool async_route = false) {
        return batch_flags*sizeof(int) + oracle_pinned() + (hybrid ? HybridTransport::staging_bytes : 0)
             + (async_route ? sizeof(Route)+Forecast::hidden_bytes()+Wave16::bytes() : 0);
    }

    ResidencyView residency(int layer=0) const {
        if (!batch_ || !batch_->view.group) throw std::logic_error("Missing GPU residency binding");
        auto view=batch_->view;
        view.mapped_layer=batch_->mapped_layers.at(layer);
        return view;
    }
    PinnedHostPool& oracle_rows() {
        if (!batch_ || !batch_->oracle_rows.capacity() || !forecast_ || forecast_->mode!="oracle" ||
            forecast_->h!=2 || forecast_->dry || forecast_->budget!=8 || forecast_->partition ||
            scatter()!=ScatterPlacement::early || wave_)
            throw std::logic_error("Missing continuous Oracle bindings");
        return batch_->oracle_rows;
    }
    Cache& oracle_cache() { return cache_; }
    Forecast& oracle_plan() {
        if (!forecast_ || forecast_->mode!="oracle" || forecast_->h!=2 || forecast_->dry ||
            forecast_->budget!=8 || forecast_->partition || !batch_ ||
            scatter()!=ScatterPlacement::early || wave_ || forecast_->cursor%40 ||
            forecast_->cursor+40>forecast_->oracle.size())
            throw std::logic_error("Continuous decode requires max14 Oracle +2 and early scatter");
        return *forecast_;
    }
    Wave16* wave16() const { return wave_.get(); }
    int gate_horizon() const {
        return forecast_ && forecast_->mapped_gate() ? static_cast<int>(forecast_->h) : 0;
    }
    void capture_features(const float* x,cudaStream_t producer) {
        if (forecast_ && forecast_->width)
            CUDA_CHECK_THROW(cudaMemcpyAsync(features(),x,forecast_->width,cudaMemcpyDeviceToHost,producer));
    }
    float* features() const {
        return reinterpret_cast<float*>(static_cast<Route*>(batch_->route.base())+1);
    }
    template<class Dma>
    void prepare_dma(Dma& dma,size_t count) {
        if (!forecast_ || forecast_->mode!="oracle" || forecast_->h!=2 || forecast_->dry ||
            forecast_->budget!=8 || forecast_->partition || !batch_ || !batch_->projection.base())
            throw std::invalid_argument("BW17_DMA requires the fixed Oracle +2 path");
        auto* packet = static_cast<ResidencyPacket*>(batch_->projection.base());
        dma.prepare(cache_,*forecast_,reinterpret_cast<int*>(packet+1),count,batch_->view.capacity);
    }
    void forecast(size_t layer, const Route& route, const std::array<int,8>& sorted, unsigned hits,
                  Cache::PrefetchSink* sink = nullptr) {
        if (forecast_) {
            auto* packet = static_cast<const ResidencyPacket*>(batch_->projection.base());
            forecast_->submit(cache_,layer,route.ids,sorted,hits,features(),reinterpret_cast<const int*>(packet+1),sink);
        }
    }
    void project_layer(size_t layer) {
        auto* packet = static_cast<ResidencyPacket*>(batch_->projection.base());
        auto* projected=reinterpret_cast<int*>(packet+1);
        const auto mode=batch_->view.delivery;
        if (mode==Delivery::sm || mode==Delivery::adaptive)
            cache_.stage_destinations({projected+256,mode==Delivery::sm ? 8u : 3u});
        cache_.project_layer(projected,layer,batch_->view.directory!=nullptr);
    }
    const ResidencyPacket* check_projection(size_t layer, const std::array<int,8>& sorted) const {
        if (wave_ && wave_->routing) {
            auto& p=wave_->packet;
            p={};
            for (int i=0;i<8;++i) {
                p.slots[i]=cache_.projected_slot(layer,sorted[i]);
                if (p.slots[i]<0) p.missing[p.count++]=i;
                else p.hits|=1u<<i;
            }
            return &p;
        }
        const auto& p = *static_cast<const ResidencyPacket*>(batch_->projection.base());
        unsigned miss = 0, hits = 0;
        for (int i=0; i<8; ++i) {
            if (p.slots[i]!=cache_.projected_slot(layer,sorted[i]))
                throw std::logic_error("Stale GPU slot");
            if (p.slots[i]>=0) {
                hits |= 1u<<i;
            } else if (p.missing[miss++]!=i) throw std::logic_error("Bad GPU miss list");
            if (p.slots[i]>=0 || delivery_path(batch_->view.delivery,p.count)==Delivery::direct) {
                const auto* scales = factors(layer,sorted[i]);
                for (int j=0; j<6; j+=2) {
                    const float a = scales[j], b = scales[j+1];
                    if (a<512*FLT_MIN || !std::isfinite((a*448.f)*6.f) ||
                        !(a*b>0) || !std::isfinite(a*b))
                        throw std::runtime_error("Invalid resident factors");
                }
            }
        }
        if (p.hits!=hits || p.count!=miss) throw std::logic_error("Bad GPU hit mask");
        return &p;
    }

    // Top-8 writes adjacent IDs and scores on the legacy stream. The host
    // needs both before issuing leases or launching a resident rank.
    int* route_mirror() const {
        if (!batch_ || !batch_->visible || batch_->early_shared)
            throw std::logic_error("Invalid mapped route owner");
        void* mirror = nullptr;
        CUDA_CHECK_THROW(cudaHostGetDevicePointer(&mirror,batch_->route.base(),0));
        if (!mirror) throw std::runtime_error("Missing mapped route address");
        return static_cast<int*>(mirror);
    }
    void post_route() {
        if (!batch_ || !batch_->visible || batch_->posted_route)
            throw std::logic_error("Invalid advance route");
        CUDA_CHECK_THROW(cudaEventRecord(batch_->visible,nullptr));
        batch_->posted_route=true;
    }
    void upload_prediction(size_t target,int id,size_t slot,cudaStream_t transfer) {
        cache_.upload_record(target,id,slot,transfer);
    }
    void read_route(Route& out, const int* ids) { read_route(out,ids,[] {}); }
    template<class Prepare>
    void read_route(Route& out, const int* ids, Prepare&& prepare, bool mirrored = false, bool ahead = false) {
        if (!batch_ || !batch_->visible) {
            CUDA_CHECK_THROW(cudaMemcpy(&out,ids,sizeof(out),cudaMemcpyDeviceToHost));
            return;
        }
        try {
            // The optional graph writes this row directly. Both paths use
            // the same producer event before the first CPU load and reuse.
            if (!mirrored)
                CUDA_CHECK_THROW(cudaMemcpyAsync(batch_->route.base(),ids,sizeof(out),
                                                cudaMemcpyDeviceToHost,nullptr));
            if (batch_->posted_route) batch_->posted_route=false;
            else CUDA_CHECK_THROW(cudaEventRecord(batch_->visible,nullptr));
            // The route row is immutable in pinned memory after the event.
            // Independent kernels on the producer stream can follow the copy
            // while the CPU waits. No lease or status is published here.
            if (batch_->early_shared || ahead) prepare();
            CUDA_CHECK_THROW(cudaEventSynchronize(batch_->visible));
        } catch (...) {
            // Even failure to record the fence may leave a copy in flight.
            cudaStreamSynchronize(nullptr);
            throw;
        }
        if (!wave_ || !wave_->routing) std::memcpy(&out,batch_->route.base(),sizeof(out));
    }
    HybridStats worker_stats() const { return hybrid_ ? hybrid_->stats() : HybridStats{}; }
    bool early_demand() const { return cache_.early_demand(); }
    bool precleared() const { return cache_.precleared(); }
    size_t free_slots() const { return cache_.free_slots(); }
    cudaStream_t stream() const { return batch_ ? batch_->compute : nullptr; }
    void begin_token(uint64_t sequence, size_t rows = 1) {
        if (batch_) cache_.begin_token(sequence,rows);
    }
    const float* factors(size_t layer, int id) const {
        return batch_ ? batch_->factors.at(layer*experts_ + id).data() : nullptr;
    }
    // The nonblocking stream can start only after all route inputs are
    // published. No result or scratch is reused until every status passes.
    void check_batch(const int* flags) {
        copy_status(flags);
        CUDA_CHECK_THROW(cudaStreamSynchronize(stream()));
        verify_status();
    }
    DecodeGraph* decode_graph() const { return batch_ ? batch_->graph.get() : nullptr; }
    NativeExpertGraphs* native_experts() const { return batch_ ? batch_->native.get() : nullptr; }
    ScatterPlacement scatter() const { return batch_ ? batch_->scatter : ScatterPlacement::expert; }
    bool group_decode() const { return group_decode_; }
    int* mapped_status() const { return batch_ ? batch_->mapped : nullptr; }
    void reset_mapped_status() {
        // Only the GPU may write this word during the group. Host access
        // is bracketed by the prior join and the first reader launch.
        if (!mapped_status() || cache_.pending_group())
            throw std::logic_error("Q4 status row still owned by device");
        std::memset(batch_->flags.base(),0,batch_flags*sizeof(int));
    }
    bool skip_merge_clear() const { return group_decode_ && skip_clear_; }
    // Called after the existing route fence or final-layer join. Validate
    // the GPU probabilities and rank agreement before committing a group.
    void check_wave() {
        if (!wave_) return;
        wave_->finish();
        if (wave_->verify) {
            Route actual{};
            std::memcpy(&actual,batch_->route.base(),sizeof(actual));
            validate(actual.ids,actual.scores);
            wave_->audit_route(&actual,sizeof(actual));
            if (actual.ids!=wave_->ranked) throw std::runtime_error("CPU TopK rank mismatch");
            const auto& gpu=*static_cast<const ResidencyPacket*>(batch_->projection.base());
            if (gpu.hits!=wave_->packet.hits || gpu.count!=wave_->packet.count ||
                !std::equal(gpu.slots,gpu.slots+8,wave_->packet.slots))
                throw std::runtime_error("CPU residency disagreement");
            wave_->verify=false;
        }
    }
    void finish_pending(std::stop_token stop) {
        check_wave();
        if (cache_.pending_group()) {
            cache_.finish_group({static_cast<const int*>(batch_->flags.base()),batch_flags},stop);
        }
    }
    template<class Setup,class Launch>
    void dispatch_decode(size_t layer, std::span<const int> ids, std::span<const float> scores,
                         const int* flags, Setup&& setup, Launch&& launch, std::stop_token stop,
                         const ResidencyPacket* projected = nullptr) {
        if (!wave_ || !wave_->routing) validate(ids,scores);
        if (!group_decode_ || !flags || !batch_ || hybrid() || (batch_->mapped && flags!=batch_->mapped))
            throw std::logic_error("Q4: invalid grouped decoder");
        if (projected && (!batch_->view.group || (projected!=batch_->projection.base() && (!wave_ || projected!=&wave_->packet)) ||
                          projected->count>8 || projected->hits>255))
            throw std::logic_error("Foreign or malformed projected route");
        if (wave_ && projected) wave_->dispatch(cache_,int(layer),ids,*projected);
        unsigned hits = projected ? projected->hits : 0;
        const auto mode=batch_->view.delivery;
        const auto path=projected ? delivery_path(mode,projected->count) : Delivery::dma;
        unsigned bypass=0;
        std::span<const int> staged;
        if (path==Delivery::sm) {
            staged={reinterpret_cast<const int*>(projected+1)+256,projected->count};
        } else if (path==Delivery::direct) {
            bypass=255u^hits;
        }
        if (mode==Delivery::promote && projected) {
            // A second consecutive use triggers asynchronous promotion on
            // the copy FIFO. The current result still reads mapped memory.
            auto& previous=batch_->recent.at(layer);
            std::bitset<256> current;
            for (size_t i=0;i<ids.size();++i) {
                if (previous.test(ids[i])) bypass &= ~(1u<<i);
                current.set(ids[i]);
            }
            previous=current;
        }
        auto first = [&](std::span<const uint8_t* const> records, unsigned mask) {
            hits = mask;
            launch(records,hits,true);
        };
        // An eager one-row prefill has no projected packet. It keeps the
        // original expert stream and status/event discipline.
        using Schedule = Cache::GroupStream;
        const auto schedule = !projected || scatter()==ScatterPlacement::expert ? Schedule::expert :
            scatter()==ScatterPlacement::s7 ? Schedule::producer_control : Schedule::producer;
        auto prepare = [&] {
            setup(hits!=0);
            if (schedule==Schedule::expert) fence_inputs();
            else if (schedule==Schedule::producer_control) {
                CUDA_CHECK_THROW(cudaEventRecord(batch_->inputs,nullptr));
                CUDA_CHECK_THROW(cudaStreamWaitEvent(nullptr,batch_->inputs,0));
            }
        };
        auto issue = [&](std::span<const uint8_t* const> records) {
            // Direct reads finished every row on the producer FIFO.
            // Reuse the native terminal scatter and its sticky status join.
            launch(records,path==Delivery::direct ? 255u : hits,false);
            if (!batch_->mapped) copy_status(flags);
        };
        cache_.migrate(layer,ids,stream(),{},stop,{},{},std::ref(prepare),std::ref(issue),std::ref(first),
                       projected ? std::span<const int>(projected->missing,projected->count) : std::span<const int>{},
                       wave_ && projected ? wave_->mask : 0,staged,bypass,schedule);
        if (wave_ && projected && !cache_.pending_group()) check_wave();
        if (!cache_.pending_group()) verify_status();
    }
    void resize_replicas(size_t slots) {
        if (tile_active_) throw std::logic_error("Cannot resize leased experts");
        cache_.resize_replicas(slots);
    }
    size_t device_bytes() const { return cache_.device_bytes(); }
    bool on_device(size_t layer, int expert) const { return cache_.on_device(layer, expert); }
    moe::CacheStats stats() const { return cache_.stats(); }
    [[nodiscard]] const uint8_t* acquire(size_t layer, int expert) {
        return cache_.acquire_record(layer, expert);
    }
    void release() { cache_.release(); }
    void reset_trace(bool replay) noexcept {
        if (!forecast_) return;
        if (replay) forecast_->replay_prefix();
        else forecast_->new_conversation();
    }
    void cancel() {
        if (batch_) batch_->posted_route=false;
        if (batch_ && batch_->view.group) CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
        if (batch_) CUDA_CHECK_THROW(cudaStreamSynchronize(stream()));
        if (wave_) wave_->cancel();
        if (batch_ && batch_->view.delivery==Delivery::promote) batch_->recent={};
        if (hybrid_) hybrid_->drain();
        cache_.clear();
        if (forecast_) forecast_->reset();
    }

    // One downloaded launch_router_topk row. Validate all ranks before handing
    // out the first lease. The callback enqueues only on stream().
    template<class Consume>
    void dispatch(size_t layer, std::span<const int> ids, std::span<const float> scores,
                  Consume&& consume, std::stop_token stop = {},
                  const std::function<void()>& deferred = {}) {
        validate(ids,scores);
        if (deferred && !early_demand()) throw std::logic_error("Q4: unexpected deferred setup");
        if (batch_) {
            // Callbacks are invoked inline. Reference wrappers keep large
            // captures out of std::function's heap allocation path.
            auto issue = [&](size_t i,const uint8_t* record) {
                consume(ids[i],scores[i],record);
            };
            if (deferred) {
                auto setup = [&] { deferred(); fence_inputs(); };
                cache_.migrate(layer,ids,stream(),std::ref(issue),stop,{},{},std::ref(setup));
            } else {
                fence_inputs();
                cache_.migrate(layer,ids,stream(),std::ref(issue),stop);
            }
            return;
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto* data = acquire(layer, ids[i]);
            try {
                consume(ids[i], scores[i], data);
            } catch (...) {
                cancel();
                throw;
            }
            release();
        }
    }

    template<class Prepare, class Consume>
    std::array<size_t,8> hybrid_dispatch(size_t layer, std::span<const int> ids,
            std::span<const float> scores, const float* x, float* down, int* flags,
            Prepare&& prepare, Consume&& consume, std::stop_token stop = {}, bool native = false) {
        if (!hybrid() || !flags) throw std::logic_error("Missing hybrid runtime or status");
        validate(ids,scores);
        return hybrid_->run(cache_,stream(),layer,ids,x,down,[&] {
            prepare();
            fence_inputs();
        },[&](size_t ordinal,int id,const uint8_t* src,float* dst) {
            consume(id,src,dst,flags+flags_per_expert*ordinal);
        },[&] { check_batch(flags); },stop,native);
    }

    // A group is a subset of several complete routes. Validate each full
    // row before admitting the first demand. Never normalize a subset.
    void validate_route(std::span<const int> ids, std::span<const float> scores) const {
        validate(ids,scores);
    }

    template<class Consume>
    void dispatch_group(size_t layer, std::span<const int> ids, std::span<const uint8_t> masks,
                        Consume&& consume, std::stop_token stop) {
        if (!batch_ || hybrid()) throw std::logic_error("Grouped experts require GPU execution");
        fence_inputs();
        cache_.migrate(layer,ids,stream(),consume,stop,masks);
    }

#ifdef BLACKWELL_QSA_RESEARCH
    // A separate pool for the singleton ablation. CPU work reads immutable
    // leases and returns provisional down rows. Only the owner scatters.
    void enable_singletons() {
        if (tile_active_ || hybrid() || !batch_) throw std::logic_error("Invalid CPU queue");
        for (auto& team : singleton_) team = std::make_unique<cpu::Team>(1);
    }
    auto& singleton_teams() { return singleton_; }
    void touch_singleton(size_t layer, int id) { cache_.touch_host(layer,id); }
#endif
    bool stream_layers() const { return stream_layers_; }
    Routes& routes() { return batch_->routes; }
    void prepare_layer(size_t layer, std::stop_token stop) { cache_.prepare_layer(layer,stop); }
    template<class Consume>
    void dispatch_wide(size_t layer, std::span<const int> ids, std::span<const Cache::RowUse> usage,
                       Consume&& consume, std::stop_token stop) {
        if (!batch_ || hybrid()) throw std::logic_error("Wide experts require GPU execution");
        fence_inputs();
        // migrate invokes the callback synchronously and never stores it.
        // Keep the large capture on the caller's stack.
        cache_.migrate(layer,ids,stream(),std::ref(consume),stop,{},usage);
    }
private:
    void copy_status(const int* flags) {
        CUDA_CHECK_THROW(cudaMemcpyAsync(batch_->flags.base(),flags,batch_flags*sizeof(int),
                                        cudaMemcpyDeviceToHost,stream()));
    }
    void verify_status() const {
        const auto* dst = static_cast<const int*>(batch_->flags.base());
        if (std::any_of(dst,dst+batch_flags,[](int status){ return status != 0; }))
            throw std::runtime_error("Invalid Q4 expert batch");
    }
    void fence_inputs() {
        CUDA_CHECK_THROW(cudaEventRecord(batch_->inputs,nullptr));
        CUDA_CHECK_THROW(cudaStreamWaitEvent(stream(),batch_->inputs,0));
    }
    void validate(std::span<const int> ids, std::span<const float> scores) const {
        if (ids.empty() || ids.size() > experts_ || ids.size() != scores.size())
            throw std::invalid_argument("Invalid routing shape");
        std::bitset<moe::kMaxRouterExperts> seen;
        float sum = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || size_t(ids[i]) >= experts_)
                throw std::invalid_argument("Invalid expert ID");
            if (seen.test(ids[i]) || !std::isfinite(scores[i]) || scores[i] < 0 || scores[i] > 1)
                throw std::invalid_argument("Invalid routing rank");
            seen.set(ids[i]);
            sum += scores[i];
        }
        if (std::abs(sum - 1.0f) > 1e-4f)
            throw std::invalid_argument("Unnormalized routing scores");
    }
    static size_t checked_count(size_t count) {
        if (!count || count > moe::kMaxRouterExperts)
            throw std::invalid_argument("Invalid router expert count");
        return count;
    }

    friend class DecoderSession;
#ifdef BLACKWELL_QSA_RESEARCH
    std::array<std::unique_ptr<cpu::Team>,4> singleton_;
#endif
    bool tile_active_ = false;
    bool stream_layers_ = false, group_decode_ = false, skip_clear_ = false;
    size_t experts_;
    std::unique_ptr<Batch> batch_;
    Cache cache_;
    std::unique_ptr<Forecast> forecast_;
    std::unique_ptr<Wave16> wave_;
    std::unique_ptr<HybridRuntime> hybrid_;
};

} // namespace blackwell::qwen4
#endif
