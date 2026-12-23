#pragma once
#include "common.h"
#include "q4_prefetch.h"
#include "q4_record.h"
#include <chrono>
#include <cstdio>
#include <memory>
#include <utility>

namespace blackwell::qwen4::decoder_detail {

// Offline ceiling only. The plan supplies addresses for instantiation, never
// cache decisions. Validate the complete realized key before each launch.
// A replay, a different plane, or a cache-policy change may miss the plan.
// In that case bind this one graph on demand and count it as hot preparation.
class OracleDma final : public moe::ExpertCache::PrefetchSink {
    using Clock = std::chrono::steady_clock;
    static double ms(Clock::time_point start) {
        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }
    struct Plan {
        uint32_t row, plane, n;
        std::array<uint32_t,8> id, slot;
        bool operator==(const Plan&) const = default;
    };
    struct Exec {
        Plan key{};
        cudaGraphExec_t exec = nullptr;
        cudaGraph_t graph = nullptr;
        std::array<cudaGraphNode_t,8> copy{};
        ~Exec() {
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
        }
    };
    // Never queue a subsequent layer on the combined launch stream.
    // The two engine FIFOs each observe only their own output event.
    struct Link {
        cudaStream_t launch = nullptr;
        cudaEvent_t dma_in{}, compute_in{}, dma_out{}, front_out{}, shared_out{};
        void init() {
            CUDA_CHECK_THROW(cudaStreamCreateWithFlags(&launch,cudaStreamNonBlocking));
            for (auto e : {&dma_in,&compute_in,&dma_out,&front_out,&shared_out})
                CUDA_CHECK_THROW(cudaEventCreateWithFlags(e,cudaEventDisableTiming));
        }
        ~Link() {
            for (auto e : {dma_in,compute_in,dma_out,front_out,shared_out})
                if (e) cudaEventDestroy(e);
            if (launch) cudaStreamDestroy(launch);
        }
    };
    const std::string mode;
    const std::string path = Forecast::option("BW17_PLAN");
    std::array<Link,40> links;
    std::ofstream record;
    std::vector<Plan> plans;
    std::vector<std::unique_ptr<Exec>> prepared;
    std::array<std::unique_ptr<Exec>,9> dynamic;
    size_t first = 0, capacity = 0;
    moe::ExpertCache* cache = nullptr;
    Forecast* forecast = nullptr;
    int* table = nullptr;
    size_t launched = 0, copies_total = 0, updates = 0, hot = 0, joint = 0;
    double hot_ms = 0, update_ms = 0;
    static constexpr size_t stride = Nvfp4Record::stride;
    void* dst(const Plan& p,size_t j) const {
        return const_cast<uint8_t*>(cache->projected_base())+size_t(p.slot[j])*stride;
    }
    const void* src(const Plan& p,size_t j) const {
        return cache->pinned_replica(p.row%40+2,int(p.id[j]));
    }
    // The layer-0 prediction precedes PLE. Keep that batch on B.
    bool combined(int layer) const { return unified() && layer>1; }
    void instantiate(Exec& x,const Plan& p) {
        x.key = p;
        const int layer = p.row%40+1;
        auto& link = links[layer];
        const bool combine = combined(layer);
        CUDA_CHECK_THROW(cudaGraphCreate(&x.graph,0));
        cudaGraphNode_t prev{}, next{};
        if (combine) CUDA_CHECK_THROW(cudaGraphAddEventWaitNode(&prev,x.graph,nullptr,0,link.dma_in));
        for (size_t j=0;j<p.n;++j) {
            CUDA_CHECK_THROW(cudaGraphAddMemcpyNode1D(&x.copy[j],x.graph,prev ? &prev : nullptr,
                prev ? 1 : 0,dst(p,j),src(p,j),stride,cudaMemcpyHostToDevice));
            prev = x.copy[j];
        }
        if (combine) {
            CUDA_CHECK_THROW(cudaGraphAddEventRecordNode(&next,x.graph,&prev,1,link.dma_out));
            CUDA_CHECK_THROW(cudaGraphAddEventWaitNode(&prev,x.graph,nullptr,0,link.compute_in));
            const auto body = front[layer+(layer%4==3 ? 0 : 40*p.plane)];
            CUDA_CHECK_THROW(cudaGraphAddChildGraphNode(&next,x.graph,&prev,1,body));
            CUDA_CHECK_THROW(cudaGraphAddEventRecordNode(&prev,x.graph,&next,1,link.front_out));
            if (shared(layer)) {
                CUDA_CHECK_THROW(cudaGraphAddChildGraphNode(&next,x.graph,&prev,1,resident[layer]));
                CUDA_CHECK_THROW(cudaGraphAddEventRecordNode(&prev,x.graph,&next,1,link.shared_out));
            }
        }
        CUDA_CHECK_THROW(cudaGraphInstantiate(&x.exec,x.graph,0));
        if (mode!="update") {
            CUDA_CHECK_THROW(cudaGraphDestroy(x.graph));
            x.graph = nullptr;
        }
    }
public:
    int ahead = -1, plane = 0;
    std::array<cudaGraph_t,80> front{};
    std::array<cudaGraph_t,40> resident{};
    bool unified() const { return mode=="A" || mode=="C"; }
    bool shared(int layer) const { return mode=="C" && layer%4!=3; }
    explicit OracleDma(const std::string& name) : mode(name) {
        if (unified()) for (auto& link : links) link.init();
        if (mode=="record") {
            record.exceptions(std::ios::failbit|std::ios::badbit);
            record.open(path,std::ios::binary);
        } else if (mode=="update") return;
        else if (!unified() && mode!="B") throw std::invalid_argument("Invalid BW17_DMA");
        else if (!path.empty()) {
            std::ifstream in(path,std::ios::binary);
            if (!in) throw std::invalid_argument("Missing BW17_PLAN");
            Plan p{};
            while (in.read(reinterpret_cast<char*>(&p),sizeof(p))) {
                if (p.row>=40*65536 || p.row%40>=38 || p.n>8 || !p.n || p.plane>1)
                    throw std::invalid_argument("Bad BW17_PLAN");
                if (plans.size()<=p.row) plans.resize(p.row+1);
                plans[p.row]=p;
            }
            if (!in.eof() || in.gcount() || plans.empty()) throw std::invalid_argument("Incomplete BW17_PLAN");
        }
    }
    ~OracleDma() {
        for (auto& link : links) if (link.launch) cudaStreamSynchronize(link.launch);
        for (auto g : front) if (g) cudaGraphDestroy(g);
        for (auto g : resident) if (g) cudaGraphDestroy(g);
        std::fprintf(stderr,"[wave17-dma] mode=%s launches=%zu joint=%zu copies=%zu updates=%zu update_ms=%.4f hot_builds=%zu hot_ms=%.4f\n",
            mode.c_str(),launched,joint,copies_total,updates,update_ms,hot,hot_ms);
    }
    void prepare(moe::ExpertCache& owner, Forecast& routes,int* projected,size_t count,size_t slots) {
        cache=&owner;
        forecast=&routes;
        table=projected;
        capacity=slots;
        if (plans.empty()) return;
        const auto start=Clock::now();
        first=routes.cursor;
        prepared.clear();
        // Bound memory to one 128-token benchmark request. Longer intervals
        // still run, with explicit hot preparation outside the plan window.
        size_t before,after,total,built=0;
        CUDA_CHECK_THROW(cudaMemGetInfo(&before,&total));
        const auto end=(std::min)(plans.size(),first+40*(std::min)(count,size_t(128)));
        for (size_t row=first;row<end;++row) {
            const auto& p=plans[row];
            auto& x=prepared.emplace_back();
            if (!p.n) continue;
            for (size_t j=0;j<p.n;++j)
                if (p.id[j]>=256 || p.slot[j]>=slots) throw std::invalid_argument("Invalid BW17_PLAN binding");
            x=std::make_unique<Exec>();
            instantiate(*x,p);
            ++built;
        }
        const auto prep=ms(start);
        const auto upload=Clock::now();
        for (const auto& x : prepared) if (x) CUDA_CHECK_THROW(cudaGraphUpload(x->exec,nullptr));
        CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
        const auto upload_ms=ms(upload);
        CUDA_CHECK_THROW(cudaMemGetInfo(&after,&total));
        std::fprintf(stderr,"[wave17-prep] row=%zu graphs=%zu prepare_ms=%.4f upload_ms=%.4f free_delta_bytes=%lld\n",
            first,built,prep,upload_ms,static_cast<long long>(before)-static_cast<long long>(after));
    }
    void drain() const {
        for (auto& link : links) if (link.launch) CUDA_CHECK_THROW(cudaStreamSynchronize(link.launch));
    }
    void join_shared(int layer) {
        CUDA_CHECK_THROW(cudaStreamWaitEvent(nullptr,links[layer].shared_out,0));
    }
    void submit(size_t target,std::span<const Copy> copies,cudaStream_t transfer) override {
        if (!forecast || copies.empty() || copies.size()>8 || forecast->cursor%40+2!=target)
            throw std::logic_error("Invalid Oracle DMA row");
        Plan p{uint32_t(forecast->cursor),uint32_t(plane),uint32_t(copies.size()),{},{}};
        for (size_t j=0;j<p.n;++j) {
            if (copies[j].slot>=capacity) throw std::logic_error("Invalid DMA slot");
            p.id[j]=copies[j].id;
            p.slot[j]=uint32_t(copies[j].slot);
        }
        copies_total+=p.n;
        if (mode=="record") {
            record.write(reinterpret_cast<const char*>(&p),sizeof(p));
            for (size_t j=0;j<p.n;++j)
                CUDA_CHECK_THROW(cudaMemcpyAsync(dst(p,j),src(p,j),stride,cudaMemcpyHostToDevice,transfer));
            return;
        }
        const int layer=int(target-1);
        const bool combine=combined(layer);
#ifdef BLACKWELL_QSA_RESEARCH
        std::string label="wave17.dma."+std::string(unified() && !combine ? "B" : mode)+"."+std::to_string(target);
        for (size_t j=0;j<p.n;++j) label+="."+std::to_string(p.id[j]);
        QSA_RANGE(label.c_str());
#endif
        Exec local;
        Exec* x=nullptr;
        if (mode=="update") {
            auto& item=dynamic[p.n];
            if (!item) item=std::make_unique<Exec>();
            x=item.get();
            if (x->exec) {
                const auto start=Clock::now();
                for (size_t j=0;j<p.n;++j)
                    CUDA_CHECK_THROW(cudaGraphExecMemcpyNodeSetParams1D(x->exec,x->copy[j],
                        dst(p,j),src(p,j),stride,cudaMemcpyHostToDevice));
                update_ms+=ms(start);
                updates+=p.n;
            }
        } else if (p.row>=first && p.row-first<prepared.size()) {
            x=prepared[p.row-first].get();
            if (x && x->key!=p) x=nullptr;
        }
        if (!x) x=&local;
        if (!x->exec) {
            const auto start=Clock::now();
            instantiate(*x,p);
            hot_ms+=ms(start);
            ++hot;
        }
        ++launched;
        if (!combine) {
            CUDA_CHECK_THROW(cudaGraphLaunch(x->exec,transfer));
            return;
        }
        ++joint;
        auto& link=links[layer];
        // Freeze next projection after speculative victim selection. The new
        // slots target L+2, so the L+1 table can query only earlier records.
        // Prior L route visibility already retired the table's last reader.
        cache->project_layer(table,layer,false);
        CUDA_CHECK_THROW(cudaEventRecord(link.dma_in,transfer));
        CUDA_CHECK_THROW(cudaEventRecord(link.compute_in,nullptr));
        CUDA_CHECK_THROW(cudaGraphLaunch(x->exec,link.launch));
        try {
            CUDA_CHECK_THROW(cudaStreamWaitEvent(transfer,link.dma_out,0));
            CUDA_CHECK_THROW(cudaStreamWaitEvent(nullptr,link.front_out,0));
            ahead=layer;
        } catch (...) {
            cudaStreamSynchronize(link.launch);
            throw;
        }
    }
};

} // namespace blackwell::qwen4::decoder_detail
