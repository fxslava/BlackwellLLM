#pragma once
#include "q4_prefetch.h"
#include "q4_hybrid_cpu.h"
#include "q4_cpu.h"
#include <immintrin.h>

namespace blackwell::qwen4 {

// One job per route. The next visibility event covers the previous job,
// including its result DMA, scatter and deferred status publication.
struct Wave16 {
    static constexpr int H = 2048;
    static constexpr size_t row = H*sizeof(float);
    static bool enabled() {
        return !Forecast::option("BW16_CPU").empty() || !Forecast::option("BW16_ROUTE").empty();
    }
    static size_t output_rows() { return Forecast::option("BW161_INTEGER").empty() ? 4 : 8; }
    static size_t bytes() { return enabled() ? (1+output_rows())*row+512*sizeof(float) : 0; }
    const std::string mode = Forecast::option("BW16_ROUTE");
    const bool routing = mode=="B" || mode=="C";
    const bool adaptive = Forecast::option("BW16_CPU")=="auto";
    const size_t limit = adaptive ? 4 : Forecast::knob("BW16_CPU",0,0,output_rows());
    const bool last_only = Forecast::knob("BW161_LAST_ONLY",0,0,1)!=0;
    std::vector<uint16_t> gate;
    std::unique_ptr<cpu::HybridTeam> team;
    float *input, *output, *logits;
    std::array<int,8> ranked{};
    ResidencyPacket packet{};
    std::exception_ptr failure;
    bool issued=false, verify=false, early=false;
    int layer=0;
    unsigned mask=0;
    double service=0, exposed=0, predicted=0;
    double cost[9]{0,180,340,490,630};
    unsigned samples[9]{};
    using Clock=std::chrono::steady_clock;

    std::ofstream log,audit;
    float* reference=nullptr;
    void audit_route(const void* ptr,size_t n) {
        if (audit.is_open()) audit.write(static_cast<const char*>(ptr),n);
    }
    unsigned misses=0;
    bool launched=false;
    cudaStream_t compute;
    cudaGraphExec_t host_join = nullptr;

    Wave16(float* pinned,cudaStream_t stream)
        : input(pinned),output(pinned+H),logits(pinned+(1+output_rows())*H),compute(stream) {
        reference=logits+256;
        if (!Forecast::option("BW16_AUDIT").empty()) {
            audit.exceptions(std::ios::failbit|std::ios::badbit);
            audit.open(Forecast::option("BW16_AUDIT"),std::ios::binary);
        }
        if (!mode.empty() && mode!="A" && !routing) throw std::invalid_argument("BW16_ROUTE");
        if (mode=="C") {
            if (cpu::resolve(cpu::Isa::native)!=cpu::Isa::native) throw std::runtime_error("CPU router requires AVX512");
            gate.resize(40*256*H);
        }
        if (limit) team=std::make_unique<cpu::HybridTeam>(Forecast::knob("BW16_WORKERS",5,1,12),
                                                        Forecast::knob("BW16_AFFINITY",0,0,1)!=0);
        if (!Forecast::option("BW16_LOG").empty()) {
            log.exceptions(std::ios::failbit|std::ios::badbit);
            log.open(Forecast::option("BW16_LOG"));
            log<<"layer,misses,mask,service_us,wait_us,ready,estimate_us,route_us\n";
        }
        const auto sync=Forecast::option("BW161_JOIN");
        if (!sync.empty()) {
#if CUDART_VERSION >= 13020
            if (!team || (sync!="blocking" && sync!="spin"))
                throw std::invalid_argument("BW161_JOIN requires CPU experts and blocking or spin");
            cudaGraph_t graph=nullptr;
            CUDA_CHECK_THROW(cudaGraphCreate(&graph,0));
            cudaGraphNodeParams node{};
            node.type=cudaGraphNodeTypeHost;
            node.host=cudaHostNodeParamsV2{join,this,
                unsigned(sync=="spin" ? cudaHostTaskSpinWait : cudaHostTaskBlocking)};
            cudaGraphNode_t handle;
            auto result=cudaGraphAddNode(&handle,graph,nullptr,nullptr,0,&node);
            if (result==cudaSuccess) result=cudaGraphInstantiate(&host_join,graph,0);
            cudaGraphDestroy(graph);
            CUDA_CHECK_THROW(result);
#else
            throw std::invalid_argument("BW161_JOIN requires CUDA 13.2");
#endif
        }
    }
    ~Wave16() {
        cudaStreamSynchronize(compute);
        if (host_join) cudaGraphExecDestroy(host_join);
    }
    // Same 32 independent FMA chains as half_gemv_warp_kernel, then
    // shuffle-down 16,8,4,2,1 and RN-even BF16. No horizontal reassociation.
    void project(int l) {
        const auto* w=gate.data()+l*256*H;
        for (int i=0;i<256;++i,w+=H) {
            __m512 a=_mm512_setzero_ps(), b=a;
            for (int k=0;k<H;k+=32) {
                auto expand=[](const uint16_t* p) {
                    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))),16));
                };
                a=_mm512_fmadd_ps(expand(w+k),_mm512_loadu_ps(input+k),a);
                b=_mm512_fmadd_ps(expand(w+k+16),_mm512_loadu_ps(input+k+16),b);
            }
            alignas(64) float lanes[16];
            _mm512_store_ps(lanes,_mm512_add_ps(a,b));
            for (int d=8;d;d/=2) for(int j=0;j<d;++j) lanes[j]+=lanes[j+d];
            auto bits=std::bit_cast<uint32_t>(lanes[0]);
            logits[i]=std::bit_cast<float>((bits+0x7fffu+((bits>>16)&1))&0xffff0000u);
        }
    }
    double route_us=0;
    void select(int l) {
        char label[48];
        std::snprintf(label,sizeof(label),"wave16.route.%d",l);
        QSA_RANGE(label);
        auto t=Clock::now();
        if (!gate.empty()) {
            project(l);
            if (audit.is_open() && std::memcmp(logits,reference,256*sizeof(float)))
                throw std::runtime_error("CPU gate logits differ from GPU");
        }
        ranked.fill(-1);
        for (int i=0;i<256;++i) {
            if (!std::isfinite(logits[i])) throw std::runtime_error("Invalid CPU router");
            int j=7;
            if (ranked[j]>=0 && logits[i]<=logits[ranked[j]]) continue;
            while (j && (ranked[j-1]<0 || logits[i]>logits[ranked[j-1]])) {
                ranked[j]=ranked[j-1];
                --j;
            }
            ranked[j]=i;
        }
        verify=true;
        route_us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
    }

    // One FIFO, no previous-token backlog after the visibility fence.
    // Charge remaining records at measured W15 service and allow the
    // resident/shared branch to win. Calibrate per batch size in flight.
    unsigned choose(unsigned n) {
        unsigned cap=(std::min)(unsigned(limit),n);
        if (!adaptive || !cap) return cap;
        if (!team->ready()) return 0;
        double best=n*76.0+34.0;
        unsigned winner=0;
        for (unsigned k=1;k<=cap;++k) {
            if (!samples[k] && n>=k+1) return k;
            const double gpu=(n-k)*76.0+(n>k?34:0);
            const double finish=(std::max)({80.0,gpu,cost[k]})+18+4*k;
            if (finish<best) { best=finish; winner=k; }
        }
        return winner;
    }
    void dispatch(moe::ExpertCache& cache,int l,std::span<const int> ids,const ResidencyPacket& p) {
        layer=l;
        misses=p.count;
        mask=0;
        service=exposed=predicted=0;
        early=false;
        const unsigned n=last_only && l!=39 ? 0 : choose(p.count);
        launched=true;
        if (!n) return;
        std::array<const uint8_t*,8> records{};
        char label[96];
        int offset=std::snprintf(label,sizeof(label),"wave16.dispatch.%d",l);
        for(unsigned j=0;j<n;++j) {
            int rank=p.missing[p.count-n+j];
            mask|=1u<<rank;
            records[j]=cache.pinned_replica(l,ids[rank]);
            offset+=std::snprintf(label+offset,sizeof(label)-offset,".%d",ids[rank]);
        }
        QSA_RANGE(label);
        predicted=cost[n];

        team->dispatch({records.data(),n},input,output,l);
        issued=true;
    }
    static void CUDART_CB join(void* ptr) noexcept {
        auto& self=*static_cast<Wave16*>(ptr);
        char label[48];
        std::snprintf(label,sizeof(label),"wave16.wait.%d",self.layer);
        QSA_RANGE(label);
        auto t=Clock::now();
        self.early=self.team->ready();
        try { self.service=self.team->wait(); }
        catch (...) { self.failure=std::current_exception(); }
        self.exposed=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
        self.issued=false;
    }
    void deliver(float* down) {
        // The callback touches only worker state. No CUDA call, cache
        // access or engine re-entry. Keep submission asynchronous.
        if (team->ready()) join(this);
        else if (host_join) {
            QSA_RANGE("wave161.graph_join");
            CUDA_CHECK_THROW(cudaGraphLaunch(host_join,compute));
        }
        else CUDA_CHECK_THROW(cudaLaunchHostFunc(compute,join,this));
        char label[48];
        std::snprintf(label,sizeof(label),"wave16.result.%d",layer);
        QSA_RANGE(label);
        unsigned j=0;
        for (int i=0;i<8;++i) if(mask&(1u<<i))
            CUDA_CHECK_THROW(cudaMemcpyAsync(down+i*H,output+(j++)*H,row,cudaMemcpyHostToDevice,compute));
    }
    void finish() {
        if (failure) std::rethrow_exception(failure);
        if (!launched) return;
        if (mask) {
            auto k=std::popcount(mask);
            cost[k]=samples[k]++ ? (cost[k]*0.875+service*0.125) : service;
        }
        if (log.is_open()) log<<layer<<','<<misses<<','<<mask<<','<<service<<','<<exposed<<','<<early
                              <<','<<predicted<<','<<route_us<<'\n';
        launched=false;
    }
    void cancel() noexcept {
        if (issued) try { team->wait(); } catch (...) {}
        failure=nullptr;
        issued=launched=verify=false;
        mask=0;
    }
};
}
