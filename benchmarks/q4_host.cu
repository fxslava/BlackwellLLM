// CUDA 13.2 graph host microbench. The callbacks and relay exclusively touch host state.
// Build q4_integer.cpp with cl /std:c++20 /EHsc /O2, link the object with nvcc -std=c++20.
#include "q4_integer.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <vector>
#include <immintrin.h>

using blackwell::qwen4::cpu::IntegerTeam;
using Tick = unsigned long long;
static Tick now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void check(cudaError_t code) {
    if(code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
struct Sample {
    float x[2048];
    unsigned char rows[8][1769496];
};
static_assert(sizeof(Sample)==14164160);
struct Page {
    alignas(64) volatile unsigned request;
    alignas(64) volatile unsigned response;
    alignas(64) volatile Tick head,tail,start,end;
    unsigned seq,timeout;
};
__device__ __forceinline__ Tick ticks() {
    Tick v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v) :: "memory");
    return v;
}
// Bracket a GPU timer read by the two host reads around a mapped handshake.
// This gives clock offset bounds without assuming symmetrical PCIe latency.
__global__ void calibrate(Page* p) {
    for(unsigned j=1;j<=128;++j) {
        Tick limit=ticks()+250000000;
        while(p->response!=j) if(ticks()>limit) {p->timeout=1;return;}
        p->head=ticks();
        __threadfence_system();
        p->request=j;
    }
}
struct Offset { long long mid; Tick width; };
static Offset sync_clock(Page* p,cudaStream_t stream) {
    *p={};
    Offset best{0,~Tick(0)};
    calibrate<<<1,1,0,stream>>>(p);
    auto status=cudaStreamQuery(stream); if (status!=cudaErrorNotReady) check(status);
    for(unsigned j=1;j<=128;++j) {
        auto a=now();
        p->response=j;
        while(p->request!=j) {
            _mm_pause();
            if(now()-a>500000000) throw std::runtime_error("Calibration watchdog");
        }
        auto b=now();
        if(b-a<best.width) best={static_cast<long long>((a+b)/2)-static_cast<long long>(p->head),b-a};
    }
    check(cudaStreamSynchronize(stream));
    if(p->timeout) throw std::runtime_error("GPU calibration timeout");
    *p={};
    return best;
}
__global__ void publish(Page* p) {
    p->head=ticks();
    __threadfence_system();
    p->request=p->seq;
}
__global__ void other(Page* p) {
    Tick a=ticks();
    if(!threadIdx.x) p->start=a;
    while(ticks()-a<80000) __nanosleep(64);
    if(!threadIdx.x) p->end=ticks();
}
__global__ void tail(Page* p,int poll) {
    if(poll) {
        Tick limit=ticks()+250000000;
        while(p->response!=p->seq) {
            if(ticks()>limit) {p->timeout=1;break;}
            __nanosleep(64);
        }
    }
    p->tail=ticks();
}
struct Job {
    IntegerTeam* team;
    const Sample* sample;
    unsigned n;
    float out[8*2048];
    Tick first,last;
    bool failed;
    void execute() noexcept {
        first=now();
        try {
            if(team) {
                const uint8_t* src[8];
                for(unsigned j=0;j<n;++j) src[j]=sample->rows[j];
                team->dispatch({src,n},sample->x,out,0);
                team->wait();
            }
        } catch(...) {failed=true;}
        last=now();
    }
};
static void CUDART_CB callback(void* ptr) {static_cast<Job*>(ptr)->execute();}
static void probe(Page* p,cudaStream_t stream,int kind,Job& job,int iters,std::vector<Sample>& data) {
    const char* names[]={"blocking","spin","inline","team","mapped"};
    cudaGraph_t graph;
    check(cudaGraphCreate(&graph,0));
    cudaGraphNode_t first,second,continuation,branch;
    int poll=kind==4;
    auto kernel=[&](cudaGraphNode_t& node,cudaGraphNode_t* pred,void* fn,int threads) {
        void* args[]={&p,&poll};
        cudaKernelNodeParams params{};
        params.func=fn;
        params.gridDim=dim3(1);
        params.blockDim=dim3(threads);
        params.kernelParams=args;
        check(cudaGraphAddKernelNode(&node,graph,pred,pred?1:0,&params));
    };
    kernel(first,nullptr,(void*)publish,1);
    kernel(branch,&first,(void*)other,32);
    if(poll) second=first;
    else {
        cudaGraphNodeParams node{};
        node.type=cudaGraphNodeTypeHost;
        node.host=cudaHostNodeParamsV2{callback,&job,unsigned(kind?cudaHostTaskSpinWait:cudaHostTaskBlocking)};
        check(cudaGraphAddNode(&second,graph,&first,nullptr,1,&node));
    }
    kernel(continuation,&second,(void*)tail,1);
    cudaGraphExec_t exec;
    check(cudaGraphInstantiate(&exec,graph,0));
    check(cudaGraphUpload(exec,stream));
    check(cudaStreamSynchronize(stream));
    auto offset=sync_clock(p,stream);
    std::atomic<bool> stop=false;
    std::atomic<unsigned> ready=0,done=0;
    std::jthread relay;
    if(poll) relay=std::jthread([&](std::stop_token token){
        unsigned prior=0;
        while(!token.stop_requested()&&!stop.load(std::memory_order_relaxed)) {
            unsigned next=p->request;
            if(next!=prior && ready.load(std::memory_order_acquire)==next) {
                job.execute();
                prior=next;
                done.store(next,std::memory_order_release);
                p->response=next;
            } else _mm_pause();
        }
    });
    for(int r=-8;r<iters;++r) {
        unsigned seq=r+9;
        job.sample=&data[seq%data.size()];
        p->seq=seq;
        ready.store(seq,std::memory_order_release);
        check(cudaGraphLaunch(exec,stream));
        check(cudaStreamSynchronize(stream));
        if(p->timeout || (poll && done.load(std::memory_order_acquire)!=seq) || job.failed)
            throw std::runtime_error("Host job failed");
        if(r<0) continue;
        auto us=[&](Tick t) {return (static_cast<long long>(t)-static_cast<long long>(p->head))*.001;};
        double a=us(job.first-offset.mid), b=us(job.last-offset.mid);
        double x=us(p->start),y=us(p->end),z=us(p->tail);
        auto t=job.team ? job.team->timing() : IntegerTeam::Timing{};
        std::printf("%s,%u,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
            names[kind],job.n,r,a,b-a,z-b,z,x,y,std::max(0.,std::min(b,y)-std::max(a,x)),
            std::max(y,z),offset.width*.0005,t.dispatch_us,t.execute_us,t.completion_us,t.quant_us);
    }
    stop=true;
    if(relay.joinable()) relay.join();
    auto end=sync_clock(p,stream);
    std::fprintf(stderr,"%s n=%u offset_drift_ns=%lld bounds_ns=%llu,%llu\n",
        names[kind],job.n,end.mid-offset.mid,offset.width,end.width);
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    std::fflush(stdout);
}
static void traffic(std::vector<Sample>& samples,IntegerTeam& team,int count,cudaStream_t stream) {
    constexpr size_t bytes=64ull<<20;
    void* src;
    void* dst;
    check(cudaMallocHost(&src,bytes));
    check(cudaMalloc(&dst,bytes));
    std::memset(src,1,bytes);
    cudaEvent_t start,end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    std::puts("traffic,n,iteration,dispatch_us,execute_us,completion_us,total_us,quant_us,GBs,inflight");
    Job job{&team};
    for(unsigned n=1;n<=8;++n) for(int active=0;active<2;++active) {
        job.n=n;
        for(int i=-4;i<count;++i) {
            job.sample=&samples[(i+40)%40];
            float ms=0;
            if(active) {
                check(cudaEventRecord(start,stream));
                check(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyHostToDevice,stream));
                check(cudaEventRecord(end,stream));
                auto q=cudaStreamQuery(stream);
                if(q!=cudaErrorNotReady) check(q);
                while (cudaEventQuery(start)==cudaErrorNotReady) _mm_pause();
                auto deadline=now()+150000;
                while (now()<deadline) _mm_pause();
            }
            job.execute();
            if(job.failed) throw std::runtime_error("Traffic job failed");
            bool pending=active && cudaEventQuery(end)==cudaErrorNotReady;
            if(active) {
                check(cudaEventSynchronize(end));
                check(cudaEventElapsedTime(&ms,start,end));
            }
            auto t=team.timing();
            if(i>=0) std::printf("%d,%u,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d\n",
                active,n,i,t.dispatch_us,t.execute_us,t.completion_us,t.total_us,t.quant_us,
                active ? bytes/(ms*1e6) : 0,int(pending));
        }
    }
    check(cudaEventDestroy(end));
    check(cudaEventDestroy(start));
    check(cudaFreeHost(src));
    check(cudaFree(dst));
}
int main(int argc,char** argv) try {
    if(argc!=6) return 2;
    std::vector<Sample> samples(40);
    if(!std::ifstream(argv[2],std::ios::binary).read(reinterpret_cast<char*>(samples.data()),40*sizeof(Sample)))
        throw std::runtime_error("Missing sample");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    int count=std::atoi(argv[5]);
    if(std::strcmp(argv[1],"traffic")==0) {
        IntegerTeam team(std::atoi(argv[4]),true,true,argv[3]);
        traffic(samples,team,count,stream);
    } else {
        Page* p;
        check(cudaHostAlloc(&p,sizeof(Page),cudaHostAllocMapped));
        std::puts("kind,n,iteration,dispatch_us,body_us,continuation_us,tail_us,gpu_begin,gpu_end,overlap_us,span_us,clock_bound_us,team_dispatch_us,execute_us,completion_us,quant_us");
        for(int k=0;k<5;++k) {
            std::unique_ptr<IntegerTeam> team;
            if(k>=2) team=std::make_unique<IntegerTeam>(k==2?0:std::atoi(argv[4]),true,true,argv[3]);
            Job job{team.get()};
            for(unsigned n=k<2?0:1;n<=(k<2?0:8);++n) {
                job.n=n;
                probe(p,stream,k,job,count,samples);
            }
        }
        check(cudaFreeHost(p));
    }
    check(cudaStreamDestroy(stream));
    return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
