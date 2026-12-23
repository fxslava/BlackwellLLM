// nvcc -std=c++20 -arch=sm_120 -O3 -Isrc scripts/q4_delivery.cu -o q4_delivery.exe
// Run under the independent GPU lease with redirected output.
// Inputs are private: eight padded records then one 2048-float activation
// in a separate file. Reuse the production CUDA kernels in this TU.
#include "kernels/q4_gemm.cu"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace blackwell::qwen4 {
namespace probe {
using Tick=unsigned long long;
constexpr size_t stride=1769504, bytes=8*stride;
using Clock=std::chrono::steady_clock;
void check(cudaError_t result) {
    if (result!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

__device__ __forceinline__ Tick ticks() {
    Tick now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) :: "memory");
    return now;
}

__global__ void publish(int* ids, Tick* t) {
    if (threadIdx.x<8) ids[threadIdx.x]=(threadIdx.x*5+3)%8;
    __syncthreads();
    if (!threadIdx.x) t[0]=ticks();
}
__global__ void stamp(Tick* t) { *t=ticks(); }

// Only the microbench splits the mixed producer into independent resident
// and cold workspaces. This lets us time both spans without shared scratch.
// Each compacted source is selected by the real residency_lookup CTA.
template<bool Direct>
__global__ void select_records(const DeliveryStage* stage, BankGroup* cold) {
    if (threadIdx.x<stage->count)
        cold->experts[threadIdx.x].record=Direct ? stage->src[threadIdx.x] : stage->dst[threadIdx.x];
}

__global__ void first_scales(const BankGroup* cold, Tick* t) {
    if (!blockIdx.x && !blockIdx.y && !threadIdx.x) *t=ticks();
    expand_scales(*cold);
}

template<class T> T* device(size_t n) {
    T* p=nullptr;
    check(cudaMalloc(&p,n*sizeof(T)));
    return p;
}
void read(const char* path,void* ptr,size_t n) {
    std::ifstream in(path,std::ios::binary);
    if (!in.read(static_cast<char*>(ptr),n)) throw std::runtime_error("short input");
}

struct Arm {
    const char* name;
    Delivery mode;
    int ctas=64, depth=4;
    bool streaming=false, serial=false, host=false, control=false;
};
constexpr Arm arms[]={
    {"ce_graph",Delivery::dma},
    {"ce_owner",Delivery::dma,64,4,false,false,true},
    {"sm",Delivery::sm},
    {"direct",Delivery::direct},
    {"adaptive",Delivery::adaptive},
    {"resident",Delivery::dma,64,4,false,false,false,true},
    {"ce_serial",Delivery::dma,64,4,false,true},
    {"sm_serial",Delivery::sm,64,4,false,true},
    {"direct_serial",Delivery::direct,64,4,false,true},
    {"sm_cta8",Delivery::sm,8},
    {"sm_cta32",Delivery::sm,32},
    {"sm_cta128",Delivery::sm,128},
    {"sm_depth1",Delivery::sm,64,1},
    {"sm_depth2",Delivery::sm,64,2},
    {"sm_depth8",Delivery::sm,64,8},
    {"sm_stream",Delivery::sm,64,4,true}
};

struct Bench {
    uint8_t* host=nullptr;
    uint8_t* mapped=nullptr;
    uint8_t* slots=device<uint8_t>(bytes);
    float* input=device<float>(H);
    float* down=device<float>(8*H);
    BankGroup resident{}, cold{};
    ResidencyView view{};
    BankGroup* missing=device<BankGroup>(1);
    int* projected=device<int>(264);
    int* ids=device<int>(8);
    Tick* t=device<Tick>(8);
    cudaStream_t main{}, other{};
    cudaEvent_t fork{}, join{};
    std::vector<float> gold, result;

    BankGroup group() {
        BankGroup g{};
        g.count=8;
        g.input=input;
        g.restored=device<float>(16*H);
        g.gate_up=device<float>(16*I);
        g.scales=device<float>(8*scales_per);
        g.down=down;
        g.invalid=device<int>(1);
        for (int i=0;i<8;i++) {
            auto& e=g.experts[i];
            e.record=slots+i*stride;
            e.end=i+1;
            std::memcpy(e.factors,host+i*stride+3*H*I/2+scales_per,sizeof(e.factors));
            if (!valid_factors(e)) throw std::runtime_error("Invalid NVFP4 record factors");
        }
        check(cudaMemset(g.invalid,0,sizeof(int)));
        return g;
    }

    Bench(const char* records,const char* activation) : gold(8*H), result(8*H) {
        check(cudaHostAlloc(&host,bytes,cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(&mapped,host,0));
        read(records,host,bytes);
        float x[H];
        read(activation,x,sizeof(x));
        check(cudaMemcpy(input,x,sizeof(x),cudaMemcpyHostToDevice));
        check(cudaStreamCreateWithFlags(&main,cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&other,cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&fork,cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&join,cudaEventDisableTiming));
        resident=group();
        cold=group();
        view={projected,nullptr,device<ResidencyPacket>(1),slots,8,device<BankGroup>(1),
              Delivery::sm,mapped,device<DeliveryStage>(1)};
        check(cudaMemcpy(slots,host,bytes,cudaMemcpyHostToDevice));
        check(cudaMemcpy(view.group,&resident,sizeof(resident),cudaMemcpyHostToDevice));
        check(run_residents(view.group,main));
        check(cudaStreamSynchronize(main));
        check(cudaMemcpy(gold.data(),down,8*H*sizeof(float),cudaMemcpyDeviceToHost));
        for (float v:gold) if (!std::isfinite(v)) throw std::runtime_error("invalid reference");
    }

    static void release(BankGroup g) {
        cudaFree(g.restored); cudaFree(g.gate_up); cudaFree(g.scales); cudaFree(g.invalid);
    }
    ~Bench() {
        release(resident); release(cold);
        cudaFree(view.group); cudaFree(view.packet); cudaFree(view.stage);
        cudaFree(t); cudaFree(ids); cudaFree(projected); cudaFree(missing);
        cudaFree(input); cudaFree(down); cudaFree(slots); cudaFreeHost(host);
        cudaEventDestroy(fork); cudaEventDestroy(join);
        cudaStreamDestroy(main); cudaStreamDestroy(other);
    }

    void route() {
        publish<<<1,32,0,main>>>(ids,t);
        check(lookup_residency(view,resident,ids,0,main));
    }
    void hits(int n) {
        stamp<<<1,1,0,main>>>(t+1);
        if (n<8) check(run_residents(view.group,main));
        stamp<<<1,1,0,main>>>(t+2);
    }
    void copy(const Arm& arm, int n, cudaStream_t stream) {
        stamp<<<1,1,0,stream>>>(t+3);
        if (delivery_path(arm.mode,n)==Delivery::dma) {
            for (int i=0;i<n;++i)
                check(cudaMemcpyAsync(slots+i*stride,host+i*stride,stride,cudaMemcpyHostToDevice,stream));
        } else {
            const dim3 grid(arm.ctas,8);
            if (arm.streaming) sm_stage_host<4,true,true><<<grid,256,0,stream>>>(view.stage,t+4);
            else if (arm.depth==1) sm_stage_host<1,false,true><<<grid,256,0,stream>>>(view.stage,t+4);
            else if (arm.depth==2) sm_stage_host<2,false,true><<<grid,256,0,stream>>>(view.stage,t+4);
            else if (arm.depth==8) sm_stage_host<8,false,true><<<grid,256,0,stream>>>(view.stage,t+4);
            else sm_stage_host<4,false,true><<<grid,256,0,stream>>>(view.stage,t+4);
        }
        stamp<<<1,1,0,stream>>>(t+5);
    }
    void experts(int n, bool direct, cudaStream_t stream) {
        if (direct) {
            stamp<<<1,1,0,stream>>>(t+3);
            select_records<true><<<1,8,0,stream>>>(view.stage,missing);
        } else select_records<false><<<1,8,0,stream>>>(view.stage,missing);
        first_scales<<<dim3(scales_per/256,n),256,0,stream>>>(missing,t+6);
        early_quantize<false><<<dim3(H/512,n,2),256,0,stream>>>(missing);
        mapped_expert_project<false><<<dim3(I/8,n,2),128,0,stream>>>(missing);
        early_quantize<true><<<dim3(I/512,n),256,0,stream>>>(missing);
        mapped_expert_project<true><<<dim3(H/8,n),128,0,stream>>>(missing);
        stamp<<<1,1,0,stream>>>(t+7);
    }

    template<class F>
    cudaGraphExec_t capture(cudaStream_t stream, F emit) {
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        emit();
        check(cudaGetLastError());
        check(cudaStreamEndCapture(stream,&graph));
        check(cudaGraphInstantiate(&exec,graph,0));
        check(cudaGraphDestroy(graph));
        return exec;
    }

    void test(int n, const Arm& arm, int repeats) {
        if (n==8 && arm.control) return;
        int table[264]{};
        for (int i=0;i<8;++i) {
            table[i]=i<n ? -1 : i;
            table[256+i]=i;
        }
        cold.count=n;
        check(cudaMemcpy(projected,table,sizeof(table),cudaMemcpyHostToDevice));
        check(cudaMemcpy(missing,&cold,sizeof(cold),cudaMemcpyHostToDevice));
        check(cudaMemset(slots,0,n*stride));
        check(cudaMemset(down,0xff,8*H*sizeof(float)));
        check(cudaMemset(t,0,8*sizeof(Tick)));
        check(cudaDeviceSynchronize());
        const auto path=delivery_path(arm.mode,n);
        const bool direct=path==Delivery::direct, sm=path==Delivery::sm;
        const auto body=capture(main,[&] {
            route();
            if (arm.host) return;
            if (arm.control) { hits(n); return; }
            if (!arm.serial) {
                check(cudaEventRecord(fork,main));
                check(cudaStreamWaitEvent(other,fork,0));
            }
            hits(n);
            const auto stream=arm.serial ? main : other;
            if (!direct) copy(arm,n,stream);
            if (arm.serial || direct) experts(n,direct,stream);
            if (!arm.serial) {
                check(cudaEventRecord(join,other));
                check(cudaStreamWaitEvent(main,join,0));
            }
            if (!arm.serial && !direct) experts(n,false,main);
        });
        cudaGraphExec_t resident_graph{}, cold_graph{};
        if (arm.host) {
            resident_graph=capture(main,[&]{ hits(n); });
            cold_graph=capture(main,[&]{ experts(n,false,main); });
        }
        for (int r=-5;r<repeats;++r) {
            double owner=0;
            check(cudaGraphLaunch(body,main));
            if (arm.host) {
                check(cudaEventRecord(fork,main));
                check(cudaGraphLaunch(resident_graph,main));
                check(cudaEventSynchronize(fork));
                const auto begin=Clock::now();
                copy(arm,n,other);
                check(cudaEventRecord(join,other));
                check(cudaStreamWaitEvent(main,join,0));
                owner=std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
                check(cudaGraphLaunch(cold_graph,main));
            }
            check(cudaStreamSynchronize(main));
            Tick q[8];
            check(cudaMemcpy(q,t,sizeof(q),cudaMemcpyDeviceToHost));
            if (r<0) continue;
            const auto us=[&](Tick v){return v ? double(v-q[0])/1000 : 0.;};
            const double hs=n<8 ? us(q[1]) : 0, he=n<8 ? us(q[2]) : 0;
            const double start=us(q[3]), stop=direct ? us(q[7]) : us(q[5]);
            const double overlap=std::max(0.,std::min(he,stop)-std::max(hs,start));
            const double span=std::max(he,us(q[7]));
            const double gb=(stop>start) ? n*stride/(1000.*(stop-start)) : 0;
            const double first=direct ? us(q[6]) : sm ? us(q[4]) : start;
            std::printf("%s,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                        arm.name,n,r,first,hs,he,start,stop,us(q[6]),us(q[7]),overlap,span,
                        std::max(0.,stop-he),gb,owner);
        }
        check(cudaGraphExecDestroy(body));
        if (arm.host) {
            check(cudaGraphExecDestroy(resident_graph));
            check(cudaGraphExecDestroy(cold_graph));
        }
        check(cudaMemcpy(result.data(),down,8*H*sizeof(float),cudaMemcpyDeviceToHost));
        int a=0,b=0;
        check(cudaMemcpy(&a,resident.invalid,sizeof(int),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(&b,cold.invalid,sizeof(int),cudaMemcpyDeviceToHost));
        const int offset=arm.control ? n*H : 0;
        if (a || b || std::memcmp(result.data()+offset,gold.data()+offset,(8*H-offset)*sizeof(float)))
            throw std::runtime_error("NVFP4 mismatch");
        if (!arm.control && !direct) {
            std::vector<uint8_t> verify(n*stride);
            check(cudaMemcpy(verify.data(),slots,n*stride,cudaMemcpyDeviceToHost));
            if (std::memcmp(verify.data(),host,n*stride)) throw std::runtime_error("staging mismatch");
        }
        std::fflush(stdout);
    }
};
}
}
int main(int argc,char** argv) {
    if (argc<3) return 2;
    try {
        blackwell::qwen4::probe::Bench b(argv[1],argv[2]);
        const int n=argc>3 ? std::atoi(argv[3]) : 100;
        std::puts("arm,misses,iteration,first_us,hit_start,hit_end,delivery_start,delivery_end,scales_start,cold_end,overlap_us,span_us,exposed_us,payload_GBs,owner_submit_us");
        for (int i=1;i<=8;++i)
            for (const auto& arm:blackwell::qwen4::probe::arms) b.test(i,arm,n);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what()); return 1;
    }
}

