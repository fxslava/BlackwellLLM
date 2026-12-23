// Wave 18 controlled dispatch probe. Standalone nvcc -O3 -std=c++20 -arch=sm_120.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using Tick = unsigned long long;
static Tick now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
#define OK(x) do { auto err=(x); if(err!=cudaSuccess) { \
    fprintf(stderr,"%d %s: %s\n",__LINE__,#x,cudaGetErrorString(err)); exit(1); } } while(0)
constexpr int bytes=1769504, width=2048, layers=40;
struct Stamps {
    Tick start[5],stop[5],first[8],last[8];
    float out[width];
};
__device__ Tick stamp() {
    Tick t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}
__global__ void work(Stamps* p, int phase, int ns) {
    Tick s=stamp();
    p->start[phase]=s;
    while(stamp()-s<ns) __nanosleep(64);
    p->stop[phase]=stamp();
}
__global__ void scatter(Stamps* p,const float* down) {
    if(!threadIdx.x) p->first[blockIdx.x]=stamp();
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    float x=0;
    #pragma unroll
    for(int j=0;j<8;++j)
        x=__bfloat162float(__float2bfloat16(x+__bfloat162float(
            __float2bfloat16(down[j*width+i]*0.125f))));
    p->out[i]=x;
    __syncthreads();
    if(!threadIdx.x) p->last[blockIdx.x]=stamp();
}
struct Graph {
    cudaGraphExec_t exec{};
    void init(cudaStream_t s, Stamps* p, float* down, int n, int first=0, int end=5) {
        OK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<n;++i) {
            for(int j=first;j<end;++j) {
                if(j==2) scatter<<<8,256,0,s>>>(p+i,down);
                else work<<<1,1,0,s>>>(p+i,j,j==0?160000:j==1?78000:j==3?10000:60000);
            }
        }
        cudaGraph_t g{};
        OK(cudaStreamEndCapture(s,&g));
        OK(cudaGraphInstantiate(&exec,g,0));
        OK(cudaGraphUpload(exec,s));
        OK(cudaGraphDestroy(g));
    }
    void run(cudaStream_t stream) { OK(cudaGraphLaunch(exec,stream)); }
    ~Graph() {if(exec) OK(cudaGraphExecDestroy(exec));}
};
enum Order { compute, dma, between, advance, ahead, joined, wait_copy, embedded };
const char* orders[]={"compute","dma","between","advance","ahead","joined","wait","embedded"};
const char* configs[]={"nb","legacy","hi_compute","hi_dma"};
struct Case {int order, copies, chunk, config, span, depth;};
std::vector<Case> sweep() {
    std::vector<Case> cases;
    for(int order=compute;order<=embedded;++order) {
        for(int n:{0,1,2,4,8}) cases.push_back({order,n,0,0,0,0});
        for(int cfg:{1,2,3}) cases.push_back({order,4,0,cfg,0,0});
        for(int c:{64,128,256,512,1024}) cases.push_back({order,4,c,0,0,0});
    }
    // Same 200 kernels in each trial. Vary graph granularity at fixed
    // submit horizon, then vary horizon with one full layer per graph.
    for(int span:{1,2,4,8,16,40})
        for(int n:{0,3}) for(int order:{int(compute),int(dma)})
            cases.push_back({order,n,0,0,span,40});
    for(int depth:{1,2,4,8,16})
        for(int order:{int(compute),int(dma)})
            cases.push_back({order,3,0,0,1,depth});
    return cases;
}

int main(int argc,char** argv) {
    bool trace=argc>=2 && !strcmp(argv[1],"--trace");
    if(argc>3 || (argc>1 && !trace)) return 1;
    FILE* out=argc==3?std::fopen(argv[2],"wb"):stdout;
    if(!out) return 1;
    constexpr int volume=layers*3*bytes;
    char *h,*d;
    Stamps* p;
    float* down;
    OK(cudaMallocHost(&h,volume)); OK(cudaMalloc(&d,volume));
    for(int i=0;i<volume;++i) h[i]=char(1+((i*37u^(i>>8)^(i>>15))%251u));
    OK(cudaMalloc(&p,layers*sizeof(Stamps))); OK(cudaMalloc(&down,width*8*sizeof(float)));
    std::vector<float> ones(width*8,1.f);
    OK(cudaMemcpy(down,ones.data(),ones.size()*sizeof(float),cudaMemcpyHostToDevice));
    std::vector<Stamps> samples(layers);
    std::vector<char> check(volume);
    int low,high;
    OK(cudaDeviceGetStreamPriorityRange(&low,&high));
    fprintf(stderr,"range %d to %d, trace=%d\n",low,high,int(trace));
    cudaStream_t main_nb,main_high,copy_nb,copy_high;
    for(auto s:{&main_nb,&copy_nb}) OK(cudaStreamCreateWithPriority(s,cudaStreamNonBlocking,0));
    for(auto s:{&main_high,&copy_high}) OK(cudaStreamCreateWithPriority(s,cudaStreamNonBlocking,high));
    cudaEvent_t route,copied;
    OK(cudaEventCreateWithFlags(&route,cudaEventDisableTiming));
    OK(cudaEventCreateWithFlags(&copied,cudaEventDisableTiming));
    Graph part[5],tail,body;
    for(int i=0;i<5;++i) part[i].init(main_nb,p,down,1,i,i+1);
    tail.init(main_nb,p,down,1,2);
    body.init(main_nb,p,down,1,1);
    OK(cudaDeviceSynchronize());
    fprintf(out,"block,order,copies,kib,stream,span,depth,rep,layer,priority,copy_priority,trace,submit_ns,copy_api_ns,fence_ns,drained_ns");
    for(int i=0;i<5;++i) fprintf(out,",s%d,e%d",i,i);
    fprintf(out,"\n");
    std::mt19937 rng(1802);
    for(int block=0;block<3;++block) {
        auto cases=sweep();
        std::shuffle(cases.begin(),cases.end(),rng);
        for(auto [order,n,c,cfg,span,depth]:cases) {
            auto main=cfg==1?nullptr:cfg==2?main_high:main_nb;
            auto tx=cfg==3?copy_high:copy_nb;
            int chunk=c?c*1024:bytes;
            int size=span?layers:1;
            Graph graphs[layers];
            if(span) for(int i=0;i<size;i+=span)
                graphs[i].init(main_nb,p+i,down,std::min(span,size-i));
            OK(cudaDeviceSynchronize());
            int reps=trace?(span?1:3):(span?6:35);
            for(int rep=span?-1:-4;rep<reps;++rep) {
                bool validate=rep==reps-1;
                OK(cudaMemsetAsync(p,0,size*sizeof(Stamps),main_nb));
                if(validate && n) OK(cudaMemsetAsync(d,0,size*n*bytes,main_nb));
                OK(cudaStreamSynchronize(main_nb));
                Tick copy_api=0, fence=0;
                auto transfer=[&](int layer,int count) {
                    if(!n) return;
                    auto begin=now();
                    for(int j=n*layer;j<n*(layer+count);++j)
                        for(int k=0;k<bytes;k+=chunk) {
                            int offset=j*bytes+k;
                            OK(cudaMemcpyAsync(d+offset,h+offset,std::min(chunk,bytes-k),cudaMemcpyHostToDevice,tx));
                        }
                    copy_api+=now()-begin;
                };
                auto wait_route=[&] {
                    auto start=now();
                    OK(cudaEventSynchronize(route));
                    fence+=now()-start;
                };
                if(trace && rep>=0) nvtxRangePushA("W18.trial");
                Tick begin=now();
                if(span) {
                    for(int i=0;i<size;i+=depth) {
                        auto group=std::min(depth,size-i);
                        if(order==dma) transfer(i,group);
                        for(int j=i;j<i+group;j+=span) graphs[j].run(main);
                        if(order==compute) transfer(i,group);
                    }
                } else {
                    part[0].run(main);
                    OK(cudaEventRecord(route,main));
                    if(order==embedded) body.run(main);
                    else part[1].run(main);
                    if(order!=advance && order!=ahead) wait_route();
                    if(order==dma || order==wait_copy || order==joined) transfer(0,1);
                    if(order==wait_copy) {
                        OK(cudaEventRecord(copied,tx));
                        OK(cudaStreamWaitEvent(main,copied,0));
                    }
                    if(order==joined) tail.run(main);
                    else if(order!=embedded) {
                        part[2].run(main);
                        if(order==between || order==advance) transfer(0,1);
                        part[3].run(main);
                        part[4].run(main);
                    }
                    if(order==ahead) wait_route();
                    if(order==compute || order==ahead || order==embedded) transfer(0,1);
                }
                Tick posted=now();
                OK(cudaDeviceSynchronize());
                Tick drained=now();
                if(trace && rep>=0) nvtxRangePop();
                OK(cudaMemcpy(samples.data(),p,size*sizeof(Stamps),cudaMemcpyDeviceToHost));
                if(validate && n) {
                    OK(cudaMemcpy(check.data(),d,size*n*bytes,cudaMemcpyDeviceToHost));
                    if(memcmp(check.data(),h,size*n*bytes)) return 2;
                }
                for(int i=0;i<size;++i) {
                    auto& x=samples[i];
                    for(float v:x.out) if(v!=1.f) return 3;
                    x.start[2]=*std::min_element(x.first,x.first+8);
                    x.stop[2]=*std::max_element(x.last,x.last+8);
                    for(int j=0;j<5;++j) {
                        if(!x.start[j] || x.stop[j]<x.start[j]) return 4;
                        if(j && x.start[j]<x.stop[j-1]) return 5;
                    }
                    if(i && x.start[0]<samples[i-1].stop[4]) return 6;
                    if(rep<0) continue;
                    fprintf(out,"%d,%s,%d,%d,%s,%d,%d,%d,%d,%d,%d,%d,%llu,%llu,%llu,%llu",
                        block,orders[order],n,c,configs[cfg],span,depth,rep,i,cfg==2?high:0,cfg==3?high:0,
                        int(trace),posted-begin,copy_api,fence,drained-begin);
                    for(int j=0;j<5;++j) fprintf(out,",%llu,%llu",x.start[j]-samples[0].start[0],x.stop[j]-samples[0].start[0]);
                    fprintf(out,"\n");
                }
            }
        }
        fflush(out);
    }
    if(ferror(out)) return 7;
    if(out!=stdout && fclose(out)) return 8;
    OK(cudaEventDestroy(route)); OK(cudaEventDestroy(copied));
    for(auto s:{main_nb,main_high,copy_nb,copy_high}) OK(cudaStreamDestroy(s));
    OK(cudaFreeHost(h)); OK(cudaFree(d)); OK(cudaFree(p)); OK(cudaFree(down));
}
