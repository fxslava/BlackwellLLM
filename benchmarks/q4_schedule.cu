// Wave 17 scheduling probe. Build standalone with nvcc -O3 -std=c++20 -arch=sm_120.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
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
constexpr int bytes=1769504, width=2048;
struct Buffer {
    Tick end, start[8], stop[8], next;
    float down[8*width], out[width];
};
__device__ Tick stamp() {
    Tick t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}
// Use single CTA stand-ins for router, resident projection and merge entry.
__global__ void work(Buffer* p, int duration, int phase) {
    Tick s=stamp();
    if(phase==2) p->next=s;
    while(stamp()-s<duration) __nanosleep(64);
    if(phase==1) p->end=stamp();
}
__global__ void scatter(Buffer* p) {
    if(!threadIdx.x) p->start[blockIdx.x]=stamp();
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    float x=0;
    #pragma unroll
    for(int j=0;j<8;++j)
        x=__bfloat162float(__float2bfloat16(x+__bfloat162float(
            __float2bfloat16(p->down[j*width+i]*0.125f))));
    p->out[i]=x;
    __syncthreads();
    if(!threadIdx.x) p->stop[blockIdx.x]=stamp();
}
struct Graph {
    cudaGraph_t g{};
    cudaGraphExec_t exec{};
    cudaGraphNode_t copies[8]{};
    void init() { OK(cudaGraphCreate(&g,0)); }
    void prepare(cudaStream_t s) {
        OK(cudaGraphInstantiate(&exec,g,0));
        OK(cudaGraphUpload(exec,s));
    }
    void run(cudaStream_t s) { OK(cudaGraphLaunch(exec,s)); }
    ~Graph() {
        if(exec) OK(cudaGraphExecDestroy(exec));
        if(g) OK(cudaGraphDestroy(g));
    }
    cudaGraphNode_t kernel(Buffer* p,int phase,cudaGraphNode_t prev=nullptr) {
        int ns=phase==4?20000:phase==0?160000:phase==1?78000:10000;
        if(phase==4) phase=1;
        void* args[]={&p,&ns,&phase};
        cudaKernelNodeParams params{};
        params.func=phase==3?(void*)scatter:(void*)work;
        params.gridDim=dim3(phase==3?8:1);
        params.blockDim=dim3(phase==3?256:1);
        params.kernelParams=args;
        cudaGraphNode_t node;
        OK(cudaGraphAddKernelNode(&node,g,prev?&prev:nullptr,prev?1:0,&params));
        return node;
    }
};
enum Mode { cross, before, after, queued, same, events, priority, separate, update,
            embedded, unified, multi, positive, explicit_main, query, copy_events, short_head, ahead, boundary, scatter_graph, count };
const char* names[]={"cross","before","after","queued","same","events","priority",
                     "separate","update","embedded","unified","multi","positive","explicit","query","copy_events","short_head","ahead","boundary","scatter_graph"};
struct Trial {int mode,n;};
int main() {
    Buffer* p;
    char *h,*d;
    OK(cudaMallocHost(&h,16*bytes));
    OK(cudaMalloc(&d,16*bytes));
    for(int i=0;i<16;++i) std::memset(h+i*bytes,i+1,bytes);
    OK(cudaMalloc(&p,sizeof(Buffer)));
    Buffer sample{};
    std::fill_n(sample.down,8*width,1.f);
    OK(cudaMemcpy(p,&sample,sizeof(sample),cudaMemcpyHostToDevice));
    cudaStream_t nonblock,side,dma,high;
    for(auto s:{&nonblock,&side,&dma}) OK(cudaStreamCreateWithFlags(s,cudaStreamNonBlocking));
    int low,hi;
    OK(cudaDeviceGetStreamPriorityRange(&low,&hi));
    fprintf(stderr,"priority range %d %d\n",low,hi);
    OK(cudaStreamCreateWithPriority(&high,cudaStreamNonBlocking,hi));
    cudaEvent_t route,ready,done,copied;
    for(auto e:{&route,&ready,&done,&copied}) OK(cudaEventCreateWithFlags(e,cudaEventDisableTiming));
    cudaEvent_t progress[8];
    for(auto& e:progress) OK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
    Graph router,resident,merge,shorter,terminal;
    terminal.init(); terminal.kernel(p,3); terminal.prepare(nonblock);
    router.init(); router.kernel(p,0); router.prepare(nonblock);
    resident.init(); resident.kernel(p,1); resident.prepare(nonblock);
    shorter.init(); shorter.kernel(p,4); shorter.prepare(nonblock);
    merge.init(); merge.kernel(p,2); merge.prepare(nonblock);
    scatter<<<8,256,0,nonblock>>>(p);
    OK(cudaDeviceSynchronize());
    puts("block,mode,n,rep,pre_ns,post_ns,span_ns,submit_ns,update_ns,prepare_ns,free_delta_bytes");
    std::mt19937 rng(1704);
    for(int block=0;block<3;++block) {
        std::vector<Trial> trials;
        for(int mode=0;mode<count;++mode)
            for(int n=0;n<=8;++n) trials.push_back({mode,n});
        std::shuffle(trials.begin(),trials.end(),rng);
        for(auto [m,n]:trials) {
            cudaStream_t main=m==explicit_main?nonblock:nullptr;
            cudaStream_t s=m==priority?high:(m==same||m==events)?main:side;
            bool shared=m==unified||m==multi||m==boundary;
            bool inlineGraph=shared||m==embedded;
            bool dedicated=(m==separate||m==update)&&n;
            Graph g;
            size_t a,b,total;
            OK(cudaMemGetInfo(&a,&total));
            auto t=now();
            if(inlineGraph||dedicated) {
                g.init();
                if(inlineGraph) {
                    cudaGraphNode_t prev=nullptr;
                    for(int i=0;i<(m==multi?3:1);++i) {
                        prev=g.kernel(p,1,prev);
                        prev=g.kernel(p,3,prev);
                        if(m!=boundary) prev=g.kernel(p,2,prev);
                    }
                }
                if(shared||dedicated)
                    for(int i=0;i<n;++i)
                        OK(cudaGraphAddMemcpyNode1D(&g.copies[i],g.g,nullptr,0,d+i*bytes,
                                                    h+i*bytes,bytes,cudaMemcpyHostToDevice));
                g.prepare(main);
                OK(cudaStreamSynchronize(main));
            }
            auto prep=now()-t;
            OK(cudaMemGetInfo(&b,&total));
            for(int rep=-5;rep<35;++rep) {
                int offset=m==update&&rep%2?8:0;
                if(rep>=33) {
                    OK(cudaMemsetAsync(d,0,16*bytes,main));
                    OK(cudaMemsetAsync(p,0,offsetof(Buffer,down),main));
                    OK(cudaMemsetAsync(p->out,0,width*sizeof(float),main));
                    OK(cudaStreamSynchronize(main));
                }
                router.run(main);
                OK(cudaEventRecord(route,main));
                (inlineGraph?g:m==short_head?shorter:resident).run(main);
                if(m!=queued && m!=ahead) OK(cudaEventSynchronize(route));
                auto begin=now();
                Tick changed=0;
                auto transfer=[&] {
                    if(shared) return;
                    if(m==update&&n) {
                        auto t0=now();
                        for(int i=0;i<n;++i) {
                            int j=(i+offset)*bytes;
                            OK(cudaGraphExecMemcpyNodeSetParams1D(g.exec,g.copies[i],d+j,h+j,
                                                                  bytes,cudaMemcpyHostToDevice));
                        }
                        changed=now()-t0;
                    }
                    if(dedicated) g.run(dma);
                    else for(int i=0;i<n;++i) {
                        OK(cudaMemcpyAsync(d+i*bytes,h+i*bytes,bytes,cudaMemcpyHostToDevice,dma));
                        if(m==copy_events) OK(cudaEventRecord(progress[i],dma));
                    }
                };
                if(inlineGraph) {
                    transfer();
                    if(m==boundary) merge.run(main);
                }
                else {
                    if(m==before||m==positive) transfer();
                    if(m!=same) {
                        OK(cudaEventRecord(ready,main));
                        OK(cudaStreamWaitEvent(s,ready,0));
                    }
                    if(m==positive) {
                        OK(cudaEventRecord(copied,dma));
                        OK(cudaStreamWaitEvent(s,copied,0));
                    }
                    if(m==scatter_graph) terminal.run(s);
                    else scatter<<<8,256,0,s>>>(p);
                    if(m!=same) {
                        OK(cudaEventRecord(done,s));
                        OK(cudaStreamWaitEvent(main,done,0));
                    }
                    if(m==query) {
                        auto st=cudaStreamQuery(s);
                        if(st!=cudaErrorNotReady) OK(st);
                    }
                    if(m!=before&&m!=after&&m!=positive&&m!=ahead) transfer();
                    merge.run(main);
                    if(m==ahead) OK(cudaEventSynchronize(route));
                    if(m==after||m==ahead) transfer();
                }
                auto submit=now()-begin;
                OK(cudaDeviceSynchronize());
                OK(cudaMemcpy(&sample,p,sizeof(sample),cudaMemcpyDeviceToHost));
                Tick start=*std::min_element(sample.start,sample.start+8);
                Tick stop=*std::max_element(sample.stop,sample.stop+8);
                if(start<sample.end || stop<start || sample.next<stop) return 2;
                for(auto x:sample.out) if(x!=1.f) return 3;
                if(rep>=0) printf("%d,%s,%d,%d,%llu,%llu,%llu,%llu,%llu,%llu,%lld\n",
                    block,names[m],n,rep,start-sample.end,sample.next-stop,sample.next-sample.end,
                    submit,changed,prep,(long long)a-(long long)b);
                if(rep==33||rep==34) {
                    std::vector<char> check(n*bytes);
                    if(n) {
                        OK(cudaMemcpy(check.data(),d+offset*bytes,n*bytes,cudaMemcpyDeviceToHost));
                        if(std::memcmp(check.data(),h+offset*bytes,n*bytes)) return 4;
                    }
                }
            }
        }
        fflush(stdout);
    }
    OK(cudaFreeHost(h)); OK(cudaFree(d)); OK(cudaFree(p));
    for(auto e:{route,ready,done,copied}) OK(cudaEventDestroy(e));
    for(auto e:progress) OK(cudaEventDestroy(e));
    for(auto s:{nonblock,side,dma,high}) OK(cudaStreamDestroy(s));
}
