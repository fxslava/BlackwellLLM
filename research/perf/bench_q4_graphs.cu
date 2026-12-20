// Synthetic CUDA Graph feasibility study. Standalone SM120 translation unit.
// Include decoder kernels to launch the same ordered recurrence on a
// nonblocking capture stream without changing the ordinary session API.
#define NOMINMAX
#include "kernels/ssm_kernels.cu"
#include "kernels/bf16_linear.cu"
#include "kernels/q4_gemm.cu"
#include "kernels/q4_portable.cu"
#include "kernels/q4_score.cuh"
#include "kernels/q4_radix_index.cuh"
#include <nvtx3/nvToolsExt.h>
#include <chrono>
#include <algorithm>
#include <array>
#include <random>
#include <vector>
#include <string>
#include <cstdio>

namespace {
namespace ssm = blackwell::ssm;
namespace q4 = blackwell::qwen4;
using Clock = std::chrono::steady_clock;
using Params = cudaKernelNodeParams;
#define GPU(expr) do { auto err_ = (expr); if (err_ != cudaSuccess) { \
    fprintf(stderr,"%d %s: %s\n",__LINE__,#expr,cudaGetErrorString(err_)); exit(1); } } while (0)
#define CHECK(expr) do { if (!(expr)) { fprintf(stderr,"failed %d %s\n",__LINE__,#expr); exit(2); } } while (0)

double us(Clock::time_point t) {
    return std::chrono::duration<double,std::micro>(Clock::now()-t).count();
}

struct Arena {
    std::vector<void*> allocations;
    ~Arena() { for(auto p:allocations) GPU(cudaFree(p)); }
    template<class T=float> T* take(size_t n, float scale=0) {
        T* p{};
        GPU(cudaMalloc(&p,n*sizeof(T)));
        allocations.push_back(p);
        if (scale) {
            std::vector<T> host(n);
            for (size_t i=0;i<n;++i) host[i]=T((int((i*73+11)%113)-55)*scale);
            GPU(cudaMemcpy(p,host.data(),n*sizeof(T),cudaMemcpyHostToDevice));
        } else GPU(cudaMemset(p,0,n*sizeof(T)));
        return p;
    }
};
using Memory = std::vector<std::pair<void*,size_t>>;
std::vector<unsigned char> snapshot(const Memory& outputs, bool reset) {
    std::vector<unsigned char> bytes;
    for (auto [addr,n]: outputs) {
        if(reset) GPU(cudaMemset(addr,0,n));
        else {
            auto pos=bytes.size();
            bytes.resize(pos+n);
            GPU(cudaMemcpy(bytes.data()+pos,addr,n,cudaMemcpyDeviceToHost));
        }
    }
    GPU(cudaStreamSynchronize(nullptr));
    return bytes;
}

struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    std::vector<cudaGraphNode_t> nodes;
    std::vector<Params> args;
    ~Graph() { GPU(cudaGraphExecDestroy(exec)); GPU(cudaGraphDestroy(graph)); }
    void inspect() {
        size_t count{}, n=1;
        GPU(cudaGraphGetNodes(graph,nullptr,&count));
        cudaGraphNode_t node{};
        GPU(cudaGraphGetRootNodes(graph,&node,&n));
        CHECK(n==1);
        while(n) {
            nodes.push_back(node);
            Params p{};
            GPU(cudaGraphKernelNodeGetParams(node,&p));
            args.push_back(p);
            auto prev=node;
            n=1;
            GPU(cudaGraphNodeGetDependentNodes(prev,&node,nullptr,&n));
        }
        CHECK(nodes.size()==count);
    }
    void rebuild(const Graph& src) {
        GPU(cudaGraphCreate(&graph,0));
        cudaGraphNode_t last{};
        for (auto& param : src.args) {
            cudaGraphNode_t next;
            GPU(cudaGraphAddKernelNode(&next,graph,last ? &last : nullptr,last?1:0,&param));
            last=next;
        }
    }
    void patch(Graph& from) {
        CHECK(nodes.size()==from.args.size());
        for (size_t i=0;i<nodes.size();++i)
            GPU(cudaGraphExecKernelNodeSetParams(exec,nodes[i],&from.args[i]));
    }
};

template<class Submit>
void trial(const char* label, Submit submit, const Memory& outputs, bool trace, int iters) {
    cudaStream_t s,xfer;
    GPU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    GPU(cudaStreamCreateWithFlags(&xfer,cudaStreamNonBlocking));
    cudaEvent_t begin,end,ready,used;
    GPU(cudaEventCreate(&begin)); GPU(cudaEventCreate(&end));
    GPU(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    GPU(cudaEventCreateWithFlags(&used,cudaEventDisableTiming));
    GPU(cudaDeviceSynchronize());
    const char* names[]={"direct","captured","explicit","updated","buckets","variable"};
    Graph g[3];
    for(int i=0;i<2;++i) submit(i,s);
    GPU(cudaStreamSynchronize(s));
    for(int i=0;i<3;++i) {
        auto t=Clock::now();
        if (i<2) {
            GPU(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            submit(i,s);
            GPU(cudaStreamEndCapture(s,&g[i].graph));
        } else g[i].rebuild(g[0]);
        auto construct=us(t);
        g[i].inspect();
        t=Clock::now();
        GPU(cudaGraphInstantiate(&g[i].exec,g[i].graph,0));
        auto create=us(t);
        t=Clock::now();
        GPU(cudaGraphLaunch(g[i].exec,s)); GPU(cudaStreamSynchronize(s));
        printf("setup,%s,%d,%zu,%.3f,%.3f,%.3f\n",label,i,g[i].nodes.size(),construct,create,us(t));
    }
    auto launch=[&](int mode,int j) {
        if(mode==0 || mode==5) submit(j,s);
        else {
            if(mode==3) g[2].patch(g[j]);
            GPU(cudaGraphLaunch(g[mode==2 || mode==3 ? 2 : mode==4 ? j : 0].exec,s));
        }
    };
    // Two-launch continuation. Returning to the owner follows the same
    // external reuse fence for ordinary, static and updated executables.
    unsigned char *host{}, *device{};
    GPU(cudaMallocHost(&host,14156032));
    GPU(cudaMalloc(&device,14156032));
    std::fill_n(host,14156032,0x52);
    for (int mode=1;mode<=4;++mode) {
        std::vector<unsigned char> reference;
        for(int candidate=0;candidate<2;++candidate) {
            snapshot(outputs,true);
            for(int j:{0,1}) {
                GPU(cudaStreamWaitEvent(xfer,used));
                GPU(cudaMemcpyAsync(device,host,14156032,cudaMemcpyHostToDevice,xfer));
                GPU(cudaEventRecord(ready,xfer));
                GPU(cudaStreamWaitEvent(s,ready));
                launch(candidate ? mode : 0,mode>=3 ? j : 0);
                GPU(cudaEventRecord(used,s));
            }
            GPU(cudaStreamSynchronize(s));
            auto result=snapshot(outputs,false);
            if(candidate) CHECK(reference==result);
            else {
                CHECK(std::any_of(result.begin(),result.end(),[](auto v){return v!=0;}));
                reference=std::move(result);
            }
        }
        if(mode==3) g[2].patch(g[0]);
    }
    GPU(cudaFreeHost(host)); GPU(cudaFree(device));
    auto update=Clock::now();
    for(int i=0;i<100;++i) g[2].patch(g[i%2]);
    printf("update,%s,%.4f\n",label,us(update)/100);
    g[2].patch(g[0]);
    std::array<int,6> order{0,1,2,3,4,5};
    std::mt19937 rng(4242);
    for(int rep=-1;rep<(trace?1:11);++rep) {
        std::shuffle(order.begin(),order.end(),rng);
        for(int mode:order) {
            snapshot(outputs,true);
            auto tag=std::string("w8.")+label+"."+names[mode];
            if(trace && rep>=0) nvtxRangePushA(tag.c_str());
            auto t=Clock::now();
            GPU(cudaEventRecord(begin,s));
            auto a=Clock::now();
            for(int j=0;j<iters;++j) launch(mode,mode>=3 ? j%2 : 0);
            auto issue=us(a);
            GPU(cudaEventRecord(end,s)); GPU(cudaEventSynchronize(end));
            auto wall=us(t);
            if(trace && rep>=0) nvtxRangePop();
            float ms=0;
            GPU(cudaEventElapsedTime(&ms,begin,end));
            if(rep>=0) printf("sample,%s,%s,%d,%d,%.4f,%.4f,%.4f\n",label,names[mode],rep,iters,
                               issue/iters,ms*1e3/iters,wall/iters);
            if(mode==3) g[2].patch(g[0]);
        }
    }
    GPU(cudaEventDestroy(begin)); GPU(cudaEventDestroy(end));
    GPU(cudaEventDestroy(ready)); GPU(cudaEventDestroy(used));
    GPU(cudaStreamDestroy(s)); GPU(cudaStreamDestroy(xfer));
}

void gdn(bool trace, int slices) {
    Arena a;
    constexpr int n=64, h=2048, d=8192, v=4096, heads=32;
    auto W=[&](size_t size){return a.take<__nv_bfloat16>(size,.0001f);};
    auto x=a.take(n*h*(slices+1),.012f), y=a.take(n*h*slices);
    auto state=a.take(v*128), history=a.take(d*3);
    auto cw=W(d*4), dw=W(heads), lw=W(heads), gw=W(128);
    auto conv=a.take(d*4), dt=a.take(heads), loga=a.take(heads), gamma=a.take(128);
    auto qkvw=W(d*h), zw=W(v*h), aw=W(heads*h), bw=W(heads*h), ow=W(h*v);
    auto raw=a.take(n*d), qkv=a.take(n*d+32), z=a.take(n*v);
    auto alpha=a.take(n*heads), beta=a.take(n*heads);
    auto q=a.take(n*v), k=a.take(n*v), val=a.take(n*v), out=a.take(n*v), gated=a.take(n*v);
    auto submit=[&](int variant,cudaStream_t s) {
        for(int i=0;i<slices;++i) {
            auto src=x+(i+variant)*h*n;
            ssm::launch_bf16_to_f32(cw,conv,d*4,s);
            ssm::launch_bf16_to_f32(dw,dt,heads,s);
            ssm::launch_bf16_to_f32(lw,loga,heads,s);
            ssm::launch_bf16_to_f32(gw,gamma,128,s);
            launch_bf16_gemv_batched(qkvw,src,raw,d,h,n,s,true);
            launch_bf16_gemv_batched(zw,src,z,v,h,n,s,true);
            launch_bf16_gemv_batched(aw,src,alpha,heads,h,n,s,true);
            launch_bf16_gemv_batched(bw,src,beta,heads,h,n,s,true);
            ssm::launch_q4_gdn_inputs(raw,history,conv,qkv,beta,s,n);
            ssm::launch_ssm_split_norm_broadcast_batched(qkv,q,k,val,16,heads,128,n,s);
            ssm::ordered_columns<<<dim3(32,4),32,0,s>>>(q,k,val,alpha,dt,loga,beta,state,out,n);
            ssm::launch_q4_gdn_norm(out,z,gamma,gated,s,n);
            launch_bf16_gemv_batched(ow,gated,y+i*n*h,h,v,n,s,true);
            GPU(cudaGetLastError());
        }
    };
    trial(slices==1?"gdn64":"gdn1024",submit,{{state,v*128*4},{history,d*3*4},{y,size_t(n*h*slices)*4}},
          trace,slices==1 ? 16 : 2);
}

void qsa(bool trace) {
    Arena a;
    constexpr int n=64, groups=3072;
    q4::Indexer op{};
    op.capacity=groups*4;
    op.tokens=n;
    op.queries={a.take(n*512,.01f),n*512};
    op.keys={a.take(groups*128,.01f),groups*128};
    op.scores={a.take(groups*n),groups*n};
    op.ids={a.take<int>(n*2051),n*2051};
    auto submit=[&](int variant,cudaStream_t s) {
        auto call=op;
        call.start=call.capacity-(1+variant)*n;
        tiled_score(call,s);
        q4::select_groups_radix<<<n,256,0,s>>>(call);
        GPU(cudaGetLastError());
    };
    trial("qsa",submit,{{op.scores.data,n*groups*4},{op.ids.data,n*2051*4}},trace,64);
}

void moe(bool trace) {
    Arena a;
    constexpr int rows=296,h=2048,stride=1769504;
    auto bank=a.take<uint8_t>(8*stride);
    GPU(cudaMemset(bank,0x33,8*stride));
    auto ranks=a.take<int>(rows);
    std::vector<int> order(rows);
    for(int i=0;i<rows;++i) order[i]=8*i;
    GPU(cudaMemcpy(ranks,order.data(),rows*sizeof(int),cudaMemcpyHostToDevice));
    auto routed=a.take(rows*h), scores=a.take(rows*8,.001f);
    q4::BankGroup op{};
    op.count=8;
    op.ranks=ranks;
    op.input=a.take(rows*h,.007f);
    op.restored=a.take(2*rows*h);
    op.scales=a.take(8*op.scale_count);
    op.gate_up=a.take(rows*1024);
    op.down=a.take(rows*h);
    op.invalid=a.take<int>(1);
    for(int i=0;i<8;++i) {
        auto& e=op.experts[i];
        e.record=bank+i*stride;
        for(auto& f:e.factors) f=.001f*(i+1);
    }
    auto submit=[&](int variant,cudaStream_t s){
        auto call=op;
        int offset=0;
        constexpr int ragged[]={1,8,7,9,37,2,16,3};
        for(int i=0;i<8;++i) call.experts[i].end=(offset+=variant ? ragged[i] : 37);
        GPU(q4::launch_bank_group(call,s));
        offset=0;
        for(int i=0;i<8;++i) {
            auto end=call.experts[i].end;
            q4::portable::scatter_rows(call.down+offset*h,routed,scores,ranks+offset,end-offset,s);
            offset=end;
        }
        GPU(cudaGetLastError());
    };
    trial("moe",submit,{{op.down,rows*h*4},{routed,rows*h*4},{op.invalid,4}},trace,16);
    int status;
    GPU(cudaMemcpy(&status,op.invalid,4,cudaMemcpyDeviceToHost));
    CHECK(!status);
}
} // namespace
int main(int argc,char**) {
    bool trace=argc>1;
    gdn(trace,1);
    gdn(trace,16);
    qsa(trace);
    moe(trace);
    GPU(cudaDeviceReset());
    return 0;
}
