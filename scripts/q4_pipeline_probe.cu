// Standalone synthetic pipeline control. Compile with src/kernels/q4_gemm.cu.
#include "../src/kernels/q4_gemm.cuh"
#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <semaphore>
#include <thread>
#include <vector>
#define NOMINMAX
#include <nvtx3/nvToolsExt.h>

namespace {
using namespace blackwell::qwen4;
using Clock = std::chrono::steady_clock;
constexpr size_t stride = 1769504, bytes = 256*stride, priority_bytes = 4<<20;
constexpr int rows = 256;
double ms(Clock::time_point from) {
    return std::chrono::duration<double,std::milli>(Clock::now()-from).count();
}
void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr,"%s\n",cudaGetErrorString(result));
        std::abort();
    }
}

struct Plan { const char* name; int width,depth; bool split=false, adaptive=false, query=false; };
constexpr Plan plans[] = {
    {"compute",0,0},{"serial",8,2},{"single8x2",8,2},{"single8x3",8,3},
    {"single16x2",16,2},{"split8x2",8,2,true},{"split8x3",8,3,true},
    {"split16x2",16,2,true},{"adaptive8",8,3,false,true},
    {"query8x2",8,2,false,false,true}
};

struct Slot {
    std::binary_semaphore retired{1}, ready{0};
    cudaEvent_t copied{};
    unsigned char* address{};
    size_t offset{};
};

// Threads borrow storage from main until the last finish barrier. A descriptor
// becomes reusable when the submitter publishes its new event generation AND
// the producer observes that event complete.
struct Ring {
    Slot slots[3];
    std::barrier<> begin{3},finish{3};
    cudaStream_t stream{};
    unsigned char *pinned{}, *target{};
    const unsigned char* source{};
    int mode{};
    double pack{},api{},recycle{},transfer{};
    int third{};

    void submit(Slot& s, const Plan& p) {
        auto start=Clock::now();
        check(cudaMemcpyAsync(target+s.offset,s.address,stride*p.width,cudaMemcpyHostToDevice,stream));
        check(cudaEventRecord(s.copied,stream));
        if (p.query) {
            auto status=cudaStreamQuery(stream);
            if (status!=cudaErrorNotReady) check(status);
        }
        api+=ms(start);
    }

    void produce(const Plan& p) {
        int depth = p.adaptive ? 2 : p.depth;
        for (int i=0;i<256/p.width;++i) {
            int k=i%depth;
            auto start=Clock::now();
            if (p.adaptive && i>=2 && depth==2) {
                const auto status=cudaEventQuery(slots[k].copied);
                if (status==cudaErrorNotReady) {
                    k=2;
                    depth=3;
                    ++third;
                } else check(status);
            }
            auto& s=slots[k];
            if (p.split) s.retired.acquire();
            check(cudaEventSynchronize(s.copied));
            recycle+=ms(start);
            s.address=pinned+k*p.width*stride;
            s.offset=i*p.width*stride;
            nvtxRangePushA("pipe.pack");
            start=Clock::now();
            for(int j=0;j<p.width;++j)
                std::memcpy(s.address+j*stride,source+s.offset+j*stride,stride);
            pack+=ms(start);
            nvtxRangePop();
            if (p.split) s.ready.release();
            else submit(s,p);
        }
    }

    void run(bool producer) {
        check(cudaSetDevice(0));
        for (;;) {
            begin.arrive_and_wait();
            if(mode<0) return;
            auto start=Clock::now();
            const auto& p=plans[mode];
            if (mode>=2) {
                if (producer) produce(p);
                else if(p.split) {
                    for(int i=0;i<256/p.width;++i) {
                        auto& s=slots[i%p.depth];
                        s.ready.acquire();
                        submit(s,p);
                        s.retired.release();
                    }
                }
                if (producer!=p.split) {
                    check(cudaStreamSynchronize(stream));
                    transfer=ms(start);
                }
            }
            finish.arrive_and_wait();
        }
    }
};

float elapsed(cudaEvent_t start,cudaEvent_t end) {
    float x{};
    check(cudaEventElapsedTime(&x,start,end));
    return x;
}
} // namespace

int main(int argc,char**) {
    check(cudaSetDevice(0));
    std::mt19937 rng(309);
    std::vector<unsigned char> data(bytes), result(bytes);
    std::generate(data.begin(),data.end(),[&]{return static_cast<unsigned char>(rng());});
    for(int i=0;i<256;++i)
        std::memset(data.data()+stride*i+3*524288,0x33,BankGroup::scale_count);
    Ring ring;
    ring.source=data.data();
    unsigned char *current{},*kv{},*priority{};
    check(cudaMalloc(&current,bytes));
    check(cudaMalloc(&ring.target,bytes));
    check(cudaMalloc(&kv,priority_bytes));
    check(cudaMallocHost(&priority,priority_bytes));
    check(cudaMallocHost(&ring.pinned,32*stride));
    check(cudaMemcpy(current,data.data(),bytes,cudaMemcpyHostToDevice));
    std::memcpy(priority,data.data(),priority_bytes);
    cudaStream_t compute{},urgent{};
    int low,high;
    check(cudaDeviceGetStreamPriorityRange(&low,&high));
    check(cudaStreamCreateWithPriority(&ring.stream,cudaStreamNonBlocking,low));
    check(cudaStreamCreateWithFlags(&compute,cudaStreamNonBlocking));
    check(cudaStreamCreateWithPriority(&urgent,cudaStreamNonBlocking,high));
    for(auto& s:ring.slots) check(cudaEventCreateWithFlags(&s.copied,cudaEventDisableTiming));
    cudaEvent_t start{},end{},sent{},received{};
    for(auto e:{&start,&end,&sent,&received}) check(cudaEventCreate(e));

    BankGroup g{};
    int *ids{},*invalid{};
    float *x{},*temp{},*gate{},*scales{},*down{};
    check(cudaMalloc(&ids,rows*sizeof(int)));
    check(cudaMalloc(&invalid,sizeof(int)));
    check(cudaMalloc(&x,rows*2048*sizeof(float)));
    check(cudaMalloc(&temp,2*rows*2048*sizeof(float)));
    check(cudaMalloc(&gate,2*rows*512*sizeof(float)));
    check(cudaMalloc(&scales,8*BankGroup::scale_count*sizeof(float)));
    check(cudaMalloc(&down,rows*2048*sizeof(float)));
    std::vector<float> input(rows*2048);
    std::vector<int> ranks(rows);
    for(int i=0;i<rows;++i) ranks[i]=8*i;
    for(float& a:input) a=float(int(rng()%2049)-1024)/1024;
    check(cudaMemcpy(ids,ranks.data(),rows*sizeof(int),cudaMemcpyHostToDevice));
    check(cudaMemcpy(x,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));
    g.count=8; g.input=x; g.restored=temp; g.ranks=ids; g.gate_up=gate; g.scales=scales;
    g.down=down; g.invalid=invalid;
    std::thread producer([&]{ring.run(true);}),submitter([&]{ring.run(false);});
    std::array<int,std::size(plans)> order{};
    for(int i=0;i<int(order.size());++i) order[i]=i;
    std::vector<float> observed(rows*2048),reference;
    std::puts("trial,mode,wall,transfer,compute,priority,pack,api,recycle,grew");
    for(int trial=-1;trial<(argc>1 ? 1 : 7);++trial) {
        std::shuffle(order.begin(),order.end(),rng);
        for(int mode:order) {
            ring.mode=mode;
            const auto& p=plans[mode];
            check(cudaMemset(ring.target,0,bytes));
            check(cudaMemset(invalid,0,sizeof(int)));
            check(cudaMemset(kv,0,priority_bytes));
            check(cudaDeviceSynchronize());
            ring.transfer=ring.pack=ring.api=ring.recycle=0;
            ring.third=0;
            nvtxRangePushA(p.name);
            auto t=Clock::now();
            ring.begin.arrive_and_wait();
            if(mode==1) {
                ring.produce(p);
                check(cudaStreamSynchronize(ring.stream));
                ring.transfer=ms(t);
            }
            check(cudaEventRecord(start,compute));
            for(int i=0;i<64;++i) {
                for(int j=0;j<8;++j) {
                    auto& expert=g.experts[j];
                    expert.record=current+((i%32)*8+j)*stride;
                    expert.end=(j+1)*32;
                    for(auto& scale:expert.factors) scale=0.01f;
                }
                check(launch_bank_group(g,compute));
                if(i==31) {
                    check(cudaEventRecord(sent,compute));
                    check(cudaStreamWaitEvent(urgent,sent));
                    check(cudaMemcpyAsync(kv,priority,priority_bytes,cudaMemcpyHostToDevice,urgent));
                    check(cudaEventRecord(received,urgent));
                    check(cudaStreamWaitEvent(compute,received));
                }
            }
            check(cudaEventRecord(end,compute));
            check(cudaEventSynchronize(end));
            ring.finish.arrive_and_wait();
            const double wall=ms(t);
            nvtxRangePop();
            int bad{};
            check(cudaMemcpy(&bad,invalid,sizeof(int),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(observed.data(),down,observed.size()*sizeof(float),cudaMemcpyDeviceToHost));
            if(reference.empty()) reference=observed;
            check(cudaMemcpy(result.data(),kv,priority_bytes,cudaMemcpyDeviceToHost));
            if (bad || std::memcmp(result.data(),priority,priority_bytes) ||
                std::memcmp(reference.data(),observed.data(),observed.size()*sizeof(float))) std::abort();
            if(mode) {
                check(cudaMemcpy(result.data(),ring.target,bytes,cudaMemcpyDeviceToHost));
                if(data!=result) std::abort();
            }
            if(trial>=0) std::printf("%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d\n",
                trial,p.name,wall,ring.transfer,elapsed(start,end),elapsed(sent,received),
                ring.pack,ring.api,ring.recycle,ring.third);
        }
    }
    ring.mode=-1;
    ring.begin.arrive_and_wait();
    producer.join();
    submitter.join();
    for(auto e:{start,end,sent,received}) check(cudaEventDestroy(e));
    for(auto& s:ring.slots) check(cudaEventDestroy(s.copied));
    for(auto s:{ring.stream,compute,urgent}) check(cudaStreamDestroy(s));
    for(auto p:{current,ring.target,kv}) check(cudaFree(p));
    for(auto p:{temp,x,gate,scales,down}) check(cudaFree(p));
    check(cudaFree(ids));
    check(cudaFree(invalid));
    check(cudaFreeHost(priority));
    check(cudaFreeHost(ring.pinned));
}
