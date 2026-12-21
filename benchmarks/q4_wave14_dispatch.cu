// Isolate dispatch overhead. Replay measured layer widths from stdin.
// No engine, no inference, no concurrent readers. Times are host ns.
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CHECK(expr) do { auto rc=(expr); if(rc!=cudaSuccess){ \
    std::fprintf(stderr,"%s failed at %d\n",cudaGetErrorString(rc),__LINE__); \
    std::abort(); }} while(0)

using Clock=std::chrono::steady_clock;
using Time=Clock::time_point;
long long ns(Time a,Time b) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();
}

int main() {
    constexpr size_t stride=1769504, bytes=8*stride;
    int least, greatest;
    CHECK(cudaSetDevice(0));
    CHECK(cudaDeviceGetStreamPriorityRange(&least,&greatest));
    cudaStream_t streams[2];
    CHECK(cudaStreamCreateWithFlags(&streams[0],cudaStreamNonBlocking));
    CHECK(cudaStreamCreateWithPriority(&streams[1],cudaStreamNonBlocking,greatest));
    unsigned char *src, *dst;
    CHECK(cudaMallocHost(&src,bytes));
    CHECK(cudaMalloc(&dst,bytes));
    for (unsigned i=0;i<8;++i) std::memset(src+i*stride,i+1,stride);
    std::vector<int> counts;
    int n;
    while (std::scanf("%d",&n)==1) {
        if (n<0 || n>8) return 2;
        if (n) counts.push_back(n);
    }
    if (counts.empty()) return 3;
    std::printf("round,helper,priority,records,first_call_ns,submit_ns,join_ns\n");
    // Only the owner writes descriptors and waits for completion. The
    // persistent helper sees the same immutable src, destination and stream.
    std::atomic<int> state{0};
    Time first, submitted;
    cudaStream_t stream{};
    auto issue=[&] {
        first=Clock::now();
        for (int i=0;i<n;++i)
            CHECK(cudaMemcpyAsync(dst+i*stride,src+i*stride,stride,cudaMemcpyHostToDevice,stream));
        submitted=Clock::now();
    };
    std::thread worker([&]{
        CHECK(cudaSetDevice(0));
        for (;;) {
            state.wait(0);
            if (state.load()==2) return;
            issue();
            state.store(0);
            state.notify_one();
        }
    });
    for(int round=0;round<=3;++round) {
        for(int variant=0;variant<4;++variant) {
            const int arm=(round+variant)%4;
            const bool helper=arm&1;
            stream=streams[arm>>1];
            int priority;
            CHECK(cudaStreamGetPriority(stream,&priority));
            for(int count:counts) {
                n=count;
                auto start=Clock::now();
                if (helper) {
                    state.store(1);
                    state.notify_one();
                    state.wait(1);
                } else issue();
                CHECK(cudaStreamSynchronize(stream));
                auto end=Clock::now();
                if (round)
                    std::printf("%d,%d,%d,%d,%lld,%lld,%lld\n",round,int(helper),priority,n,
                                ns(start,first),ns(start,submitted),ns(start,end));
            }
        }
    }
    state.store(2);
    state.notify_one();
    worker.join();
    std::vector<unsigned char> check(bytes);
    CHECK(cudaMemcpy(check.data(),dst,bytes,cudaMemcpyDeviceToHost));
    if (std::memcmp(src,check.data(),stride*(*std::max_element(counts.begin(),counts.end())))) return 4;
    for (auto s:streams) CHECK(cudaStreamDestroy(s));
    CHECK(cudaFree(dst));
    CHECK(cudaFreeHost(src));
}
