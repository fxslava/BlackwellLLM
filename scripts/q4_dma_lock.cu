// Standalone two-thread probe of pageable D2H interference with pinned H2D.
// Compile with nvcc -O3 -std=c++20 -arch=sm_120. Use the GPU lease.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

#define CHECK(expr) do { auto e_ = (expr); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e_)); std::exit(1); } } while (0)
using Clock = std::chrono::steady_clock;
constexpr size_t route = 32768, burst = 14156032;

__global__ void backlog(unsigned long long ticks, unsigned char* dst) {
    auto begin = clock64();
    while (clock64()-begin < ticks) {}
    for (int i = 0; i < route; ++i) dst[i] = 9;
}

int main() {
    unsigned char *src, *dst, *host, *ids;
    cudaStream_t transfer;
    cudaEvent_t ready;

    int freq;
    CHECK(cudaDeviceGetAttribute(&freq,cudaDevAttrClockRate,0));
    std::vector<unsigned char> pageable(route), pageable_src(burst,7), verify(burst);
    CHECK(cudaMallocHost(&src,burst));
    CHECK(cudaMallocHost(&host,route));
    CHECK(cudaMalloc(&dst,burst));
    CHECK(cudaMalloc(&ids,route));
    CHECK(cudaStreamCreateWithFlags(&transfer,cudaStreamNonBlocking));
    CHECK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    std::fill_n(src,burst,7);
    CHECK(cudaMemcpyAsync(dst,src,burst,cudaMemcpyHostToDevice,transfer));
    CHECK(cudaStreamSynchronize(transfer));
    backlog<<<1,1>>>(freq,ids);
    CHECK(cudaDeviceSynchronize());
    constexpr int variants = 8, rounds = 13;
    std::array<int,variants> modes{};
    for (int i=0;i<variants;++i) modes[i]=i;
    std::mt19937 rng(8);
    std::barrier rendezvous(2);
    Clock::time_point start,submit,returned,done;
    int mode=0;
    std::thread worker([&]{
        CHECK(cudaSetDevice(0));
        for (int i=0;i<(rounds+1)*variants;++i) {
            rendezvous.arrive_and_wait();
            while(Clock::now()-start<std::chrono::milliseconds(2)) {}
            submit=Clock::now();
            CHECK(cudaMemcpyAsync(dst,mode==7 ? pageable_src.data() : src,burst,cudaMemcpyHostToDevice,transfer));
            returned=Clock::now();
            CHECK(cudaStreamSynchronize(transfer));
            done=Clock::now();
            rendezvous.arrive_and_wait();
        }
    });
    std::puts("trial,mode,request_us,issue_us,completion_us,owner_us");
    for(int trial=-1;trial<rounds;++trial) {
        std::shuffle(modes.begin(),modes.end(),rng);
        for(int variant:modes) {
            mode=variant;
            auto* target=(mode==1 || mode==3 || mode==4) ? host : pageable.data();
            std::fill_n(target,route,0);
            CHECK(cudaMemset(dst,0,burst));
            CHECK(cudaStreamSynchronize(nullptr));
            backlog<<<1,1>>>(16ull*freq,ids);
            CHECK(cudaGetLastError());
            start=Clock::now();
            rendezvous.arrive_and_wait();
            if(mode==6) {
                CHECK(cudaEventRecord(ready,nullptr));
                CHECK(cudaEventSynchronize(ready));
            } else if(mode>=5) CHECK(cudaStreamSynchronize(nullptr));
            if(mode==2 || mode==3 || mode==4) {
                CHECK(cudaMemcpyAsync(target,ids,route,cudaMemcpyDeviceToHost,nullptr));
                if(mode==4) {
                    CHECK(cudaEventRecord(ready,nullptr));
                    CHECK(cudaEventSynchronize(ready));
                } else CHECK(cudaStreamSynchronize(nullptr));
            } else CHECK(cudaMemcpy(target,ids,route,cudaMemcpyDeviceToHost));
            auto end=Clock::now();
            rendezvous.arrive_and_wait();
            if(!std::all_of(target,target+route,[](auto x){return x==9;})) std::exit(2);
            CHECK(cudaMemcpy(verify.data(),dst,burst,cudaMemcpyDeviceToHost));
            if(verify!=pageable_src) std::exit(3);
            auto us=[](auto d){return std::chrono::duration<double,std::micro>(d).count();};
            if(trial>=0) std::printf("%d,%d,%.3f,%.3f,%.3f,%.3f\n",trial,mode,
                us(submit-start),us(returned-submit),us(done-start),us(end-start));
        }
    }
    worker.join();
    CHECK(cudaEventDestroy(ready));
    CHECK(cudaStreamDestroy(transfer));
    CHECK(cudaFree(ids));
    CHECK(cudaFree(dst));
    CHECK(cudaFreeHost(host));
    CHECK(cudaFreeHost(src));
}
