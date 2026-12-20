// Isolate double-buffered Q4 bank staging on Windows. The stream query
// is a submission experiment, never a substitute for the reuse fence.
#include <cuda_runtime.h>
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call) do { auto err = (call); if(err != cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(err)); return 1; } } while (0)

int main() {
    using Clock = std::chrono::steady_clock;
    constexpr size_t stride=1769504, burst=8*stride, bytes=32*burst;
    std::vector<unsigned char> data(bytes), result(bytes);
    std::mt19937 rng(347);
    std::generate(data.begin(),data.end(),[&]{ return static_cast<unsigned char>(rng()); });
    unsigned char *pinned{},*gpu{};
    cudaStream_t stream{};
    cudaEvent_t done[2]{};
    CHECK(cudaMallocHost(&pinned,2*burst));
    CHECK(cudaMalloc(&gpu,bytes));
    CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    for(auto& e:done) CHECK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
    std::array<int,4> order{0,1,2,3};
    std::puts("trial,streaming_store,query,ms,gbps");
    for(int trial=-1;trial<11;++trial) {
        std::shuffle(order.begin(),order.end(),rng);
        for(int mode:order) {
            CHECK(cudaMemsetAsync(gpu,0,bytes,stream));
            CHECK(cudaStreamSynchronize(stream));
            const auto start=Clock::now();
            for(size_t i=0;i<32;++i) {
                auto* dst=pinned+(i%2)*burst;
                const auto* src=data.data()+i*burst;
                CHECK(cudaEventSynchronize(done[i%2]));
                if(mode & 1) {
                    for(size_t j=0;j<burst;j+=64)
                        for(int k=0;k<64;k+=16)
                            _mm_stream_si128(reinterpret_cast<__m128i*>(dst+j+k),
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src+j+k)));
                    _mm_sfence();
                } else {
                    for(size_t j=0;j<8;++j) std::memcpy(dst+j*stride,src+j*stride,stride);
                }
                CHECK(cudaMemcpyAsync(gpu+i*burst,dst,burst,cudaMemcpyHostToDevice,stream));
                CHECK(cudaEventRecord(done[i%2],stream));
                if(mode & 2) {
                    const auto status=cudaStreamQuery(stream);
                    if(status!=cudaErrorNotReady) CHECK(status);
                }
            }
            CHECK(cudaStreamSynchronize(stream));
            const double seconds=std::chrono::duration<double>(Clock::now()-start).count();
            CHECK(cudaMemcpy(result.data(),gpu,bytes,cudaMemcpyDeviceToHost));
            if(result!=data) return 2;
            if(trial>=0) std::printf("%d,%d,%d,%.4f,%.4f\n",trial,mode&1,mode>>1,seconds*1e3,bytes*1e-9/seconds);
        }
    }
    for(auto e:done) CHECK(cudaEventDestroy(e));
    CHECK(cudaStreamDestroy(stream));
    CHECK(cudaFreeHost(pinned));
    CHECK(cudaFree(gpu));
}
