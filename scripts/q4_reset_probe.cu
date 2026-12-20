// Isolate reset and launch scheduling with eight fixed 37-row expert slots.
// The one-thread sentinels deliberately exclude math and routing. A static
// graph is an optimistic bound on submission, not a connected replay.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

__global__ void observe(const int* slot, const char* cleared, int* invalid) {
    if (*slot || *cleared) atomicExch(invalid, 1);
}

int main() {
    constexpr int m=37, h=2048, n=8, f=7;
    constexpr int scratch=3*65536*4 + m*15488;
    constexpr int full=1024*h*4 + scratch;
    constexpr int live=m*h*4 + scratch;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    char* down;
    int *flags, *invalid;
    check(cudaMalloc(&down,full));
    check(cudaMalloc(&flags,n*f*sizeof(int)));
    check(cudaMalloc(&invalid,sizeof(int)));
    check(cudaMemsetAsync(invalid,0,sizeof(int),stream));
    check(cudaMemsetAsync(down,1,full,stream));
    check(cudaMemsetAsync(flags,1,n*f*sizeof(int),stream));
    check(cudaStreamSynchronize(stream));

    auto launch = [&](int mode) {
        check(cudaMemsetAsync(flags,0,n*f*sizeof(int),stream));
        for (int i=0;i<n;++i) {
            const int bytes=mode&1 ? live : full;
            check(cudaMemsetAsync(down+full-bytes,0,bytes,stream));
            for (int j=0;j<f;++j) {
                auto* slot=flags+i*f+j;
                if (!(mode&2)) check(cudaMemsetAsync(slot,0,sizeof(int),stream));
                observe<<<1,1,0,stream>>>(slot,down+full-live,invalid);
                check(cudaGetLastError());
            }
        }
    };
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    launch(3);
    check(cudaStreamEndCapture(stream,&graph));
    check(cudaGraphInstantiate(&executable,graph,0));
    constexpr int batches=100;
    std::array<int,5> order={0,1,2,3,4};
    std::mt19937 rng(7);
    std::puts("trial,mode,us_per_batch");
    for (int trial=-2;trial<15;++trial) {
        std::shuffle(order.begin(),order.end(),rng);
        for (int mode:order) {
            using Clock=std::chrono::steady_clock;
            const auto start=Clock::now();
            for (int i=0;i<batches;++i) {
                if (mode==4) check(cudaGraphLaunch(executable,stream));
                else launch(mode);
                check(cudaStreamSynchronize(stream));
            }
            const auto elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            if (trial>=0) std::printf("%d,%d,%.3f\n",trial,mode,elapsed/batches);
        }
    }
    int failed=1;
    check(cudaMemcpy(&failed,invalid,sizeof(int),cudaMemcpyDeviceToHost));
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    check(cudaFree(down));
    check(cudaFree(flags));
    check(cudaFree(invalid));
    check(cudaStreamDestroy(stream));
    return failed;
}
