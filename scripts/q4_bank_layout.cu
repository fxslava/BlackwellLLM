// Synthetic SM120 expert staging benchmark. No checkpoint is loaded.
// Each sample transfers one complete layer, with exactly 256 logical records.
// The result copy, byte check and destination poison are outside wall time.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Byte = unsigned char;
constexpr size_t stride = 1769504, experts = 256, bytes = stride * experts;
static_assert(bytes % 4096 == 0);

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}

void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

struct Plan {
    const char* name;
    int depth;
    bool scattered;
    bool registered;
};

constexpr Plan plans[]{
    {"dynamic2", 2, true, false},
    {"dynamic3", 3, true, false},
    {"contiguous2", 2, false, false},
    {"contiguous3", 3, false, false},
    {"pageable", 0, false, false},
    {"registered", 0, false, true},
};
}

int main() {
    check(cudaSetDevice(0));
    cudaStream_t stream{};
    cudaEvent_t ready[3]{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (auto& ev : ready) check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    Byte* gpu{};
    check(cudaMalloc(&gpu, bytes));

    // Hold both synthetic layouts solely for interleaved comparison.
    // Shuffle physical locations while preserving logical record order.
    std::array<std::unique_ptr<Byte[]>, experts> records;
    std::mt19937 rng(823);
    for (auto& rec : records) rec = std::make_unique_for_overwrite<Byte[]>(stride);
    std::shuffle(records.begin(), records.end(), rng);
    for (auto& rec : records)
        for (size_t j=0; j<stride; j+=4) {
            const unsigned v = rng();
            std::memcpy(rec.get()+j, &v, 4);
        }
    std::vector<Byte> output(bytes);
    auto* layout = static_cast<Byte*>(_aligned_malloc(bytes, 4096));
    if (!layout) return 1;
    const auto init = Clock::now();
    for (size_t i=0; i<experts; ++i)
        std::memcpy(layout+i*stride, records[i].get(), stride);
    const double prepack = elapsed(init);
    std::puts("trial,mode,experts,bursts,pinned_bytes,h2d_bytes,prepack_once_ms,setup_ms,pack_ms,submit_ms,wait_ms,wall_ms,teardown_ms,GBps");
    struct Case { Plan plan; int size; };
    std::vector<Case> cases;
    for (const auto& plan : plans)
        for (int size : {4,8,16,32,64,256}) cases.push_back({plan,size});

    for (int trial=-1; trial<5; ++trial) {
        std::shuffle(cases.begin(), cases.end(), rng);
        for (const auto& [p,n] : cases) {
            const size_t burst = n*stride;
            const size_t count = bytes/burst;
            const size_t depth = std::min<size_t>(p.depth,count);
            const size_t pinned = p.registered ? bytes : burst*depth;
            Byte* ring{};
            check(cudaMemsetAsync(gpu,trial+17,bytes,stream));
            check(cudaStreamSynchronize(stream));
            const auto create = Clock::now();
            if (depth) check(cudaMallocHost(&ring,pinned));
            if (p.registered) check(cudaHostRegister(layout,bytes,cudaHostRegisterDefault));
            const double setup = elapsed(create);

            double pack=0, submit=0, wait=0;
            const auto begin = Clock::now();
            for (size_t i=0; i<count; ++i) {
                const auto offset = i*burst;
                const Byte* source = layout+offset;
                const size_t slot = depth ? i%depth : 0;
                if (depth) {
                    const auto fence = Clock::now();
                    check(cudaEventSynchronize(ready[slot]));
                    wait += elapsed(fence);
                    auto* dst = ring+slot*burst;
                    const auto copy = Clock::now();
                    if (p.scattered) {
                        for (int j=0; j<n; ++j)
                            std::memcpy(dst+j*stride,records[i*n+j].get(),stride);
                    } else {
                        std::memcpy(dst,source,burst);
                    }
                    pack += elapsed(copy);
                    source = dst;
                }
                const auto api = Clock::now();
                check(cudaMemcpyAsync(gpu+offset,source,burst,cudaMemcpyHostToDevice,stream));
                if (depth) check(cudaEventRecord(ready[slot],stream));
                submit += elapsed(api);
            }
            const auto drain = Clock::now();
            check(cudaStreamSynchronize(stream));
            wait += elapsed(drain);
            const double wall = elapsed(begin);
            const auto release = Clock::now();
            if (depth) check(cudaFreeHost(ring));
            if (p.registered) check(cudaHostUnregister(layout));
            const double teardown = elapsed(release);
            check(cudaMemcpy(output.data(),gpu,bytes,cudaMemcpyDeviceToHost));
            if (std::memcmp(output.data(),layout,bytes) != 0) return 2;
            if (trial>=0) std::printf("%d,%s,%d,%zu,%zu,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                trial,p.name,n,count,pinned,bytes,p.scattered?0:prepack,setup,
                pack,submit,wait,wall,teardown,bytes*1.e-6/wall);
            std::fflush(stdout);
        }
    }
    _aligned_free(layout);
    for (auto ev : ready) check(cudaEventDestroy(ev));
    check(cudaStreamDestroy(stream));
    check(cudaFree(gpu));
}
