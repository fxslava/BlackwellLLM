#define NOMINMAX
#include <windows.h>
#include <intrin.h>
#include <pdh.h>
#include <algorithm>
#include <array>
#include <barrier>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

// Standalone Windows x64 probe. Compile at baseline ISA, issue SIMD only after checks.
using Clock = std::chrono::steady_clock;
using Leaf = std::array<int, 4>;
Leaf cpuid(unsigned n, unsigned sub = 0) {
    Leaf v{};
    __cpuidex(v.data(), n, sub);
    return v;
}

std::vector<DWORD_PTR> cores() {
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &bytes);
    std::vector<unsigned char> data(bytes);
    if (!GetLogicalProcessorInformationEx(RelationAll,
        reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(data.data()), &bytes)) std::abort();
    std::vector<DWORD_PTR> result;
    for (DWORD i = 0; i < bytes;) {
        const auto p = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(&data[i]);
        if (p->Relationship == RelationProcessorCore) {
            const auto& c = p->Processor;
            if (c.GroupCount != 1 || c.GroupMask[0].Group != 0) std::abort();
            auto m = c.GroupMask[0].Mask;
            printf("core mask=%03llx efficiency=%u\n", m, c.EfficiencyClass);
            result.push_back(m & -m);
        } else if (p->Relationship == RelationCache) {
            const auto& c = p->Cache;
            printf("L%u type=%u size=%uKiB line=%u mask=%03llx\n",
                c.Level, c.Type, c.CacheSize/1024, c.LineSize, c.GroupMask.Mask);
        }
        i += p->Size;
    }
    return result;
}

void bind(DWORD_PTR mask) {
    if (!SetThreadAffinityMask(GetCurrentThread(), mask)) std::abort();
}

__declspec(noinline) float stream(const float* p, size_t count) {
    auto x = _mm256_setzero_ps(), y = x, z = x, w = x;
    for (size_t i = 0; i < count; i += 32) {
        x = _mm256_add_ps(x, _mm256_loadu_ps(p+i));
        y = _mm256_add_ps(y, _mm256_loadu_ps(p+i+8));
        z = _mm256_add_ps(z, _mm256_loadu_ps(p+i+16));
        w = _mm256_add_ps(w, _mm256_loadu_ps(p+i+24));
    }
    alignas(32) float v[8];
    _mm256_store_ps(v, _mm256_add_ps(_mm256_add_ps(x,y),_mm256_add_ps(z,w)));
    float sum = 0;
    for (float a : v) sum += a;
    return sum;
}

void bandwidth(const std::vector<DWORD_PTR>& masks, int n) {
    constexpr size_t total = 96ull * 1024 * 1024; // floats
    size_t count = (total / n) & ~size_t(31);
    std::vector<float> memory(count * n, 0.125f);
    std::vector<float> sums(n);
    std::array<double, 9> gbps;
    std::barrier sync(n+1);
    std::vector<std::jthread> workers;
    for (int i = 0; i < n; ++i) {
        workers.emplace_back([&,i]{
            bind(masks[i]);
            float sum = 0;
            for (size_t j=0; j<gbps.size(); ++j) {
                sync.arrive_and_wait();
                sum += stream(memory.data() + count*i, count);
                sync.arrive_and_wait();
            }
            sums[i] = sum;
        });
    }
    for (auto& sample : gbps) {
        auto start = Clock::now();
        sync.arrive_and_wait();
        sync.arrive_and_wait();
        sample = memory.size()*sizeof(float)*1.e-9 / std::chrono::duration<double>(Clock::now()-start).count();
    }
    workers.clear();
    std::sort(gbps.begin(), gbps.end());
    printf("workers=%d read GB/s min=%.2f median=%.2f max=%.2f check=%f\n", n,
        gbps.front(), gbps[gbps.size()/2], gbps.back(), sums.front());
}

template<bool Wide>
__declspec(noinline) void burn(std::atomic<bool>& done, float* output) {
    using Vec = std::conditional_t<Wide,__m512,__m256>;
    auto fill = [](float x) {
        if constexpr (Wide) return _mm512_set1_ps(x);
        else return _mm256_set1_ps(x);
    };
    Vec a[8];
    for (int i = 0; i < 8; ++i) a[i] = fill(float(i));
    while (!done.load(std::memory_order_relaxed)) {
        for (int j = 0; j < 65536; ++j) {
            for (auto& v : a) {
                if constexpr (Wide) v = _mm512_fmadd_ps(v, fill(-1.0f), fill(1.f));
                else v = _mm256_fmadd_ps(v, fill(-1.0f), fill(1.f));
            }
        }
    }
    memcpy(output, a, sizeof(a));
}

template<bool Wide>
void frequency(const std::vector<DWORD_PTR>& masks, int n) {
    std::vector<std::array<float,128>> results(n);
    std::atomic<bool> done = false;
    std::vector<std::jthread> workers;
    PDH_HQUERY query{};
    PDH_HCOUNTER counter{};
    if (PdhOpenQueryW(nullptr, 0, &query) ||
        PdhAddEnglishCounterW(query, L"\\Processor Information(0,0)\\% Processor Performance", 0, &counter)) {
        puts("PDH unavailable");
        if (query) PdhCloseQuery(query);
        return;
    }
    for (int i = 0; i < n; ++i) workers.emplace_back([&,i]{
        bind(masks[i]);
        burn<Wide>(done, results[i].data());
    });
    PdhCollectQueryData(query);
    printf("FMA%d workers=%d CPU0 %% Processor Performance", Wide?512:256, n);
    for (int j=0; j<5; ++j) {
        Sleep(1000);
        PDH_FMT_COUNTERVALUE v{};
        if (!PdhCollectQueryData(query) &&
            !PdhGetFormattedCounterValue(counter, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, nullptr, &v))
            printf(" %.1f", v.doubleValue);
        else printf(" unavailable");
    }
    done = true;
    workers.clear();
    PdhCloseQuery(query);
    printf(" check=%.2f\n", results.front()[64 - 1]);
}

int main() {
    char name[49]{};
    for (int i=0; i<3; ++i) {
        auto b = cpuid(0x80000002 + i);
        memcpy(name + 16*i, b.data(), 16);
    }
    printf("%s MSVC=%d\n", name, _MSC_FULL_VER);
    auto f = cpuid(1), g = cpuid(7), h = g[0] >= 1 ? cpuid(7,1) : Leaf{};
    auto bit = [](unsigned n, unsigned i) {return (n >> i) & 1;};
    auto x = bit(f[2],27) ? _xgetbv(0) : 0ull;
    printf("signature=%08x XSAVE=%d OSXSAVE=%d XCR0=%llx AVX=%d F16C=%d FMA=%d AVX2=%d\n",
        f[0], bit(f[2],26), bit(f[2],27), x, bit(f[2],28), bit(f[2],29), bit(f[2],12), bit(g[1],5));
    printf("7.0=%08x %08x %08x %08x 7.1.EAX=%08x\n",g[0],g[1],g[2],g[3],h[0]);
    printf("AVX512 F=%d DQ=%d CD=%d BW=%d VL=%d VBMI=%d VBMI2=%d VNNI=%d BF16=%d FP16=%d AVX-VNNI=%d AMX_TILE=%d\n",
        bit(g[1],16), bit(g[1],17), bit(g[1],28), bit(g[1],30), bit(g[1],31), bit(g[2],1),
        bit(g[2],6), bit(g[2],11), bit(h[0],5), bit(g[3],23), bit(h[0],4), bit(g[3],24));
    auto masks = cores();
    if (!(bit(f[2],28) && bit(f[2],12) && bit(g[1],5) && (x & 6) == 6)) return 0;
    for (int n : {1,2,4,5,6}) if (n <= masks.size()) bandwidth(masks,n);
    for (int n : {1,5}) if (n <= masks.size() && masks.front() == 1) {
        frequency<false>(masks,n);
        if (bit(g[1],16) && (x & 0xe6) == 0xe6) frequency<true>(masks,n);
    }
}
