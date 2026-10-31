#pragma once
// ============================================================================
// RESEARCH INSTRUMENT (docs/PERF_QWEN35_HYBRID.md) -- not part of the engine's
// contract. Per-phase GPU attribution for one forward pass, built from CUDA
// event pairs on the default stream.
//
// Off unless BLACKWELL_PROFILE=1 is set in the environment, and when off every
// PROF_SCOPE is a branch on a cached bool: no events, no allocation, no sync.
//
// CONTRACTS
//  * Single-threaded, like everything else below the COM edge (see the doctrine
//    in CLAUDE.md). The sample vector has no lock.
//  * Regions must NOT overlap or nest. Both records go on the default stream, so
//    a nested region's span is also charged to its parent and the totals stop
//    adding up. Keep them flat and adjacent.
//  * No synchronization happens until report(): the ctor/dtor only enqueue an
//    event record, so the measured span is GPU time for everything launched
//    between them, and the host stays asynchronous. report() syncs once.
//  * Phase names are string literals with static storage duration (the sample
//    holds the pointer, not a copy).
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

namespace blackwell::prof {

class Profiler {
public:
    static Profiler& instance() {
        static Profiler p;
        return p;
    }

    static bool enabled() {
        static const bool on = [] {
            const char* v = std::getenv("BLACKWELL_PROFILE");
            return v != nullptr && std::strcmp(v, "0") != 0 && v[0] != '\0';
        }();
        return on;
    }

    // Returns the index of a fresh event pair, recording the opening event.
    size_t open(const char* name) {
        if (m_next == m_pool.size()) grow();
        const size_t slot = m_next++;
        cudaEventRecord(m_pool[slot].start);
        m_samples.push_back({name, slot});
        return slot;
    }

    void close(size_t slot) { cudaEventRecord(m_pool[slot].stop); }

    // Syncs once, then prints one row per phase name: total GPU ms, region count
    // and mean us. `label` names the window (e.g. "prefill"), `divisor` the token
    // count to normalize by (0 prints no per-token column).
    void report(const char* label, int divisor) {
        if (m_samples.empty()) return;
        cudaDeviceSynchronize();

        struct Agg { double ms = 0.0; long long n = 0; };
        std::unordered_map<std::string, Agg> by_name;
        double total = 0.0;
        for (const Sample& s : m_samples) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, m_pool[s.slot].start, m_pool[s.slot].stop) != cudaSuccess)
                continue;
            Agg& a = by_name[s.name];
            a.ms += ms;
            a.n += 1;
            total += ms;
        }

        std::vector<std::pair<std::string, Agg>> rows(by_name.begin(), by_name.end());
        std::sort(rows.begin(), rows.end(),
                  [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });

        std::printf("\n=== phase profile: %s (%zu regions, %.1f ms accounted", label,
                    m_samples.size(), total);
        if (divisor > 0) std::printf(", %d tokens", divisor);
        std::printf(") ===\n");
        std::printf("| %-26s | %10s | %6s | %9s | %10s |\n",
                    "phase", "total(ms)", "share", "launches", "mean(us)");
        std::printf("|----------------------------|------------|--------|-----------|------------|\n");
        for (const auto& r : rows) {
            std::printf("| %-26s | %10.1f | %5.1f%% | %9lld | %10.1f |\n",
                        r.first.c_str(), r.second.ms,
                        total > 0.0 ? 100.0 * r.second.ms / total : 0.0,
                        r.second.n, 1e3 * r.second.ms / (double)r.second.n);
        }
        if (divisor > 0)
            std::printf("| %-26s | %10.1f | %5s  | %9s | %10s |\n", "TOTAL per token",
                        total / divisor, "", "", "");
        std::printf("\n");
        std::fflush(stdout);
        reset();
    }

    void reset() {
        m_samples.clear();
        m_next = 0;
    }

private:
    struct Pair { cudaEvent_t start; cudaEvent_t stop; };
    struct Sample { const char* name; size_t slot; };

    Profiler() = default;
    ~Profiler() = default;
    Profiler(const Profiler&) = delete;
    Profiler& operator=(const Profiler&) = delete;

    void grow() {
        const size_t add = m_pool.empty() ? 8192 : m_pool.size();
        for (size_t i = 0; i < add; ++i) {
            Pair p{};
            if (cudaEventCreate(&p.start) != cudaSuccess) return;
            if (cudaEventCreate(&p.stop) != cudaSuccess) return;
            m_pool.push_back(p);
        }
    }

    std::vector<Pair> m_pool;
    std::vector<Sample> m_samples;
    size_t m_next = 0;
};

// RAII region. Constructing one when the profiler is off costs a bool test.
class Scope {
public:
    explicit Scope(const char* name) : m_on(Profiler::enabled()) {
        if (m_on) m_slot = Profiler::instance().open(name);
    }
    ~Scope() {
        if (m_on) Profiler::instance().close(m_slot);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    bool m_on;
    size_t m_slot = 0;
};

}  // namespace blackwell::prof

#define PROF_CAT2(a, b) a##b
#define PROF_CAT(a, b) PROF_CAT2(a, b)
// One flat, non-overlapping region for the rest of the enclosing scope.
#define PROF_SCOPE(name) ::blackwell::prof::Scope PROF_CAT(prof_scope_, __LINE__)(name)
