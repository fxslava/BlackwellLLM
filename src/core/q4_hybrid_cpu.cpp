#include "q4_hybrid_cpu.h"
#include "q4_cpu_detail.h"
#include "q4_integer.h"
#include <cstdlib>
#include <string_view>
#include "kernels/q4_wide.h"
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <thread>
#include <vector>
#include <immintrin.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace blackwell::qwen4::cpu {
namespace {

// On the single-processor-group test host, spread workers over cores
// before using SMT siblings. Keep the process mask and owner unchanged.
std::vector<DWORD_PTR> worker_masks(size_t count) {
    DWORD_PTR process{}, system{};
    DWORD bytes{};
    if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system) ||
        GetLogicalProcessorInformation(nullptr, &bytes) || GetLastError() != ERROR_INSUFFICIENT_BUFFER)
        throw std::runtime_error("Cannot query CPU affinity");
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> info(bytes / sizeof(info[0]));
    if (!GetLogicalProcessorInformation(info.data(), &bytes))
        throw std::runtime_error("Cannot query CPU topology");
    std::vector<DWORD_PTR> masks;
    auto take = [&](DWORD_PTR choices) {
        const auto bit = choices & (DWORD_PTR{0} - choices);
        masks.push_back(bit);
        process &= ~bit;
    };
    for (const auto& core : info)
        if (core.Relationship == RelationProcessorCore && (process & core.ProcessorMask))
            take(process & core.ProcessorMask);
    while (process) take(process);
    if (masks.size() < count) throw std::invalid_argument("Not enough CPUs for hybrid affinity");
    return masks;
}

} // namespace

#pragma warning(push)
#pragma warning(disable:4324) // isolate worker-owned cache lines
struct HybridTeam::Impl {
    using Clock = std::chrono::steady_clock;
    static constexpr size_t width = 2048, limit = 4;
    struct Row {
        const uint8_t* record;
        detail::Scratch scratch;
        Result result;
    };
    struct alignas(64) Lane {
        Clock::time_point begin, end;
        std::exception_ptr error;
    };

    const size_t count;
    std::vector<Lane> lanes;
    std::vector<std::thread> threads;
    std::array<Row, limit> rows;
    std::barrier<> phase;
    alignas(64) std::atomic<size_t> generation{0};
    alignas(64) std::atomic<size_t> remaining{0};
    std::atomic<bool> failed{false};
    const float* input{};
    float* output{};
    size_t n{};
    bool pending = false;
#ifdef BLACKWELL_QSA_RESEARCH
    char label[48]{};
#endif

    explicit Impl(size_t workers, bool affinity)
        : count(workers), lanes(count), phase(static_cast<std::ptrdiff_t>(count)) {
        auto masks = affinity ? worker_masks(count) : std::vector<DWORD_PTR>{};
        threads.reserve(count);
        try {
            for (size_t i = 0; i < count; ++i) {
                threads.emplace_back([this, i] { run(i); });
                if (affinity && !SetThreadAffinityMask(threads.back().native_handle(), masks[i]))
                    throw std::runtime_error("Could not pin hybrid worker");
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~Impl() { shutdown(); }

    void shutdown() {
        drain();
        generation.store(SIZE_MAX, std::memory_order_release);
        generation.notify_all();
        for (auto& t : threads) t.join();
    }

    void drain() const noexcept {
        auto left = remaining.load(std::memory_order_acquire);
        while (left) {
            remaining.wait(left, std::memory_order_relaxed);
            left = remaining.load(std::memory_order_acquire);
        }
    }

    // When workers outnumber rows, split each projection into consecutive
    // output bands. With fewer workers, each worker owns whole experts.
    // Always visit every barrier, including after a numerical exception.
    void compute(size_t id) noexcept {
        auto attempt = [&](auto work) {
            if (failed.load(std::memory_order_relaxed)) return;
            try {
                work();
            } catch (...) {
                lanes[id].error = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
            }
        };
        auto prepare = [&](bool down) {
            for (size_t r = id; r < n; r += count) {
                auto& row = rows[r];
                if (down) detail::prepare_down(row.scratch, row.result, Isa::native);
                else detail::prepare(row.scratch, {row.record, Nvfp4Record::raw},
                                     {input, width}, true, false, Isa::native);
            }
        };
        auto project = [&](bool down) {
            for (size_t r = id % n; r < n; r += count) {
                auto& row = rows[r];
                const size_t rank = id / n, workers = n >= count ? 1 : 1 + (count - 1 - r) / n;
                if (!down) {
                    detail::gate_up(row.scratch, row.result, rank, workers, Isa::native);
                } else {
                    detail::down(row.scratch, row.result, rank, workers, Isa::native);
                    const auto first = width * rank / workers, last = width * (rank + 1) / workers;
                    std::copy_n(row.result.down.data() + first, last - first, output + r * width + first);
                }
            }
        };

        attempt([&] { prepare(false); });
        phase.arrive_and_wait();
        attempt([&] { project(false); });
        phase.arrive_and_wait();
        attempt([&] { prepare(true); });
        phase.arrive_and_wait();
        attempt([&] { project(true); });
    }

    void run(size_t id) noexcept {
        // RN-even with gradual underflow on these private threads.
        _mm_setcsr((_mm_getcsr() & ~(_MM_ROUND_MASK | _MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK))
                   | _MM_ROUND_NEAREST);
        size_t seen = 0;
        Lane& lane = lanes[id];
        for (;;) {
            generation.wait(seen, std::memory_order_acquire);
            seen = generation.load(std::memory_order_acquire);
            if (seen == SIZE_MAX) break;
            lane.error = nullptr;
            lane.begin = Clock::now();
            {
                QSA_RANGE(label);
                compute(id);
            }
            lane.end = Clock::now();
            if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) remaining.notify_all();
        }
    }
};

#pragma warning(pop)

HybridTeam::HybridTeam(size_t workers, bool affinity) {
    if (!workers || workers > 64) throw std::invalid_argument("Invalid hybrid worker count");
    if (const auto* mode = std::getenv("BW161_INTEGER"); mode && *mode) {
        static_assert(Nvfp4Record::raw == 1769496);
        if (std::string_view(mode) == "packed")
            throw std::invalid_argument("Offline packing requires an immutable bounded record set");
        const auto* spin = std::getenv("BW161_SPIN");
        if (spin && *spin && std::string_view(spin) != "1" && std::string_view(spin) != "0")
            throw std::invalid_argument("BW161_SPIN expects 0 or 1");
        integer_ = std::make_unique<IntegerTeam>(workers, affinity, spin && *spin == '1', mode);
        return;
    }
    if (resolve(Isa::native) != Isa::native)
        throw std::runtime_error("Hybrid experts require native AVX-512F/DQ support");
    impl_ = std::make_unique<Impl>(workers, affinity);
}

HybridTeam::~HybridTeam() = default;

void HybridTeam::dispatch(std::span<const uint8_t* const> records,
                          const float* input, float* output, int layer) {
    if (integer_) {
        if (records.size() > Impl::limit) throw std::invalid_argument("Too many hybrid records");
        return integer_->dispatch(records, input, output, layer);
    }
    auto& p = *impl_;
    if (p.pending) throw std::logic_error("Previous hybrid batch was not consumed");
    if (!input || !output || !records.data() || records.empty() || records.size() > Impl::limit ||
        layer < 0 || layer >= 40 ||
        reinterpret_cast<uintptr_t>(input) % alignof(float) ||
        reinterpret_cast<uintptr_t>(output) % alignof(float))
        throw std::invalid_argument("Invalid hybrid batch");
    auto destination = std::span(output, records.size() * Impl::width);
    if (overlaps(std::span(input, Impl::width), destination))
        throw std::invalid_argument("Aliased hybrid input and output");
    for (size_t i = 0; i < records.size(); ++i) {
        if (!records[i] || overlaps(std::span(records[i], Nvfp4Record::raw), destination))
            throw std::invalid_argument("Invalid hybrid weight source");
        p.rows[i].record = records[i];
    }
#ifdef BLACKWELL_QSA_RESEARCH
    std::snprintf(p.label, sizeof(p.label), "wave16.expert.%d", layer);
#endif
    p.n = records.size();
    p.input = input;
    p.output = output;
    p.pending = true;
    p.failed.store(false, std::memory_order_relaxed);
    p.remaining.store(p.count, std::memory_order_relaxed);
    p.generation.fetch_add(1, std::memory_order_release);
    p.generation.notify_all();
}

bool HybridTeam::ready() const noexcept {
    if (integer_) return integer_->ready();
    return impl_->remaining.load(std::memory_order_acquire) == 0;
}

double HybridTeam::wait() {
    if (integer_) return integer_->wait();
    auto& p = *impl_;
    if (!p.pending) throw std::logic_error("No outstanding hybrid batch");
    p.drain();
    p.pending = false;
    auto first = p.lanes[0].begin, last = p.lanes[0].end;
    for (const auto& lane : p.lanes) {
        if (lane.error) std::rethrow_exception(lane.error);
        first = (std::min)(first, lane.begin);
        last = (std::max)(last, lane.end);
    }
    return std::chrono::duration<double, std::micro>(last - first).count();
}

} // namespace blackwell::qwen4::cpu
