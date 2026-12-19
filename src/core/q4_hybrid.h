#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "operation_cancelled.h"
#include "q4_cpu.h"
#include "q4_schedule.h"
#include "q4_transport.h"
#include <algorithm>
#include <vector>

namespace blackwell::qwen4 {

struct HybridRow {
    HybridPlan plan{};
    unsigned hot_mask = 0;
    double lookup_us = 0, assignment_us = 0, dispatch_us = 0, input_wait_us = 0;
    double gpu_issue_us = 0, cpu_wait_us = 0, status_us = 0, return_issue_us = 0;
    double cpu_span_us = 0, cpu_work_us = 0, prepare_us = 0;
    bool cpu_late = false, gpu_late = false;
};

// One owner, one row at a time. Nothing below is a second residency map.
struct HybridStats {
    size_t teams = 0, peak_busy = 0, submitted = 0, completed = 0, failed_rows = 0;
};

class HybridRuntime {
    using Clock = std::chrono::steady_clock;
    static double elapsed(Clock::time_point start, Clock::time_point end = Clock::now()) {
        return std::chrono::duration<double,std::micro>(end-start).count();
    }
    static constexpr size_t width = 2048;
    HybridConfig config_;
    HybridTransport io_;
    std::vector<std::unique_ptr<cpu::Team>> teams_;
    HybridRow row_;
    HybridStats stats_;
    bool running_ = false;

public:
    explicit HybridRuntime(HybridConfig config) : config_(config) {
        const std::array<int,8> ids{0,1,2,3,4,5,6,7};
        (void)schedule(config,ids,0,0,config.teams); // validate before thread allocation
        if (cpu::resolve(cpu::Isa::ordered) != cpu::Isa::ordered)
            throw std::runtime_error("Hybrid decoder requires AVX-512F/DQ");
        stats_.teams = config.teams;
        for (size_t i = 0; i < config.teams; ++i)
            teams_.push_back(std::make_unique<cpu::Team>(config.threads));
    }
    HybridStats stats() const { return stats_; }
    bool enabled() const { return config_.mode != HybridMode::gpu; }
    void set_mode(HybridMode mode) {
        if (running_) throw std::logic_error("Active Q4 hybrid row");
        if (mode < HybridMode::gpu || mode > HybridMode::dynamic)
            throw std::invalid_argument("Invalid Q4 expert mode");
        config_.mode = mode;
    }
    const HybridRow& last() const { return row_; }
    size_t pinned_bytes() const { return io_.pinned_bytes(); }
    void drain() { io_.drain(); }

    template<class Prepare, class GPU, class Status>
    std::array<size_t,8> run(moe::ExpertCache& cache, cudaStream_t stream, size_t layer,
            std::span<const int> ids, const float* x, float* down, Prepare&& prepare,
            GPU&& gpu, Status&& status, std::stop_token stop, bool native) {
        if (running_ || !x || !down || ids.size()!=8) throw std::logic_error("Invalid hybrid row");
        running_ = true;
        struct Guard { bool& active; ~Guard() { active = false; } } guard{running_};
        const auto check = [&] {
            if (stop.stop_requested()) throw OperationCancelled("Cancelled hybrid row");
        };
        check();
        HybridRow row{};
        auto start = Clock::now();
        for (size_t i=0; i<8; ++i)
            if (cache.on_device(layer,ids[i])) row.hot_mask |= 1u << i;
        const auto free = cache.free_slots();
        row.lookup_us = elapsed(start);
        start = Clock::now();
        // This session owns the teams exclusively and joins every previous row.
        row.plan = schedule(config_,ids,row.hot_mask,free,teams_.size());
        const auto count = row.plan.cpu;
        const auto lanes = (std::min)(count,teams_.size());
        std::array<int,8> demand{};
        std::array<size_t,8> offsets{};
        std::array<moe::HostLease,8> records;
        size_t n = 0;
        for (bool hot : {true,false}) {
            for (size_t i=0; i<8; ++i)
                if (bool(row.hot_mask & (1u<<i)) == hot && !(row.plan.cpu_mask & (1u<<i))) {
                    offsets[i] = n;
                    demand[n++] = ids[i];
                }
        }
        size_t c = 0;
        for (size_t i=0; i<8; ++i)
            if (row.plan.cpu_mask & (1u<<i)) {
                offsets[i] = n+c;
                records[c++] = cache.lease_host(layer,ids[i]);
            }
        row.assignment_us = elapsed(start);
        std::array<std::future<void>,8> pending;
        std::array<cpu::BatchTiming,8> times{};
        try {
            if (count) io_.download(x);
            prepare();
            if (count) {
                start = Clock::now();
                const auto input = io_.input();
                row.input_wait_us = elapsed(start);
                start = Clock::now();
                for (size_t i=0; i<lanes; ++i) {
                    const size_t first = count*i/lanes, length = count*(i+1)/lanes-first;
                    pending[i] = teams_[i]->submit_batch(std::span(records).subspan(first,length),
                        input,io_.output().subspan(first*width,length*width),
                        native ? cpu::Isa::native : cpu::Isa::ordered,stop,&times[i]);
                    ++stats_.submitted;
                    stats_.peak_busy = (std::max)(stats_.peak_busy, i+1);
                }
                row.dispatch_us = elapsed(start);
            }
            if (n) {
                start = Clock::now();
                cache.migrate(layer,std::span(demand).first(n),stream,
                    [&](size_t i,const uint8_t* src) { gpu(i,demand[i],src,down+i*width); },stop);
                row.gpu_issue_us = elapsed(start);
            }
            if (count) {
                start = Clock::now();
                // Late flags are observed stalls, not estimates of GPU completion timestamps.
                auto ready = [&] {
                    const auto rc = cudaStreamQuery(stream);
                    if (rc == cudaErrorNotReady) return false;
                    CUDA_CHECK_THROW(rc);
                    return true;
                };
                if (n && ready())
                    for (size_t i=0; i<lanes; ++i)
                        row.cpu_late |= pending[i].wait_for(std::chrono::seconds(0)) != std::future_status::ready;
                for (size_t i=0; i<lanes; ++i) { pending[i].get(); ++stats_.completed; }
                row.cpu_wait_us = elapsed(start);
                row.gpu_late = n && !ready();
                check();
                start = Clock::now();
                io_.upload(down+n*width,count);
                row.return_issue_us = elapsed(start);
                auto first = times[0].started, last = times[0].finished;
                for (size_t i=0; i<lanes; ++i) {
                    first = (std::min)(first,times[i].started);
                    last = (std::max)(last,times[i].finished);
                    row.cpu_work_us += times[i].work_us;
                    row.prepare_us += times[i].prepare_us;
                }
                row.cpu_span_us = elapsed(first,last);
            }
            if (n) {
                start = Clock::now();
                status();
                row.status_us = elapsed(start);
            }
            check();
            for (size_t i=0; i<8; ++i)
                if (row.plan.cpu_mask & (1u<<i)) cache.touch_host(layer,ids[i]);
            row_ = row;
            return offsets;
        } catch (...) {
            // Do not hide a sibling failure behind a cooperative stop.
            auto error = std::current_exception();
            for (auto& f : pending) if (f.valid()) {
                try { f.get(); ++stats_.completed; }
                catch (const OperationCancelled&) {}
                catch (...) { error = std::current_exception(); }
            }
            ++stats_.failed_rows;
            const auto rc = cudaStreamSynchronize(stream);
            io_.drain();
            CUDA_CHECK_THROW(rc);
            std::rethrow_exception(error);
        }
    }
};

} // namespace blackwell::qwen4
#endif
