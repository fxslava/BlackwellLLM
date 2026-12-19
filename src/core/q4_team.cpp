#include "operation_cancelled.h"
#include "q4_cpu_detail.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <thread>
#include <type_traits>
#include <variant>
#include <vector>

namespace blackwell::qwen4::cpu {

struct Team::Impl {
    using Clock = std::chrono::steady_clock;
    struct Job {
        std::array<moe::HostLease, moe::ExpertCache::kBatch> records;
        size_t rows;
        std::span<const float> input;
        std::span<float> output;
        Isa isa;
        std::stop_token stop;
        BatchTiming* timing;
        std::variant<std::promise<Result>, std::promise<void>> done;
        std::atomic<bool> failed{false};
        std::exception_ptr error;

        template<class T>
        Job(size_t n, std::span<const float> x, std::span<float> y, Isa mode,
            std::stop_token token, BatchTiming* times, std::promise<T>&& completion)
            : rows(n), input(x), output(y), isa(mode), stop(std::move(token)),
              timing(times), done(std::move(completion)) {}

        // Even a failing worker participates in every barrier. Only the first
        // failure is kept and its exception is read after the final barrier.
        template<class F>
        void attempt(F&& f) noexcept {
            if (failed.load(std::memory_order_relaxed)) return;
            try {
                if (stop.stop_requested()) throw OperationCancelled("CPU expert cancelled");
                f();
            } catch (...) {
                if (!failed.exchange(true, std::memory_order_relaxed))
                    error = std::current_exception();
            }
        }
    };

    const size_t count;
    std::barrier<> phase;
    std::mutex mutex;
    std::condition_variable wake;
    bool closing = false;
    size_t generation = 0;
    std::optional<Job> job;
    std::array<float, 2048> copied_input;
    detail::Scratch scratch;
    Result result;
    std::vector<std::thread> threads;

    explicit Impl(size_t n) : count(n), phase(static_cast<std::ptrdiff_t>(n)) {
        threads.reserve(n);
        try {
            for (size_t i = 0; i < n; ++i)
                threads.emplace_back([this, i] { run(i); });
        } catch (...) {
            shutdown(); // no job published, so no worker can be inside phase
            throw;
        }
    }

    ~Impl() { shutdown(); }

    template<class T>
    std::future<T> submit(std::span<moe::HostLease> records, std::span<const float> x,
                          std::span<float> output, Isa isa, std::stop_token stop, BatchTiming* timing) {
        if (x.size() != copied_input.size() || !x.data() || records.empty() ||
            records.size() > moe::ExpertCache::kBatch || !records.data())
            throw std::invalid_argument("Invalid CPU job");
        for (auto& record : records) (void)record.bytes();
        std::unique_lock lock(mutex);
        if (closing || job) throw std::logic_error("CPU team unavailable");
        std::promise<T> done;
        auto future = done.get_future();
        if (output.empty()) {
            std::copy(x.begin(), x.end(), copied_input.begin());
            x = copied_input;
        }
        auto& j = job.emplace(records.size(), x, output, isa, std::move(stop), timing, std::move(done));
        std::move(records.begin(), records.end(), j.records.begin());
        ++generation;
        lock.unlock();
        wake.notify_all();
        return future;
    }

    void shutdown() {
        {
            std::lock_guard lock(mutex);
            closing = true;
        }
        wake.notify_all();
        for (auto& t : threads) t.join();
    }

    void run(size_t worker) {
        size_t seen = 0;
        for (;;) {
            std::unique_lock lock(mutex);
            wake.wait(lock, [&] { return closing || generation != seen; });
            if (generation == seen) return; // closing, all accepted work drained
            seen = generation;
            Job& j = *job;
            const size_t rows = j.rows; // peers cannot touch j after the last barrier
            lock.unlock();

            if (worker == 0 && j.timing) {
                *j.timing = {};
                j.timing->started = Clock::now();
            }
            for (size_t r = 0; r < rows; ++r) {
                if (worker == 0) j.attempt([&] {
                    const auto begin = j.timing ? Clock::now() : Clock::time_point{};
                    detail::prepare(scratch, j.records[r].bytes(), j.input, true, r != 0, j.isa);
                    if (j.timing) j.timing->prepare_us +=
                        std::chrono::duration<double, std::micro>(Clock::now()-begin).count();
                });
                phase.arrive_and_wait();
                j.attempt([&] { detail::gate_up(scratch, result, worker, count, j.isa); });
                phase.arrive_and_wait();
                if (worker == 0)
                    j.attempt([&] { detail::prepare_down(scratch, result, j.isa); });
                phase.arrive_and_wait();
                j.attempt([&] { detail::down(scratch, result, worker, count, j.isa); });
                phase.arrive_and_wait();
                if (worker == 0) j.attempt([&] {
                    if (!j.output.empty())
                        std::copy(result.down.begin(), result.down.end(), j.output.data()+r*result.down.size());
                    j.records[r].record_completion();
                });
            }

            if (worker == 0) {
                lock.lock();
                if (j.timing) {
                    j.timing->finished = Clock::now();
                    j.timing->work_us = std::chrono::duration<double, std::micro>(
                        j.timing->finished-j.timing->started).count();
                }
                auto done = std::move(j.done);
                auto error = std::move(j.error);
                scratch.record = {};
                job.reset(); // no more readers before publishing completion
                std::visit([&](auto& completion) {
                    if (error) completion.set_exception(error);
                    else if constexpr (std::is_same_v<decltype(completion), std::promise<void>&>)
                        completion.set_value();
                    else completion.set_value(std::move(result));
                }, done);
            }
        }
    }
};

Team::Team(size_t workers) {
    if (!workers || workers > 64) throw std::invalid_argument("Invalid CPU team size");
    impl_ = std::make_unique<Impl>(workers);
}

Team::~Team() = default;

size_t Team::workspace_bytes() noexcept { return sizeof(Impl); }

bool Team::available() const {
    std::lock_guard lock(impl_->mutex);
    return !impl_->closing && !impl_->job;
}

std::future<Result> Team::submit(moe::HostLease record, std::span<const float> x,
                                 Isa isa, std::stop_token stop) {
    return impl_->submit<Result>({&record,1}, x, {}, isa, std::move(stop), nullptr);
}

std::future<void> Team::submit_batch(std::span<moe::HostLease> records, std::span<const float> input,
                                     std::span<float> output, Isa isa, std::stop_token stop,
                                     BatchTiming* timing) {
    if (!output.data() || output.size() != records.size()*2048 || overlaps(input, output))
        throw std::invalid_argument("Invalid CPU batch output");
    return impl_->submit<void>(records, input, output, isa, std::move(stop), timing);
}

} // namespace blackwell::qwen4::cpu
