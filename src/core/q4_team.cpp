#include "q4_cpu_detail.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace blackwell::qwen4::cpu {

struct Team::Impl {
    struct Job {
        moe::HostLease record;
        std::array<float, 2048> input;
        Isa isa;
        std::stop_token stop;
        std::promise<Result> done;
        std::atomic<bool> failed{false};
        std::exception_ptr error;

        Job(moe::HostLease source, std::span<const float> x, Isa mode, std::stop_token token)
            : record(std::move(source)), isa(mode), stop(std::move(token)) {
            std::copy(x.begin(), x.end(), input.begin());
        }

        // Even a failing worker participates in every barrier. Only the first
        // failure is kept and its exception is read after the final barrier.
        template<class F>
        void attempt(F&& f) noexcept {
            if (failed.load(std::memory_order_relaxed)) return;
            try {
                if (stop.stop_requested()) throw std::runtime_error("CPU expert cancelled");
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
            lock.unlock();

            if (worker == 0)
                j.attempt([&] { detail::prepare(scratch, j.record.bytes(), j.input, true); });
            phase.arrive_and_wait();
            j.attempt([&] { detail::gate_up(scratch, result, worker, count, j.isa); });
            phase.arrive_and_wait();
            if (worker == 0)
                j.attempt([&] { detail::prepare_down(scratch, result); });
            phase.arrive_and_wait();
            j.attempt([&] { detail::down(scratch, result, worker, count, j.isa); });
            phase.arrive_and_wait();

            if (worker == 0) {
                lock.lock();
                j.attempt([&] { j.record.record_completion(); }); // checks late cancellation
                auto done = std::move(j.done);
                auto error = std::move(j.error);
                scratch.record = {};
                job.reset(); // no more readers before publishing completion
                if (error) done.set_exception(error);
                else done.set_value(std::move(result));
            }
        }
    }
};

Team::Team(size_t workers) {
    if (!workers || workers > 64) throw std::invalid_argument("Invalid CPU team size");
    impl_ = std::make_unique<Impl>(workers);
}

Team::~Team() = default;

bool Team::available() const {
    std::lock_guard lock(impl_->mutex);
    return !impl_->closing && !impl_->job;
}

std::future<Result> Team::submit(moe::HostLease record, std::span<const float> x,
                                 Isa isa, std::stop_token stop) {
    if (x.size() != 2048 || !x.data()) throw std::invalid_argument("Invalid CPU activation");
    (void)record.bytes(); // reject an empty or moved-from lease synchronously
    std::unique_lock lock(impl_->mutex);
    if (impl_->closing || impl_->job) throw std::logic_error("CPU team unavailable");
    auto& j = impl_->job.emplace(std::move(record), x, isa, std::move(stop));
    auto future = j.done.get_future();
    ++impl_->generation;
    lock.unlock();
    impl_->wake.notify_all();
    return future;
}

} // namespace blackwell::qwen4::cpu
