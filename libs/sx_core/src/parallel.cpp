#include "sx/core/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>

namespace sx {

namespace {

thread_local bool t_inside_parallel = false;

struct Job {
    std::size_t begin = 0;
    std::size_t end = 0;
    std::size_t grain = 1;
    std::size_t chunk_count = 0;
    const std::function<void(std::size_t, std::size_t)>* fn = nullptr;
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex mutex;
    std::condition_variable done_cv;
    std::size_t finished = 0; // Guarded by mutex
    std::exception_ptr error; // Guarded by mutex

    bool exhausted() const { return next.load(std::memory_order_relaxed) >= chunk_count; }

    void run() {
        const bool previous = t_inside_parallel;
        t_inside_parallel = true;
        for (;;) {
            const std::size_t c = next.fetch_add(1);
            if (c >= chunk_count) break;
            std::exception_ptr err;
            if (!failed.load()) {
                const std::size_t b = begin + c * grain;
                try {
                    (*fn)(b, std::min(end, b + grain));
                } catch (...) {
                    err = std::current_exception();
                    failed.store(true);
                }
            }
            const std::lock_guard lock(mutex);
            if (err && !error) error = err;
            if (++finished == chunk_count) done_cv.notify_all();
        }
        t_inside_parallel = previous;
    }
};

class Pool {
public:
    explicit Pool(std::size_t workers) {
        for (std::size_t i = 0; i < workers; ++i) {
            std::thread([this] { worker(); }).detach();
        }
    }

    void submit(const std::shared_ptr<Job>& job) {
        {
            const std::lock_guard lock(mutex_);
            jobs_.push_back(job);
        }
        cv_.notify_all();
    }

private:
    void worker() {
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [&] {
                    while (!jobs_.empty() && jobs_.front()->exhausted()) jobs_.pop_front();
                    return !jobs_.empty();
                });
                job = jobs_.front();
            }
            job->run();
        }
    }

    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> jobs_;
};

} // namespace

std::size_t parallel_thread_count() {
    static const std::size_t count = [] {
        if (const char* env = std::getenv("SEEDXEL_THREADS")) {
            const long v = std::strtol(env, nullptr, 10);
            if (v >= 1) return static_cast<std::size_t>(std::min(v, 256l));
        }
        return static_cast<std::size_t>(std::max(1u, std::thread::hardware_concurrency()));
    }();
    return count;
}

void parallel_for(std::size_t begin,
                  std::size_t end,
                  std::size_t grain,
                  const std::function<void(std::size_t, std::size_t)>& fn) {
    if (end <= begin) return;
    grain = std::max<std::size_t>(1, grain);
    const std::size_t chunks = (end - begin - 1) / grain + 1;
    if (chunks == 1 || t_inside_parallel || parallel_thread_count() == 1) {
        for (std::size_t c = 0; c < chunks; ++c) {
            const std::size_t b = begin + c * grain;
            fn(b, std::min(end, b + grain));
        }
        return;
    }

    // Never destroyed: joining threads from a static destructor deadlocks when this code lives in a DLL
    // (the Python module), and idle workers hold no resource that needs an orderly shutdown.
    static Pool* pool = new Pool(parallel_thread_count() - 1);

    auto job = std::make_shared<Job>();
    job->begin = begin;
    job->end = end;
    job->grain = grain;
    job->chunk_count = chunks;
    job->fn = &fn;
    pool->submit(job);
    job->run();
    std::unique_lock lock(job->mutex);
    job->done_cv.wait(lock, [&] { return job->finished == job->chunk_count; });
    if (job->error) std::rethrow_exception(job->error);
}

} // namespace sx
