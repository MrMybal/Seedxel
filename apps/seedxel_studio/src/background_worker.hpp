#pragma once

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace sx::studio {

// One thread for the work that must not freeze the interface, one job at a time. The job receives copies of what it
// needs; its completion runs on the interface thread, inside poll(). Requests that arrive while a job is running stay
// with the caller as flags, so only the latest state is ever computed next.
class BackgroundWorker {
public:
    using Job = std::function<void()>;
    using Completion = std::function<void(const std::string& error)>; // error is empty unless the job threw

    BackgroundWorker() : thread_([this] { loop(); }) {}

    ~BackgroundWorker() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        thread_.join();
    }

    BackgroundWorker(const BackgroundWorker&) = delete;
    BackgroundWorker& operator=(const BackgroundWorker&) = delete;

    // True from start() until poll() has run the completion.
    bool busy() const {
        std::lock_guard lock(mutex_);
        return state_ != State::Idle;
    }

    // False, changing nothing, while another job is in progress.
    bool start(Job job, Completion completion) {
        {
            std::lock_guard lock(mutex_);
            if (state_ != State::Idle) return false;
            job_ = std::move(job);
            completion_ = std::move(completion);
            state_ = State::Running;
        }
        wake_.notify_all();
        return true;
    }

    // Runs the completion of a finished job. Returns false when there was none.
    bool poll() {
        Completion completion;
        std::string error;
        {
            std::lock_guard lock(mutex_);
            if (state_ != State::Finished) return false;
            completion = std::move(completion_);
            error = std::move(error_);
            completion_ = nullptr;
            error_.clear();
            state_ = State::Idle;
        }
        if (completion) completion(error);
        return true;
    }

    void wait() {
        std::unique_lock lock(mutex_);
        done_.wait(lock, [this] { return state_ != State::Running; });
    }

private:
    enum class State { Idle, Running, Finished };

    void loop() {
        std::unique_lock lock(mutex_);
        for (;;) {
            wake_.wait(lock, [this] { return stop_ || state_ == State::Running; });
            if (state_ != State::Running) return;
            Job job = std::move(job_);
            job_ = nullptr;
            lock.unlock();
            std::string error;
            try {
                job();
            } catch (const std::exception& e) {
                error = *e.what() ? e.what() : "unknown error";
            } catch (...) {
                error = "unknown error";
            }
            job = nullptr;
            lock.lock();
            error_ = std::move(error);
            state_ = State::Finished;
            done_.notify_all();
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable wake_, done_;
    State state_ = State::Idle;
    bool stop_ = false;
    Job job_;
    Completion completion_;
    std::string error_;
    std::thread thread_; // last: it uses every member above
};

} // namespace sx::studio
