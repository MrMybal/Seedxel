#pragma once

#include <filesystem>
#include <future>
#include <string>

struct SDL_Process;

namespace sx::studio {

// An unmanaged developer build has no _cyinstall directory and stays offline.
class Installation {
public:
    explicit Installation(const std::filesystem::path& root);
    ~Installation();
    Installation(const Installation&) = delete;
    Installation& operator=(const Installation&) = delete;

    bool startup(); // false after handing a pending rollback to the recovery UI
    void first_frame();
    void poll();
    void open_updates();
    void set_automatic(bool enabled);
    bool automatic() const { return automatic_; }
    bool managed() const { return !engine_.empty(); }
    bool busy() const { return window_ || task_.valid(); }
    const std::string& message() const { return message_; }
    const std::filesystem::path& projects() const { return projects_; }
    const std::string& settings() const { return settings_; }
    bool save_recovery(const std::string& graph, const std::string& draft);

private:
    bool launch(bool rollback);
    std::filesystem::path engine_, projects_, preferences_;
    std::string message_, settings_;
    bool automatic_ = false, started_ = false, presented_ = false;
    SDL_Process* window_ = nullptr;
    std::future<std::string> task_;
};

} // namespace sx::studio
