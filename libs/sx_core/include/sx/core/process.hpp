#pragma once

#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

namespace sx {

struct ProcessResult {
    bool started = false;
    bool timed_out = false;
    int exit_code = -1;
    std::string output; // Standard output and error, as written, at most the last 256 KiB
    std::string error;  // Why it did not start
    bool ok() const { return started && !timed_out && exit_code == 0; }
};

// Runs a program without a shell: `args` reach it unchanged, whatever they contain. `program` is a path, or a name looked
// up in PATH. All strings are UTF-8. When the program ends or the timeout expires,
// everything it started is stopped.
ProcessResult run_process(const std::string& program, const std::vector<std::string>& args,
                          std::chrono::milliseconds timeout, const std::filesystem::path& working_directory = {});

// A new, empty folder of the system's temporary directory, removed with its content on destruction.
class TemporaryDirectory {
public:
    explicit TemporaryDirectory(const std::string& prefix);
    ~TemporaryDirectory();
    TemporaryDirectory(const TemporaryDirectory&) = delete;
    TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

} // namespace sx
