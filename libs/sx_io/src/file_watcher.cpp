#include "sx/core/paths.hpp"
#include "sx/io/exchange.hpp"

#include <filesystem>
#include <sstream>

namespace sx::io {

std::string file_mtime_token(const std::string& path) {
    if (path.empty()) return {};
    std::error_code ec;
    const std::filesystem::path p = path_from_utf8(path);
    if (!std::filesystem::exists(p, ec)) {
        return "missing";
    }
    const auto ftime = std::filesystem::last_write_time(p, ec);
    const auto fsize = std::filesystem::file_size(p, ec);
    std::ostringstream oss;
    oss << ftime.time_since_epoch().count() << ":" << fsize;
    return oss.str();
}

void FileWatcher::watch(const std::string& path) {
    if (path.empty()) return;
    tokens_[path] = file_mtime_token(path);
}

void FileWatcher::unwatch(const std::string& path) {
    tokens_.erase(path);
}

void FileWatcher::clear() {
    tokens_.clear();
}

std::vector<std::string> FileWatcher::poll_changed() {
    std::vector<std::string> changed;
    for (auto& [path, prev_token] : tokens_) {
        const std::string cur = file_mtime_token(path);
        if (cur != prev_token) {
            prev_token = cur;
            changed.push_back(path);
        }
    }
    return changed;
}

} // namespace sx::io
