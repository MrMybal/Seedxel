#include "installation.hpp"

#include <SDL3/SDL.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <fstream>
#include <stdexcept>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace sx::studio {
namespace fs = std::filesystem;
using Json = nlohmann::json;

namespace {

constexpr char app_id[] = "mrmybal.seedxel";
#ifdef _WIN32
constexpr char cli[] = "cyinstall.exe";
constexpr char ui[] = "cyinstall-ui.exe";
int pid() { return _getpid(); }
#else
constexpr char cli[] = "cyinstall";
constexpr char ui[] = "cyinstall-ui";
int pid() { return getpid(); }
#endif

std::string utf8(const fs::path& path) {
    const auto text = path.u8string();
    return {text.begin(), text.end()};
}

fs::path from_utf8(std::string_view text) {
    return std::u8string(text.begin(), text.end());
}

fs::path child(const fs::path& root, const fs::path& relative) {
    const auto resolved = fs::weakly_canonical(root / relative);
    const auto local = resolved.lexically_relative(root);
    if (relative.has_root_path() || local.empty() || local == "." || *local.begin() == "..")
        throw std::runtime_error("Path outside this copy of Seedxel");
    return resolved;
}

Json read_json(const fs::path& file) {
    std::ifstream input(file);
    if (!input) throw std::runtime_error("Missing " + utf8(file.filename()));
    return Json::parse(input);
}

struct Result {
    int code;
    std::string message;
};

Result run(const fs::path& engine, const char* command, bool automatic = false) {
    try {
        const auto exe = utf8(child(engine, cli));
        const char* args[] = {exe.c_str(), "--json", command, automatic ? "--auto" : nullptr, nullptr};
        SDL_Process* process = SDL_CreateProcess(args, true);
        if (!process) return {-1, SDL_GetError()};
        int code = -1;
        size_t length = 0;
        void* output = SDL_ReadProcess(process, &length, &code);
        SDL_DestroyProcess(process);
        if (!output) return {-1, "CyInstaller produced no response"};
        std::string_view lines(static_cast<const char*>(output), length);
        Json result;
        while (!lines.empty()) {
            const auto nl = lines.find('\n');
            const auto line = lines.substr(0, nl);
            auto event = Json::parse(line, nullptr, false);
            if (event.is_object() && event.value("type", "") == "result") result = std::move(event);
            if (nl == std::string_view::npos) break;
            lines.remove_prefix(nl + 1);
        }
        SDL_free(output);
        if (!result.is_object()) return {-1, "Invalid CyInstaller response (" + std::to_string(code) + ")"};
        return {code, result.value("message", "CyInstaller exit code " + std::to_string(code))};
    } catch (const std::exception& e) {
        return {-1, e.what()};
    }
}

} // namespace

Installation::Installation(const fs::path& root) {
    if (root.empty() || !fs::exists(root / "_cyinstall")) return;
    try {
        const auto engine = child(root, "_cyinstall");
        const auto receipt = read_json(child(engine, "app-install.json"));
        const auto manifest = read_json(child(engine, "cyinstaller.json"));
        if (receipt.at("app_id") != app_id || manifest.at("app").at("id") != app_id)
            throw std::runtime_error("Unexpected application ID");
        const auto& paths = receipt.at("paths");
        fs::path config, projects;
        if (receipt.value("portable", false)) {
            const auto marker = read_json(child(engine, "portable.json"));
            if (marker.at("portable_format") != 1 || marker.at("app_id") != app_id ||
                receipt.at("install_dir") != ".") throw std::runtime_error("Invalid portable installation");
            for (const char* key : {"config", "data", "cache", "logs"}) {
                const auto relative = paths.at(key).get<std::string>();
                if (relative != manifest.at("portable").at(key).get<std::string>())
                    throw std::runtime_error("Invalid portable paths");
                const auto path = child(root, from_utf8(relative));
                if (path != root / from_utf8(relative)) throw std::runtime_error("Redirected portable directory");
            }
            config = child(root, from_utf8(paths.at("config").get<std::string>()));
            projects = child(root, "Projects");
        } else {
            if (!fs::equivalent(root, from_utf8(receipt.at("install_dir").get<std::string>())))
                throw std::runtime_error("Installation moved. Run setup to repair it.");
            if (receipt.contains("package") || receipt.value("scope", "") == "machine") {
                char* prefs = SDL_GetPrefPath("MrMybal", "Seedxel");
                if (!prefs) throw std::runtime_error(SDL_GetError());
                config = from_utf8(prefs);
                SDL_free(prefs);
                projects = config / "Projects";
            } else {
                config = from_utf8(paths.at("config").get<std::string>());
                projects = from_utf8(paths.at("data").get<std::string>()) / "Projects";
                if (!config.is_absolute() || !projects.is_absolute())
                    throw std::runtime_error("Invalid installed paths");
            }
        }
        fs::create_directories(config);
        fs::create_directories(projects);
        settings_ = utf8(child(fs::canonical(config), "imgui.ini"));
        preferences_ = child(fs::canonical(config), "automatic-updates");
        automatic_ = fs::is_regular_file(preferences_);
        projects_ = projects;
        if (!fs::is_regular_file(child(engine, cli)) || !fs::is_regular_file(child(engine, ui)))
            throw std::runtime_error("Missing update engine");
        engine_ = engine;
    } catch (const std::exception& e) {
        message_ = std::string("Repair Seedxel with the offline installer. ") + e.what();
    }
}

Installation::~Installation() {
    if (window_) SDL_DestroyProcess(window_);
    if (task_.valid()) task_.wait();
}

bool Installation::startup() {
    if (!managed()) return true;
    const auto result = run(engine_, "startup");
    if (result.code == 103) return !launch(true);
    started_ = result.code == 0;
    if (!started_) message_ = result.message;
    return true;
}

void Installation::first_frame() {
    if (!started_ || presented_) return;
    presented_ = true;
    task_ = std::async(std::launch::async, [engine = engine_, check = automatic_] {
        const auto confirmed = run(engine, "confirm");
        if (confirmed.code != 0) return confirmed.message;
        if (!check) return std::string{};
        const auto result = run(engine, "check", true);
        if (result.code == 100 || result.code == 102)
            return std::string("Seedxel update available. Open Help > Check for updates.");
        return result.code == 0 ? std::string{} : result.message;
    });
}

void Installation::set_automatic(bool enabled) {
    if (!managed()) return;
    std::error_code ec;
    if (enabled) {
        std::ofstream out(preferences_);
        if (!(out << "enabled\n").flush()) { message_ = "Cannot save update preference"; return; }
    } else {
        fs::remove(preferences_, ec);
        if (ec) { message_ = ec.message(); return; }
    }
    automatic_ = enabled;
}

bool Installation::launch(bool rollback) {
    if (!managed() || busy()) return false;
    try {
        const auto exe = utf8(child(engine_, ui));
        const auto id = std::to_string(pid());
        const char* check[] = {exe.c_str(), "update", "ui", "--wait-pid", id.c_str(), "--relaunch", nullptr};
        const char* recover[] = {exe.c_str(), "startup", "--wait-pid", id.c_str(), "--relaunch", nullptr};
        const auto props = SDL_CreateProperties();
        SDL_SetPointerProperty(props, SDL_PROP_PROCESS_CREATE_ARGS_POINTER, rollback ? recover : check);
        SDL_SetBooleanProperty(props, SDL_PROP_PROCESS_CREATE_BACKGROUND_BOOLEAN, true);
        window_ = SDL_CreateProcessWithProperties(props);
        SDL_DestroyProperties(props);
        message_ = window_ ? "" : SDL_GetError();
    } catch (const std::exception& e) {
        message_ = e.what();
    }
    return window_ != nullptr;
}

void Installation::open_updates() { launch(false); }

void Installation::poll() {
    if (window_ && SDL_WaitProcess(window_, false, nullptr)) {
        SDL_DestroyProcess(window_);
        window_ = nullptr;
    }
    if (task_.valid() && task_.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
        message_ = task_.get();
}

bool Installation::save_recovery(const std::string& graph, const std::string& draft) {
    if (projects_.empty()) return true;
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto name = "Recovery-" + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(now).count())
                      + "-" + std::to_string(pid());
    auto write = [&](const char* extension, const std::string& text) {
        const auto path = projects_ / (name + extension);
        std::ofstream file(path);
        file << text << '\n';
        file.close();
        return file.good();
    };
    if (write(".sxg", graph) && (draft.empty() || write(".draft.txt", draft))) return true;
    message_ = "Close cancelled. Save your graph and check the Projects directory.";
    return false;
}

} // namespace sx::studio
