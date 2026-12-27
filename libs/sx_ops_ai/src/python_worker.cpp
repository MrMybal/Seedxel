#include "python_worker.hpp"

#include "sx/core/paths.hpp"
#include "sx/core/process.hpp"
#include "sx/core/runtime.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace sx::ops {

namespace {

namespace fs = std::filesystem;

fs::path environment_path(const char* name) {
#ifdef _WIN32
    const std::wstring wide(name, name + std::char_traits<char>::length(name));
    const DWORD size = GetEnvironmentVariableW(wide.c_str(), nullptr, 0);
    if (size == 0) return {};
    std::wstring value(size, L'\0');
    value.resize(GetEnvironmentVariableW(wide.c_str(), value.data(), size));
    return fs::path(value);
#else
    const char* value = std::getenv(name);
    return value ? fs::path(value) : fs::path();
#endif
}

// Absolute directories of a PATH-like variable. Relative entries depend on the current directory: ignored.
std::vector<fs::path> directory_list(const char* variable) {
#ifdef _WIN32
    constexpr fs::path::value_type kSeparator = L';';
#else
    constexpr fs::path::value_type kSeparator = ':';
#endif
    const fs::path::string_type list = environment_path(variable).native();
    std::vector<fs::path> out;
    std::size_t begin = 0;
    while (begin <= list.size()) {
        std::size_t end = list.find(kSeparator, begin);
        if (end == fs::path::string_type::npos) end = list.size();
        const fs::path dir(list.substr(begin, end - begin));
        if (dir.is_absolute()) out.push_back(dir);
        begin = end + 1u;
    }
    return out;
}

// python, python3, python3.12, pythonw..., with or without .exe
bool is_python_name(const fs::path& file) {
    std::string name = path_to_utf8(file.filename());
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (name.size() > 4u && name.ends_with(".exe")) name.resize(name.size() - 4u);
    if (!name.starts_with("python")) return false;
    return std::all_of(name.begin() + 6, name.end(), [](char c) { return (c >= '0' && c <= '9') || c == '.'; });
}

bool is_file(const fs::path& p) {
    std::error_code ec;
    return fs::is_regular_file(p, ec);
}

bool same_place(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    return fs::equivalent(a, b, ec) && !ec;
}

fs::path host_python() {
#ifdef _WIN32
    std::wstring name(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, name.data(), static_cast<DWORD>(name.size()));
    if (n == 0 || n >= name.size()) return {};
    name.resize(n);
    const fs::path exe(name);
#else
    std::error_code ec;
    const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
    if (ec) return {};
#endif
    return is_python_name(exe) ? exe : fs::path();
}

// Interpreters recorded by the Python installers (PEP 514).
std::vector<fs::path> registered_pythons() {
    std::vector<fs::path> out;
#ifdef _WIN32
    for (const HKEY hive : {HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE}) {
        HKEY core = nullptr;
        if (RegOpenKeyExW(hive, L"SOFTWARE\\Python\\PythonCore", 0, KEY_READ | KEY_WOW64_64KEY, &core) != ERROR_SUCCESS) continue;
        for (DWORD i = 0;; ++i) {
            wchar_t version[256];
            DWORD version_len = 256;
            if (RegEnumKeyExW(core, i, version, &version_len, nullptr, nullptr, nullptr, nullptr) != ERROR_SUCCESS) break;
            const std::wstring key = std::wstring(version, version_len) + L"\\InstallPath";
            wchar_t value[1024];
            DWORD bytes = sizeof(value);
            if (RegGetValueW(core, key.c_str(), nullptr, RRF_RT_REG_SZ, nullptr, value, &bytes) != ERROR_SUCCESS) continue;
            const fs::path exe = fs::path(value) / L"python.exe";
            if (exe.is_absolute() && is_file(exe)) out.push_back(exe);
        }
        RegCloseKey(core);
    }
#endif
    return out;
}

fs::path find_in_path(const fs::path& name) {
    for (const fs::path& dir : directory_list("PATH")) {
        fs::path candidate = dir / name;
        if (is_file(candidate)) return candidate;
#ifdef _WIN32
        candidate += L".exe";
        if (is_file(candidate)) return candidate;
#endif
    }
    return {};
}

std::vector<fs::path> script_directories() {
    std::vector<fs::path> dirs;
    const fs::path relative = "scripts/genai_bridge";
#ifdef SEEDXEL_DEV_SCRIPT_DIR
    dirs.push_back(runtime_file(relative, fs::path(SEEDXEL_DEV_SCRIPT_DIR)));
#else
    const auto& root = runtime_root();
    if (root.empty()) return {};
    dirs.push_back(root / relative);
#endif
    for (fs::path& dir : directory_list("SEEDXEL_SCRIPT_DIRS")) dirs.push_back(std::move(dir));
    return dirs;
}

} // namespace

bool resolve_python(const std::string& requested, fs::path& out, std::string& error) {
    const fs::path configured = environment_path("SEEDXEL_PYTHON");
    const fs::path wanted = path_from_utf8(requested);

    if (requested.empty()) {
        if (!configured.empty()) {
            if (configured.is_absolute() && is_file(configured)) { out = configured; return true; }
            error = "SEEDXEL_PYTHON must be the absolute path of a Python interpreter, got: " + path_to_utf8(configured);
            return false;
        }
#ifdef _WIN32
        const char* const names[] = {"python", "python3"};
#else
        const char* const names[] = {"python3", "python"};
#endif
        for (const char* name : names) {
            out = find_in_path(name);
            if (!out.empty()) return true;
        }
        out = host_python();
        if (!out.empty()) return true;
        const auto registered = registered_pythons();
        if (!registered.empty()) { out = registered.front(); return true; }
        error = "No Python interpreter found: install Python or set the SEEDXEL_PYTHON environment variable";
        return false;
    }

    if (!wanted.has_parent_path() && is_python_name(wanted)) {
        out = find_in_path(wanted);
        if (!out.empty()) return true;
        error = "Python interpreter not found in PATH: " + requested;
        return false;
    }
    if (wanted.is_absolute() && is_file(wanted)) {
        if (!configured.empty() && same_place(wanted, configured)) { out = configured; return true; }
        if (is_python_name(wanted)) {
            const fs::path host = host_python();
            if (!host.empty() && same_place(wanted, host)) { out = host; return true; }
            for (const fs::path& dir : directory_list("PATH")) {
                if (same_place(wanted.parent_path(), dir)) { out = wanted; return true; }
            }
            for (const fs::path& exe : registered_pythons()) {
                if (same_place(wanted, exe)) { out = exe; return true; }
            }
        }
    }
    error = "python_exe is not an allowed interpreter: " + requested +
            ". A graph may only select a Python found in PATH or registered on this machine; set the SEEDXEL_PYTHON "
            "environment variable to use another one";
    return false;
}

bool resolve_script(const std::string& requested, const std::string& name, fs::path& out, std::string& error) {
    const std::vector<fs::path> allowed = script_directories();
    if (allowed.empty()) {
        error = "Cannot locate the Seedxel installation for Python workers";
        return false;
    }
    if (requested.empty() || requested == "scripts/genai_bridge/" + name) {
        out = allowed.front() / path_from_utf8(name);
        return true;
    }
    const fs::path wanted = path_from_utf8(requested);
    if (!wanted.has_parent_path() && wanted.extension() == ".py") {
        for (const fs::path& dir : allowed) {
            if (is_file(dir / wanted)) { out = dir / wanted; return true; }
        }
    } else if (wanted.is_absolute() && wanted.extension() == ".py") {
        std::error_code ec;
        const fs::path real = fs::canonical(wanted, ec); // Follows links: the target itself must be in the directory
        if (!ec && is_file(real) && real.extension() == ".py") {
            for (const fs::path& dir : allowed) {
                if (same_place(real.parent_path(), dir)) { out = real; return true; }
            }
        }
    }
    error = "Script not allowed: " + requested + ". A graph may only run the scripts shipped with Seedxel (" + name +
            ") or a .py file placed in a directory listed in the SEEDXEL_SCRIPT_DIRS environment variable";
    return false;
}

bool run_python(const fs::path& interpreter,
                const fs::path& script,
                const std::vector<std::string>& arguments,
                double timeout_s,
                std::string& error) {
    std::vector<std::string> args{"-X", "utf8", path_to_utf8(script)};
    args.insert(args.end(), arguments.begin(), arguments.end());
    const double seconds = std::isfinite(timeout_s) ? std::clamp(timeout_s, 0.1, 7.0 * 86400.0) : 300.0;
    const ProcessResult run = run_process(path_to_utf8(interpreter), args, std::chrono::milliseconds(static_cast<int64_t>(seconds * 1000.0)));
    if (run.ok()) return true;
    if (!run.started) {
        error = run.error;
    } else if (run.timed_out) {
        error = "Python worker stopped after its time limit of " + std::to_string(static_cast<int64_t>(std::ceil(seconds))) + " s (timeout_s)";
    } else {
        // A Python traceback ends with the exception itself.
        const std::size_t last = run.output.find_last_not_of(" \t\r\n");
        const std::size_t line = last == std::string::npos ? last : run.output.find_last_of("\r\n", last);
        const std::size_t begin = line == std::string::npos ? 0u : line + 1u;
        error = last == std::string::npos ? "Python worker failed with exit code " + std::to_string(run.exit_code)
                                          : run.output.substr(begin, std::min<std::size_t>(512u, last + 1u - begin));
    }
    return false;
}

std::string python_settings_token() {
    return path_to_utf8(environment_path("SEEDXEL_PYTHON")) + "|" + path_to_utf8(environment_path("SEEDXEL_SCRIPT_DIRS"));
}

} // namespace sx::ops
