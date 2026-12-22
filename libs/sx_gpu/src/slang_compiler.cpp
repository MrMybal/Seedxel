#include "sx/gpu/slang_compiler.hpp"
#include "sx/core/hash.hpp"
#include "sx/core/paths.hpp"
#include "sx/core/runtime.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#include <windows.h>
#else
#include <cstdio>
#endif

namespace sx::gpu {

namespace {

#ifdef _WIN32
std::string environment_utf8(const char* name) {
    std::wstring value(32768, L'\0');
    const std::wstring wide_name(name, name + std::strlen(name));
    const DWORD length = GetEnvironmentVariableW(wide_name.c_str(), value.data(), static_cast<DWORD>(value.size()));
    value.resize(length < value.size() ? length : 0u);
    return path_to_utf8(std::filesystem::path(value));
}
#else
std::string environment_utf8(const char* name) {
    const char* value = std::getenv(name);
    return value ? value : "";
}
#endif

std::string quote_arg(const std::string& arg) {
    std::string out = "\"";
    for (char c : arg) {
        if (c == '"') {
            out += "\\\"";
        } else {
            out += c;
        }
    }
    out += '"';
    return out;
}

bool run_process_capture(const std::string& exe,
                         const std::vector<std::string>& args,
                         int& exit_code,
                         std::string& output) {
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE read_pipe = nullptr;
    HANDLE write_pipe = nullptr;
    if (!CreatePipe(&read_pipe, &write_pipe, &sa, 0)) {
        output = "Failed to create stdout pipe";
        return false;
    }
    SetHandleInformation(read_pipe, HANDLE_FLAG_INHERIT, 0);

    std::string cmdline = quote_arg(exe);
    for (const auto& a : args) {
        cmdline += ' ';
        cmdline += quote_arg(a);
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = write_pipe;
    si.hStdError = write_pipe;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);

    PROCESS_INFORMATION pi{};
    std::wstring wide_cmd(static_cast<std::size_t>(MultiByteToWideChar(CP_UTF8, 0, cmdline.c_str(), -1, nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, cmdline.c_str(), -1, wide_cmd.data(), static_cast<int>(wide_cmd.size()));

    const BOOL created = CreateProcessW(
        nullptr, wide_cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(write_pipe);

    if (!created) {
        CloseHandle(read_pipe);
        output = "Failed to spawn slangc: " + exe;
        return false;
    }

    char buf[1024];
    DWORD bytes_read = 0;
    while (ReadFile(read_pipe, buf, sizeof(buf), &bytes_read, nullptr) && bytes_read > 0) {
        output.append(buf, bytes_read);
    }
    CloseHandle(read_pipe);

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    exit_code = static_cast<int>(code);
    return true;
#else
    std::string cmd = quote_arg(exe);
    for (const auto& a : args) {
        cmd += ' ';
        cmd += quote_arg(a);
    }
    cmd += " 2>&1";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) {
        output = "Failed to spawn slangc: " + exe;
        return false;
    }
    char buf[1024];
    while (std::fgets(buf, sizeof(buf), pipe)) {
        output += buf;
    }
    exit_code = pclose(pipe);
    return true;
#endif
}

} // namespace

SlangCompiler::SlangCompiler(std::string slangc_path, std::string cache_dir)
    : slangc_path_(std::move(slangc_path)), cache_dir_(std::move(cache_dir)) {
    if (slangc_path_.empty()) {
        slangc_path_ = environment_utf8("SEEDXEL_SLANGC");
        if (slangc_path_.empty()) {
            const auto compiler = path_from_utf8(SEEDXEL_DEFAULT_SLANGC_PATH);
            slangc_path_ = path_to_utf8(runtime_file(std::filesystem::path("slang/bin") / compiler.filename(), compiler));
        }
    }
    if (cache_dir_.empty()) {
        cache_dir_ = path_to_utf8(std::filesystem::temp_directory_path() / "seedxel_slang_cache");
    }
}

std::string SlangCompiler::default_shader_dir() {
    std::string directory = environment_utf8("SEEDXEL_SHADER_DIR");
    if (!directory.empty()) return directory;
    return path_to_utf8(runtime_file("shaders", path_from_utf8(SEEDXEL_DEFAULT_SHADER_DIR)));
}

bool SlangCompiler::load_spirv_file(const std::string& path,
                                    std::vector<uint32_t>& out_spirv,
                                    std::string* error_out) {
    std::ifstream in(path_from_utf8(path), std::ios::binary | std::ios::ate);
    if (!in) {
        if (error_out) *error_out = "Cannot open SPIR-V file: " + path;
        return false;
    }
    const auto sz = in.tellg();
    if (sz <= 0 || (sz % 4) != 0) {
        if (error_out) *error_out = "Invalid SPIR-V byte size in: " + path;
        return false;
    }
    in.seekg(0, std::ios::beg);
    out_spirv.resize(static_cast<std::size_t>(sz) / 4u);
    if (!in.read(reinterpret_cast<char*>(out_spirv.data()), sz)) {
        if (error_out) *error_out = "Failed reading SPIR-V file: " + path;
        return false;
    }
    return true;
}

SlangCompileResult SlangCompiler::compile_source_to_spirv(const std::string& source,
                                                          const std::string& entry_point,
                                                          const std::string& profile) const {
    SlangCompileResult res;

    Hasher hasher;
    hasher.update(source);
    hasher.update(entry_point);
    hasher.update(profile);
    const std::string key = hasher.finalize().to_hex();

    std::error_code ec;
    const auto cache_root = path_from_utf8(cache_dir_);
    std::filesystem::create_directories(cache_root, ec);

    const std::filesystem::path src_path = cache_root / (key + ".slang");
    const std::filesystem::path spv_path = cache_root / (key + ".spv");

    if (std::filesystem::exists(spv_path, ec)) {
        if (load_spirv_file(path_to_utf8(spv_path), res.spirv)) {
            res.ok = true;
            res.from_cache = true;
            return res;
        }
    }

    {
        std::ofstream out(src_path, std::ios::binary);
        if (!out) {
            res.diagnostics = "Failed to write temporary Slang file: " + path_to_utf8(src_path);
            return res;
        }
        out.write(source.data(), static_cast<std::streamsize>(source.size()));
    }

    int exit_code = 1;
    std::string diag;
    const std::vector<std::string> args = {
        path_to_utf8(src_path),
        "-target", "spirv",
        "-profile", profile,
        "-entry", entry_point,
        "-fvk-use-entrypoint-name",
        "-o", path_to_utf8(spv_path),
    };

    if (!run_process_capture(slangc_path_, args, exit_code, diag)) {
        res.diagnostics = diag;
        return res;
    }

    res.diagnostics = diag;
    if (exit_code != 0) {
        return res;
    }

    std::string load_err;
    if (!load_spirv_file(path_to_utf8(spv_path), res.spirv, &load_err)) {
        res.diagnostics += "\n" + load_err;
        return res;
    }

    res.ok = true;
    res.from_cache = false;
    return res;
}

SlangHlslResult SlangCompiler::compile_source_to_hlsl(const std::string& source,
                                                      const std::string& entry_point,
                                                      const std::string& profile) const {
    SlangHlslResult res;
    Hasher hasher;
    hasher.update("hlsl");
    hasher.update(source);
    hasher.update(entry_point);
    hasher.update(profile);
    const std::string key = hasher.finalize().to_hex();

    std::error_code ec;
    const auto cache_root = path_from_utf8(cache_dir_);
    std::filesystem::create_directories(cache_root, ec);

    const std::filesystem::path src_path = cache_root / (key + ".slang");
    const std::filesystem::path hlsl_path = cache_root / (key + ".hlsl");

    {
        std::ofstream out(src_path, std::ios::binary);
        if (!out) {
            res.diagnostics = "Failed to write temporary Slang file: " + path_to_utf8(src_path);
            return res;
        }
        out.write(source.data(), static_cast<std::streamsize>(source.size()));
    }

    int exit_code = 1;
    std::string diag;
    const std::vector<std::string> args = {
        path_to_utf8(src_path),
        "-target", "hlsl",
        "-profile", profile,
        "-entry", entry_point,
        "-o", path_to_utf8(hlsl_path),
    };
    if (!run_process_capture(slangc_path_, args, exit_code, diag)) {
        res.diagnostics = diag;
        return res;
    }
    res.diagnostics = diag;
    if (exit_code != 0) {
        return res;
    }

    std::ifstream in(hlsl_path);
    if (!in) {
        res.diagnostics += "\nFailed to read generated HLSL: " + path_to_utf8(hlsl_path);
        return res;
    }
    std::ostringstream oss;
    oss << in.rdbuf();
    res.hlsl = oss.str();
    res.ok = !res.hlsl.empty();
    return res;
}

} // namespace sx::gpu
