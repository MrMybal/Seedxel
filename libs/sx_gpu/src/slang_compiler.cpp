#include "sx/gpu/slang_compiler.hpp"
#include "sx/core/file.hpp"
#include "sx/core/hash.hpp"
#include "sx/core/paths.hpp"
#include "sx/core/process.hpp"
#include "sx/core/runtime.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>

#ifdef _WIN32
#include <windows.h>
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

// Walks the instructions. The functions come last in a module, so one cut short by a full disk or a killed compiler
// stops in the middle of an instruction or on something else than the end of a function.
bool is_spirv_module(const std::vector<uint32_t>& words) {
    constexpr std::size_t kHeaderWords = 5;
    constexpr uint32_t kOpFunctionEnd = 56;
    if (words.size() <= kHeaderWords || words[0] != 0x07230203u) return false;
    uint32_t last_opcode = 0;
    for (std::size_t at = kHeaderWords; at < words.size();) {
        const std::size_t length = words[at] >> 16u;
        if (length == 0 || length > words.size() - at) return false;
        last_opcode = words[at] & 0xFFFFu;
        at += length;
    }
    return last_opcode == kOpFunctionEnd;
}

// Compiles `source` in a folder of its own, so concurrent compilations never share a file, and returns the output file.
bool run_slangc(const std::string& slangc, const std::string& source, const std::string& target, const std::string& profile,
                const std::string& entry_point, bool keep_entry_point_name, std::string& out, std::string& diagnostics) {
    const TemporaryDirectory folder("seedxel_slang");
    const std::string input = path_to_utf8(folder.path() / "shader.slang");
    const std::string output = path_to_utf8(folder.path() / "shader.out");
    if (!write_file(input, source, &diagnostics)) return false;
    std::vector<std::string> args = {input, "-target", target, "-profile", profile, "-entry", entry_point};
    if (keep_entry_point_name) args.push_back("-fvk-use-entrypoint-name");
    args.insert(args.end(), {"-o", output});

    constexpr std::chrono::seconds kTimeout{300};
    const ProcessResult run = run_process(slangc, args, kTimeout);
    diagnostics = run.output;
    if (!run.started) diagnostics = "Failed to spawn slangc: " + slangc + ": " + run.error;
    else if (run.timed_out) diagnostics += "\nslangc stopped after " + std::to_string(kTimeout.count()) + " s";
    if (!run.ok()) return false;
    std::string error;
    if (read_file(output, out, &error)) return true;
    diagnostics += "\nslangc did not write its output: " + error;
    return false;
}

bool spirv_from_bytes(const std::string& bytes, std::vector<uint32_t>& out) {
    if (bytes.empty() || bytes.size() % sizeof(uint32_t) != 0) return false;
    out.resize(bytes.size() / sizeof(uint32_t));
    std::memcpy(out.data(), bytes.data(), bytes.size());
    if (is_spirv_module(out)) return true;
    out.clear();
    return false;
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
    std::string bytes, error;
    if (!read_file(path, bytes, &error)) {
        if (error_out) *error_out = "Cannot read SPIR-V file: " + error;
        return false;
    }
    if (!spirv_from_bytes(bytes, out_spirv)) {
        if (error_out) *error_out = "Not a complete SPIR-V module: " + path;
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
    // Another compiler gives another module.
    std::error_code ec;
    const auto compiler = path_from_utf8(slangc_path_);
    const auto compiler_size = std::filesystem::file_size(compiler, ec);
    if (!ec) hasher.update_u64(compiler_size);
    const auto compiler_time = std::filesystem::last_write_time(compiler, ec);
    if (!ec) hasher.update_u64(static_cast<uint64_t>(compiler_time.time_since_epoch().count()));
    const std::string cached = path_to_utf8(path_from_utf8(cache_dir_) / (hasher.finalize().to_hex() + ".spv"));

    if (load_spirv_file(cached, res.spirv)) {
        res.ok = true;
        res.from_cache = true;
        return res;
    }

    std::string bytes;
    if (!run_slangc(slangc_path_, source, "spirv", profile, entry_point, true, bytes, res.diagnostics)) return res;
    if (!spirv_from_bytes(bytes, res.spirv)) {
        res.diagnostics += "\nslangc wrote an incomplete SPIR-V module";
        return res;
    }
    write_file(cached, bytes); // Without the cache the shader is only compiled again next time
    res.ok = true;
    return res;
}

SlangHlslResult SlangCompiler::compile_source_to_hlsl(const std::string& source,
                                                      const std::string& entry_point,
                                                      const std::string& profile) const {
    SlangHlslResult res;
    if (!run_slangc(slangc_path_, source, "hlsl", profile, entry_point, false, res.hlsl, res.diagnostics)) return res;
    res.ok = !res.hlsl.empty();
    return res;
}

} // namespace sx::gpu
