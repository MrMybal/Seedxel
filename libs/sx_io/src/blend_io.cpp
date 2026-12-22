#include "mesh_util.hpp"

#include "sx/core/file.hpp"
#include "sx/core/hash.hpp"
#include "sx/core/paths.hpp"
#include "sx/core/process.hpp"
#include "sx/io/exchange.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>

namespace sx::io {

using namespace detail;

namespace {

std::filesystem::path environment_path(const char* name) {
#ifdef _WIN32
    const std::wstring wide(name, name + std::char_traits<char>::length(name));
    wchar_t* raw = nullptr;
    std::size_t length = 0;
    if (_wdupenv_s(&raw, &length, wide.c_str()) != 0 || !raw) return {};
    std::filesystem::path value(raw);
    std::free(raw);
    return value;
#else
    const char* raw = std::getenv(name);
    return raw ? std::filesystem::path(raw) : std::filesystem::path{};
#endif
}

// SEEDXEL_BLENDER when set, otherwise the first "blender" of the absolute PATH folders. Unlike the lookup of
// run_process(), the current folder is never searched, so a file sitting next to a graph cannot be run by accident.
std::filesystem::path find_blender() {
    std::error_code ec;
    if (const auto configured = environment_path("SEEDXEL_BLENDER"); !configured.empty())
        return std::filesystem::is_regular_file(configured, ec) ? std::filesystem::absolute(configured, ec)
                                                                : std::filesystem::path{};
#ifdef _WIN32
    constexpr wchar_t separator = L';';
    const char* const name = "blender.exe";
#else
    constexpr char separator = ':';
    const char* const name = "blender";
#endif
    const auto list = environment_path("PATH").native();
    for (std::size_t at = 0; at <= list.size();) {
        const auto end = std::min(list.find(separator, at), list.size());
        const std::filesystem::path folder(list.substr(at, end - at));
        if (folder.is_absolute() && std::filesystem::is_regular_file(folder / name, ec)) return folder / name;
        at = end + 1;
    }
    return {};
}

std::string last_line(const std::string& text) {
    const auto end = text.find_last_not_of("\r\n ");
    if (end == std::string::npos) return "no message";
    const auto begin = text.find_last_of("\r\n", end);
    return text.substr(begin == std::string::npos ? 0 : begin + 1, end - (begin == std::string::npos ? 0 : begin + 1) + 1);
}

} // namespace

bool read_mesh_blend(const std::string& path, PolyMesh& out_mesh, std::string* error_out) try {
    auto fail = [&](const std::string& message) {
        if (error_out) *error_out = message + ": " + path;
        return false;
    };
    std::error_code ec;
    const auto source = std::filesystem::absolute(path_from_utf8(path), ec);
    if (ec || !std::filesystem::is_regular_file(source, ec)) return fail("Blender file not found");
    const auto cache_dir = std::filesystem::temp_directory_path(ec) / "seedxel_blend_cache";
    if (ec) return fail("No temporary folder to convert the .blend file");

    // The full path is part of the key: files of the same name in different folders are different meshes.
    Hasher hasher;
    hasher.update(path_to_utf8(source));
    hasher.update(file_mtime_token(path));
    const auto cached = cache_dir / path_from_utf8(file_stem(path) + "_" + hasher.finalize().to_hex() + ".glb");

    if (!std::filesystem::exists(cached, ec)) {
        const auto blender = find_blender();
        if (blender.empty())
            return fail("Importing .blend needs Blender: add it to PATH or set SEEDXEL_BLENDER to its executable");
        // The result only enters the cache once complete.
        const TemporaryDirectory work("seedxel_blend");
        const auto script = work.path() / "export.py";
        const auto converted = work.path() / "scene.glb";
        if (!write_file(path_to_utf8(script),
                        "import bpy, sys\n"
                        "out = sys.argv[sys.argv.index('--') + 1]\n"
                        "bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_apply=True)\n",
                        error_out))
            return false;
        const auto result = run_process(path_to_utf8(blender),
                                        {"--background", "--factory-startup", "--disable-autoexec", path_to_utf8(source),
                                         "--python-exit-code", "1", "--python", path_to_utf8(script), "--", path_to_utf8(converted)},
                                        std::chrono::minutes(10), work.path());
        if (!result.started) return fail("Blender could not start (" + result.error + ")");
        if (result.timed_out) return fail("Blender did not finish within 10 minutes");
        if (!result.ok())
            return fail("Blender exited with code " + std::to_string(result.exit_code) + " (" + last_line(result.output) + ")");
        if (!std::filesystem::is_regular_file(converted, ec)) return fail("Blender wrote no mesh");
        std::filesystem::create_directories(cache_dir, ec);
        std::filesystem::rename(converted, cached, ec);
        if (ec && !std::filesystem::exists(cached)) return fail("Cannot store the converted file in the temporary folder");
    }
    return read_mesh_glb(path_to_utf8(cached), out_mesh, error_out);
} catch (const std::exception&) {
    if (error_out) *error_out = "Cannot prepare the conversion of the .blend file: " + path;
    return false;
}

} // namespace sx::io
