#include "sx/core/runtime.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace sx {

const std::filesystem::path& runtime_root() {
    namespace fs = std::filesystem;
    static const fs::path root = []() -> fs::path {
        static const char anchor = 0;
#ifdef _WIN32
        HMODULE module = nullptr;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                reinterpret_cast<LPCWSTR>(&anchor), &module)) return {};
        wchar_t name[32768];
        const auto n = GetModuleFileNameW(module, name, 32768);
        if (!n || n >= 32768) return {};
        fs::path binary(name);
#else
        Dl_info info{};
        if (!dladdr(&anchor, &info) || !info.dli_fname) return {};
        fs::path binary(info.dli_fname);
        if (binary.extension() != ".so") binary = "/proc/self/exe";
#endif
        std::error_code ec;
        const auto dir = fs::canonical(binary, ec).parent_path();
        if (ec || (dir.filename() != "bin" && dir.filename() != "python")) return {};
        return dir.parent_path();
    }();
    return root;
}

std::filesystem::path runtime_file(const std::filesystem::path& relative,
                                   const std::filesystem::path& development_path) {
    std::error_code ec;
    const auto& root = runtime_root();
    // Never substitute a file from the current project for a missing installed tool.
    if (!root.empty() && (std::filesystem::exists(root / "_cyinstall", ec) ||
                          std::filesystem::exists(root / relative, ec))) return root / relative;
    return development_path;
}

} // namespace sx
