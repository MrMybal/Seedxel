#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace sx {

// Every std::string path in Seedxel (node parameters, JSON, MCP, Python, ImGui) is UTF-8. On Windows the narrow
// std::filesystem::path constructor and path::string() use the ANSI code page instead: always convert through
// these two functions, and open files from the resulting path, never from the string.
inline std::filesystem::path path_from_utf8(std::string_view utf8) {
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(utf8.data()), utf8.size()));
}

inline std::string path_to_utf8(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

} // namespace sx
