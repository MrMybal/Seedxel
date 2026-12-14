#pragma once

#include <filesystem>

namespace sx {

// Locate the loaded Seedxel binary (the extension itself for Python).
const std::filesystem::path& runtime_root();
std::filesystem::path runtime_file(const std::filesystem::path& relative,
                                   const std::filesystem::path& development_path);

} // namespace sx
