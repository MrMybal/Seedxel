#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace sx::ops {

// A saved graph is data that people exchange: it must not be able to start a program of its choice. Its
// python_exe and script parameters only select among what this machine already allows.
//
// Interpreters: the SEEDXEL_PYTHON environment variable, the python found in an absolute PATH directory, the
// Python that hosts Seedxel, and on Windows the interpreters registered by the Python installer.
// Scripts: the ones shipped with Seedxel and the .py files directly inside a directory listed in the
// SEEDXEL_SCRIPT_DIRS environment variable (separated like PATH).

// Empty `requested` = the first interpreter available, in the order above.
bool resolve_python(const std::string& requested, std::filesystem::path& out, std::string& error);

// Empty `requested` (or its default relative path) = the script called `name` shipped with Seedxel. The returned
// file may be missing when the default one was asked for.
bool resolve_script(const std::string& requested, const std::string& name, std::filesystem::path& out, std::string& error);

// Runs the script to its end and returns true when it exits with 0. After timeout_s seconds the worker and
// every process it started are killed. Child output never reaches the stdio of this process.
bool run_python(const std::filesystem::path& interpreter,
                const std::filesystem::path& script,
                const std::vector<std::string>& arguments,
                double timeout_s,
                std::string& error);

// Changes when the settings above would select another interpreter or script directory.
std::string python_settings_token();

} // namespace sx::ops
