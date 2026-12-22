#pragma once

#include <cstdio>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sx::test {

inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

struct Case {
    const char* name;
    std::function<void()> run;
};

// Runs every case, even after a failure, and returns the process exit code. Output is flushed after each line so
// the name of a crashing case is always visible. argv[1], when given, selects the cases whose name contains it.
inline int run_cases(const std::vector<Case>& cases, int argc, char** argv) {
    int failures = 0;
    for (const auto& c : cases) {
        if (argc > 1 && std::string(c.name).find(argv[1]) == std::string::npos) continue;
        std::printf("[ RUN  ] %s\n", c.name);
        std::fflush(stdout);
        try {
            c.run();
            std::printf("[  OK  ] %s\n", c.name);
        } catch (const std::exception& e) {
            ++failures;
            std::printf("[ FAIL ] %s: %s\n", c.name, e.what());
        }
        std::fflush(stdout);
    }
    return failures == 0 ? 0 : 1;
}

} // namespace sx::test
