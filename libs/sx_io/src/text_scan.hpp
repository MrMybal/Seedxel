#pragma once

#include <charconv>
#include <cstdint>
#include <string_view>

namespace sx::io::detail {

// Locale-independent number parsing. Advances `p` past the number and returns true, or leaves it untouched.
template <class T>
bool scan_number(const char*& p, const char* end, T& out) {
    const char* s = p;
    if (s != end && *s == '+') ++s; // from_chars rejects a leading '+'
    const auto r = std::from_chars(s, end, out);
    if (r.ec == std::errc::result_out_of_range) {
        // Denormal or beyond the type: floating point falls back to a double, integers are an error.
        if constexpr (std::is_floating_point_v<T>) {
            double wide = 0.0;
            const auto w = std::from_chars(s, end, wide);
            out = w.ec == std::errc{} ? static_cast<T>(wide) : T{};
            p = r.ptr;
            return true;
        }
        return false;
    }
    if (r.ec != std::errc{}) return false;
    p = r.ptr;
    return true;
}

// Line number (from 1) of a position in a text, for error messages.
inline std::size_t line_of(std::string_view text, const char* at) {
    std::size_t line = 1;
    for (const char* c = text.data(); c < at; ++c) line += *c == '\n';
    return line;
}

} // namespace sx::io::detail
