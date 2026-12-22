#include "json_file.hpp"

#include "sx/core/parallel.hpp"
#include "sx/core/paths.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <utility>
#include <vector>

namespace sx::ops {

void put_json(std::string& out, float value) {
    if (!std::isfinite(value)) {
        out += "null";
        return;
    }
    char digits[48];
    const auto end = std::to_chars(digits, digits + sizeof(digits), value);
    out.append(digits, end.ptr);
}

void put_json(std::string& out, const Vec3f& value) {
    out += '[';
    put_json(out, value.x);
    out += ',';
    put_json(out, value.y);
    out += ',';
    put_json(out, value.z);
    out += ']';
}

void put_json(std::string& out, std::string_view text) {
    out += nlohmann::json(std::string(text)).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

JsonFile::JsonFile(std::filesystem::path path)
    : m_path(std::move(path)), m_stream(m_path, std::ios::binary | std::ios::trunc) {}

void JsonFile::items(std::size_t count, std::size_t grain, const std::function<void(std::string&, std::size_t)>& format) {
    constexpr std::size_t kChunksInMemory = 64;
    std::vector<std::string> chunks(kChunksInMemory);
    const std::size_t batch = grain * kChunksInMemory;
    for (std::size_t first = 0; first < count && m_stream; first += batch) {
        const std::size_t last = std::min(count, first + batch);
        parallel_for(first, last, grain, [&](std::size_t begin, std::size_t end) {
            std::string& out = chunks[(begin - first) / grain];
            out.clear();
            for (std::size_t i = begin; i < end; ++i) {
                if (i > 0) out += ",\n";
                format(out, i);
            }
        });
        for (std::size_t c = 0; c * grain < last - first; ++c) text(chunks[c]);
    }
}

bool JsonFile::close(std::string& error) {
    m_stream.close(); // Sets failbit when the last flush fails, and stays failed when the file never opened
    if (m_stream) return true;
    error = "cannot write '" + path_to_utf8(m_path) + "'";
    return false;
}

} // namespace sx::ops
