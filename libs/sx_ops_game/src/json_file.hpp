#pragma once

#include "sx/core/types.hpp"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <string_view>

namespace sx::ops {

// Appends JSON text. Floats use the shortest form that reads back to the same value; non-finite ones become null.
void put_json(std::string& out, float value);
void put_json(std::string& out, const Vec3f& value); // [x,y,z]
void put_json(std::string& out, std::string_view text); // Quoted and escaped

// Text file written piece by piece, so that a large export never holds its whole document in memory.
class JsonFile {
public:
    explicit JsonFile(std::filesystem::path path);

    void text(std::string_view chunk) { m_stream.write(chunk.data(), static_cast<std::streamsize>(chunk.size())); }

    // Writes `count` comma-separated items; format(out, i) appends item i and is called from several threads.
    void items(std::size_t count, std::size_t grain, const std::function<void(std::string&, std::size_t)>& format);

    // Closes the file. Returns false and fills `error` when anything could not be written.
    bool close(std::string& error);

private:
    std::filesystem::path m_path;
    std::ofstream m_stream;
};

} // namespace sx::ops
