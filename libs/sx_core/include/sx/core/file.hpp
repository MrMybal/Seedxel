#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace sx {

// Reads a whole file. The path is UTF-8, like every path in Seedxel.
bool read_file(const std::string& path, std::string& out, std::string* error_out = nullptr);
bool read_file(const std::string& path, std::vector<uint8_t>& out, std::string* error_out = nullptr);

// Writes a file so that readers see either the previous content or the complete new one: the data goes to a
// temporary file in the destination folder (created when missing), which commit() closes, checks and renames.
// Without a successful commit() the destination keeps its previous content and the temporary file is removed.
class AtomicFile {
public:
    AtomicFile() = default;
    ~AtomicFile();
    AtomicFile(const AtomicFile&) = delete;
    AtomicFile& operator=(const AtomicFile&) = delete;

    bool open(const std::string& path, std::string* error_out = nullptr);
    // Errors are sticky and reported by commit().
    void write(const void* data, std::size_t bytes);
    void write(std::string_view text) { write(text.data(), text.size()); }
    bool commit(std::string* error_out = nullptr);
    void discard();

private:
    std::string path_;
    std::filesystem::path target_;
    std::filesystem::path temp_;
    std::ofstream out_;
};

bool write_file(const std::string& path, std::string_view content, std::string* error_out = nullptr);

// Fast text output. Numbers use the shortest form that reads back to the same value, whatever the C locale.
class TextWriter {
public:
    explicit TextWriter(AtomicFile& file) : file_(file) { buffer_.reserve(kFlushBytes + 4096); }
    ~TextWriter() { flush(); }
    TextWriter(const TextWriter&) = delete;
    TextWriter& operator=(const TextWriter&) = delete;

    TextWriter& operator<<(std::string_view text) {
        buffer_.append(text);
        if (buffer_.size() >= kFlushBytes) flush();
        return *this;
    }
    TextWriter& operator<<(const char* text) { return *this << std::string_view(text); }
    TextWriter& operator<<(const std::string& text) { return *this << std::string_view(text); }
    TextWriter& operator<<(char c) {
        buffer_.push_back(c);
        if (buffer_.size() >= kFlushBytes) flush();
        return *this;
    }
    TextWriter& operator<<(float v);
    TextWriter& operator<<(double v);
    template <class T, std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, char>, int> = 0>
    TextWriter& operator<<(T v) {
        if constexpr (std::is_signed_v<T>) return signed_integer(static_cast<int64_t>(v));
        else return unsigned_integer(static_cast<uint64_t>(v));
    }
    void flush();

private:
    static constexpr std::size_t kFlushBytes = std::size_t{1} << 20;
    TextWriter& signed_integer(int64_t v);
    TextWriter& unsigned_integer(uint64_t v);

    AtomicFile& file_;
    std::string buffer_;
};

} // namespace sx
