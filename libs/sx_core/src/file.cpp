#include "sx/core/file.hpp"

#include "sx/core/paths.hpp"

#include <atomic>
#include <charconv>
#include <chrono>
#include <thread>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace sx {

namespace {

// System error texts are localized and not UTF-8 on Windows, so messages here never quote them.
bool fail(std::string* error_out, std::string message) {
    if (error_out) *error_out = std::move(message);
    return false;
}

int process_id() {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<int>(getpid());
#endif
}

template <class Buffer>
bool read_all(const std::string& path, Buffer& out, std::string* error_out) {
    std::ifstream in;
    try {
        in.open(path_from_utf8(path), std::ios::binary);
    } catch (const std::exception&) {
        return fail(error_out, "File path is not valid UTF-8");
    }
    if (!in) return fail(error_out, "Cannot open file: " + path);
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0) return fail(error_out, "Cannot read file: " + path);
    in.seekg(0);
    out.resize(static_cast<std::size_t>(size));
    in.read(reinterpret_cast<char*>(out.data()), size);
    if (!in) return fail(error_out, "Cannot read file: " + path);
    return true;
}

} // namespace

bool read_file(const std::string& path, std::string& out, std::string* error_out) {
    return read_all(path, out, error_out);
}

bool read_file(const std::string& path, std::vector<uint8_t>& out, std::string* error_out) {
    return read_all(path, out, error_out);
}

AtomicFile::~AtomicFile() {
    discard();
}

void AtomicFile::discard() {
    if (temp_.empty()) return;
    out_.close();
    std::error_code ec;
    std::filesystem::remove(temp_, ec);
    temp_.clear();
}

bool AtomicFile::open(const std::string& path, std::string* error_out) {
    discard();
    path_ = path;
    if (path.empty()) return fail(error_out, "Output path is empty");
    std::error_code ec;
    try {
        target_ = path_from_utf8(path);
    } catch (const std::exception&) {
        return fail(error_out, "Output path is not valid UTF-8");
    }
    // Write through a link instead of replacing it.
    if (std::filesystem::is_symlink(target_, ec)) {
        const auto resolved = std::filesystem::weakly_canonical(target_, ec);
        if (!ec) target_ = resolved;
    }
    if (!target_.has_filename() || std::filesystem::is_directory(target_, ec))
        return fail(error_out, "Output path is a folder: " + path);
    if (target_.has_parent_path()) {
        std::filesystem::create_directories(target_.parent_path(), ec);
        if (!std::filesystem::is_directory(target_.parent_path(), ec))
            return fail(error_out, "Cannot create the output folder of: " + path);
    }
    static std::atomic<uint32_t> counter{0};
    temp_ = target_;
    temp_.replace_filename(".seedxel-" + std::to_string(process_id()) + "-" + std::to_string(++counter) + ".tmp");
    out_.clear();
    out_.open(temp_, std::ios::binary | std::ios::trunc);
    if (!out_) {
        temp_.clear();
        return fail(error_out, "Cannot open for writing: " + path);
    }
    return true;
}

void AtomicFile::write(const void* data, std::size_t bytes) {
    if (bytes > 0) out_.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

bool AtomicFile::commit(std::string* error_out) {
    if (temp_.empty()) return fail(error_out, "File is not open for writing");
    out_.close(); // Flushes; a failed write or flush leaves the stream in a failed state
    if (!out_) {
        discard();
        return fail(error_out, "Write failed (disk full?): " + path_);
    }
    // Another program may hold the destination for a moment (antivirus, file watcher, editor reloading it).
    std::error_code ec;
    for (int attempt = 0; attempt < 10; ++attempt) {
        std::filesystem::rename(temp_, target_, ec);
        if (!ec) {
            temp_.clear();
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    discard();
    return fail(error_out, "Cannot replace the file (read-only, or open in another program): " + path_);
}

bool write_file(const std::string& path, std::string_view content, std::string* error_out) {
    AtomicFile file;
    if (!file.open(path, error_out)) return false;
    file.write(content);
    return file.commit(error_out);
}

void TextWriter::flush() {
    file_.write(buffer_);
    buffer_.clear();
}

namespace {
template <class T>
void append_number(std::string& buffer, T v) {
    char text[40];
    const auto r = std::to_chars(text, text + sizeof(text), v);
    buffer.append(text, r.ptr);
}
} // namespace

TextWriter& TextWriter::operator<<(float v) {
    append_number(buffer_, v);
    return *this;
}
TextWriter& TextWriter::operator<<(double v) {
    append_number(buffer_, v);
    return *this;
}
TextWriter& TextWriter::signed_integer(int64_t v) {
    append_number(buffer_, v);
    return *this;
}
TextWriter& TextWriter::unsigned_integer(uint64_t v) {
    append_number(buffer_, v);
    return *this;
}

} // namespace sx
