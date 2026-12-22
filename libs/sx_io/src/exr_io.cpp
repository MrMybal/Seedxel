#include "mesh_util.hpp"

#include "sx/core/file.hpp"
#include "sx/io/exchange.hpp"

#define TINYEXR_USE_MINIZ 1
#define TINYEXR_USE_STB_ZLIB 0
#define TINYEXR_IMPLEMENTATION
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4018 4100 4127 4244 4267 4389 4456 4457 4706 4996)
#endif
#include <tinyexr.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace sx::io {

namespace {

constexpr std::size_t kMaxPixels = std::size_t{1} << 30; // 4 GiB of floats

bool read_pfm_f32(const std::string& path,
                  uint32_t& out_width,
                  uint32_t& out_height,
                  std::vector<float>& out_data,
                  std::string* error_out) {
    auto fail = [&](const char* why) {
        if (error_out) *error_out = std::string(why) + ": " + path;
        return false;
    };
    std::string bytes;
    if (!read_file(path, bytes, error_out)) return false;

    // Four whitespace-separated words, then exactly one whitespace character before the pixels.
    std::size_t at = 0;
    auto space = [&](std::size_t i) { return bytes[i] == ' ' || bytes[i] == '\n' || bytes[i] == '\r' || bytes[i] == '\t'; };
    auto word = [&] {
        while (at < bytes.size() && space(at)) ++at;
        const std::size_t begin = at;
        while (at < bytes.size() && at - begin < 64 && !space(at)) ++at;
        return bytes.substr(begin, at - begin);
    };
    if (word() != "Pf") return fail("Only single-channel grayscale Pf PFM is supported");
    const long long w = std::strtoll(word().c_str(), nullptr, 10);
    const long long h = std::strtoll(word().c_str(), nullptr, 10);
    const double scale = std::strtod(word().c_str(), nullptr);
    if (w <= 0 || h <= 0 || scale == 0.0 || w > 1 << 24 || h > 1 << 24 || at >= bytes.size()) return fail("Invalid PFM header in");
    ++at;
    const std::size_t count = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    if ((bytes.size() - at) / sizeof(float) < count) return fail("Truncated PFM pixel data in");

    out_width = static_cast<uint32_t>(w);
    out_height = static_cast<uint32_t>(h);
    out_data.resize(count);
    // PFM stores rows bottom-to-top.
    const std::size_t row = static_cast<std::size_t>(w);
    for (std::size_t y = 0; y < out_height; ++y)
        std::memcpy(out_data.data() + (out_height - 1u - y) * row, bytes.data() + at + y * row * sizeof(float), row * sizeof(float));
    // A positive scale marks big-endian samples.
    if ((scale < 0.0) != (std::endian::native == std::endian::little)) {
        for (float& v : out_data) {
            uint32_t b = std::bit_cast<uint32_t>(v);
            b = b >> 24 | (b >> 8 & 0xFF00u) | (b << 8 & 0xFF0000u) | b << 24;
            v = std::bit_cast<float>(b);
        }
    }
    return true;
}

// Takes ownership of a tinyexr message.
std::string take_message(const char* message, const char* fallback) {
    std::string out = message ? message : fallback;
    FreeEXRErrorMessage(message);
    return out;
}

struct ExrHeader : EXRHeader {
    ExrHeader() { InitEXRHeader(this); }
    ~ExrHeader() { FreeEXRHeader(this); }
};

struct ExrImage : EXRImage {
    ExrImage() { InitEXRImage(this); }
    ~ExrImage() { FreeEXRImage(this); }
};

} // namespace

bool write_exr_f32(const std::string& path,
                   uint32_t width,
                   uint32_t height,
                   const float* data,
                   std::string* error_out) {
    if (!data || width == 0 || height == 0) {
        if (error_out) *error_out = "Invalid EXR dimensions or null buffer";
        return false;
    }

    // Single 32-bit float channel "Y" (lossless for heightfields, masks, flowmaps in Shaderixel & UE).
    EXRHeader header;
    InitEXRHeader(&header);
    EXRImage image;
    InitEXRImage(&image);
    unsigned char* planes[1] = {reinterpret_cast<unsigned char*>(const_cast<float*>(data))};
    image.images = planes;
    image.num_channels = 1;
    image.width = static_cast<int>(width);
    image.height = static_cast<int>(height);
    EXRChannelInfo channel{};
    channel.name[0] = 'Y';
    int pixel_type = TINYEXR_PIXELTYPE_FLOAT;
    header.num_channels = 1;
    header.channels = &channel;
    header.pixel_types = &pixel_type;
    header.requested_pixel_types = &pixel_type;
    header.compression_type = TINYEXR_COMPRESSIONTYPE_ZIP;

    unsigned char* memory = nullptr;
    const char* err = nullptr;
    const std::size_t bytes = SaveEXRImageToMemory(&image, &header, &memory, &err);
    const std::unique_ptr<unsigned char, decltype(&std::free)> holder(memory, &std::free);
    if (bytes == 0) {
        if (error_out) *error_out = take_message(err, "EXR encoding failed") + ": " + path;
        return false;
    }
    return write_file(path, {reinterpret_cast<const char*>(memory), bytes}, error_out);
}

bool read_exr_f32(const std::string& path,
                  uint32_t& out_width,
                  uint32_t& out_height,
                  std::vector<float>& out_data,
                  std::string* error_out) try {
    auto fail = [&](const std::string& why) {
        if (error_out) *error_out = why + ": " + path;
        return false;
    };
    std::vector<uint8_t> bytes;
    if (!read_file(path, bytes, error_out)) return false;

    EXRVersion version{};
    if (ParseEXRVersionFromMemory(&version, bytes.data(), bytes.size()) != TINYEXR_SUCCESS) return fail("Invalid EXR file");
    if (version.multipart) return fail("Multi-part EXR files are not supported, save the layer as a single-part file");
    if (version.non_image) return fail("Deep EXR files are not supported");

    ExrHeader header;
    const char* err = nullptr;
    if (ParseEXRHeaderFromMemory(&header, &version, bytes.data(), bytes.size(), &err) != TINYEXR_SUCCESS)
        return fail(take_message(err, "Invalid EXR header"));
    const auto& window = header.data_window;
    const int64_t w = int64_t{window.max_x} - window.min_x + 1, h = int64_t{window.max_y} - window.min_y + 1;
    if (header.num_channels < 1 || w <= 0 || h <= 0) return fail("The EXR file has no pixels");
    if (static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > kMaxPixels) return fail("The EXR image is too large");

    // Channel priority: "Y", "R", or channel 0.
    int chosen = 0;
    for (int i = 0; i < header.num_channels; ++i) {
        const std::string_view name = header.channels[i].name;
        if (name == "Y") {
            chosen = i;
            break;
        }
        if (name == "R") chosen = i;
    }
    for (int i = 0; i < header.num_channels; ++i) {
        if (header.channels[i].x_sampling != 1 || header.channels[i].y_sampling != 1)
            return fail("EXR files with subsampled channels are not supported");
        // Half floats are expanded; 32-bit integers can only be read as such.
        if (header.pixel_types[i] == TINYEXR_PIXELTYPE_HALF) header.requested_pixel_types[i] = TINYEXR_PIXELTYPE_FLOAT;
    }
    const bool is_uint = header.pixel_types[chosen] == TINYEXR_PIXELTYPE_UINT;

    ExrImage image;
    err = nullptr;
    if (LoadEXRImageFromMemory(&image, &header, bytes.data(), bytes.size(), &err) != TINYEXR_SUCCESS) {
        InitEXRImage(&image); // tinyexr has already freed the image but leaves its pointers in place
        return fail(take_message(err, "Corrupt EXR pixel data"));
    }

    const std::size_t width = static_cast<std::size_t>(w), height = static_cast<std::size_t>(h);
    std::vector<float> pixels(width * height);
    auto copy_row = [&](const unsigned char* plane, std::size_t from, std::size_t to, std::size_t count) {
        if (is_uint) {
            const auto* src = reinterpret_cast<const uint32_t*>(plane) + from;
            for (std::size_t x = 0; x < count; ++x) pixels[to + x] = static_cast<float>(src[x]);
        } else {
            std::memcpy(pixels.data() + to, reinterpret_cast<const float*>(plane) + from, count * sizeof(float));
        }
    };
    if (image.images) {
        for (std::size_t y = 0; y < height; ++y) copy_row(image.images[chosen], y * width, y * width, width);
    } else if (image.tiles) {
        const std::size_t tile_w = static_cast<std::size_t>(header.tile_size_x), tile_h = static_cast<std::size_t>(header.tile_size_y);
        std::size_t covered = 0;
        for (int t = 0; t < image.num_tiles; ++t) {
            const EXRTile& tile = image.tiles[t];
            if (tile.offset_x < 0 || tile.offset_y < 0 || !tile.images) return fail("Corrupt EXR tile");
            const std::size_t x0 = static_cast<std::size_t>(tile.offset_x) * tile_w, y0 = static_cast<std::size_t>(tile.offset_y) * tile_h;
            if (x0 >= width || y0 >= height) return fail("Corrupt EXR tile");
            const std::size_t cols = std::min(tile_w, width - x0), rows = std::min(tile_h, height - y0);
            for (std::size_t y = 0; y < rows; ++y) copy_row(tile.images[chosen], y * tile_w, (y0 + y) * width + x0, cols);
            covered += cols * rows;
        }
        if (covered != pixels.size()) return fail("Incomplete tiled EXR file");
    } else {
        return fail("The EXR file has no pixels");
    }
    out_width = static_cast<uint32_t>(width);
    out_height = static_cast<uint32_t>(height);
    out_data = std::move(pixels);
    return true;
} catch (const std::exception&) { // tinyexr checks some reads with vector::at()
    if (error_out) *error_out = "Corrupt EXR file: " + path;
    return false;
}

bool read_heightfield_file(const std::string& path,
                           uint32_t& out_width,
                           uint32_t& out_height,
                           std::vector<float>& out_data,
                           std::string* error_out) {
    const std::string ext = detail::lower_extension(path);
    if (ext == ".exr") return read_exr_f32(path, out_width, out_height, out_data, error_out);
    if (ext == ".pfm") return read_pfm_f32(path, out_width, out_height, out_data, error_out);
    if (error_out) *error_out = "Unsupported heightfield extension (expected .exr or .pfm): " + path;
    return false;
}

} // namespace sx::io
