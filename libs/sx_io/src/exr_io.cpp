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
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace sx::io {

namespace {

std::string lower_ext(const std::string& path) {
    std::string ext = std::filesystem::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

bool read_pfm_f32(const std::string& path,
                  uint32_t& out_width,
                  uint32_t& out_height,
                  std::vector<float>& out_data,
                  std::string* error_out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error_out) *error_out = "Cannot open PFM file: " + path;
        return false;
    }
    std::string magic;
    in >> magic;
    if (magic != "Pf") {
        if (error_out) *error_out = "Only single-channel grayscale Pf PFM is supported: " + path;
        return false;
    }
    uint32_t w = 0, h = 0;
    float scale = -1.0f;
    in >> w >> h >> scale;
    in.get(); // consume single whitespace newline after scale
    if (!in || w == 0 || h == 0) {
        if (error_out) *error_out = "Invalid PFM header in: " + path;
        return false;
    }
    out_width = w;
    out_height = h;
    out_data.resize(static_cast<std::size_t>(w) * h);
    // PFM stores rows bottom-to-top.
    for (uint32_t y = 0; y < h; ++y) {
        const uint32_t dst_row = h - 1u - y;
        in.read(reinterpret_cast<char*>(out_data.data() + static_cast<std::size_t>(dst_row) * w),
                static_cast<std::streamsize>(w * sizeof(float)));
    }
    if (!in) {
        if (error_out) *error_out = "Truncated PFM pixel data in: " + path;
        return false;
    }
    return true;
}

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

    std::error_code ec;
    const std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }

    EXRHeader header;
    InitEXRHeader(&header);

    EXRImage image;
    InitEXRImage(&image);

    image.num_channels = 1;
    image.width = static_cast<int>(width);
    image.height = static_cast<int>(height);

    // Single 32-bit float channel "Y" (lossless for heightfields, masks, flowmaps in Shaderixel & UE).
    float* channel_ptr = const_cast<float*>(data);
    unsigned char* image_ptrs[1] = {reinterpret_cast<unsigned char*>(channel_ptr)};
    image.images = image_ptrs;

    header.num_channels = 1;
    EXRChannelInfo channel_info{};
    std::snprintf(channel_info.name, sizeof(channel_info.name), "Y");
    header.channels = &channel_info;

    int pixel_types[1] = {TINYEXR_PIXELTYPE_FLOAT};
    int requested_pixel_types[1] = {TINYEXR_PIXELTYPE_FLOAT};
    header.pixel_types = pixel_types;
    header.requested_pixel_types = requested_pixel_types;
    header.compression_type = TINYEXR_COMPRESSIONTYPE_ZIP;

    const char* err = nullptr;
    const int ret = SaveEXRImageToFile(&image, &header, path.c_str(), &err);
    if (ret != TINYEXR_SUCCESS) {
        if (error_out) *error_out = err ? std::string(err) : "SaveEXRImageToFile failed";
        FreeEXRErrorMessage(err);
        return false;
    }
    return true;
}

bool read_exr_f32(const std::string& path,
                  uint32_t& out_width,
                  uint32_t& out_height,
                  std::vector<float>& out_data,
                  std::string* error_out) {
    EXRVersion exr_version;
    if (ParseEXRVersionFromFile(&exr_version, path.c_str()) != TINYEXR_SUCCESS) {
        if (error_out) *error_out = "Invalid EXR file: " + path;
        return false;
    }

    EXRHeader exr_header;
    InitEXRHeader(&exr_header);
    const char* err = nullptr;
    if (ParseEXRHeaderFromFile(&exr_header, &exr_version, path.c_str(), &err) != TINYEXR_SUCCESS) {
        if (error_out) *error_out = err ? std::string(err) : "ParseEXRHeaderFromFile failed";
        FreeEXRErrorMessage(err);
        return false;
    }

    // Request float32 for all channels so HALF EXR files from Shaderixel/Unreal load seamlessly.
    for (int i = 0; i < exr_header.num_channels; ++i) {
        if (exr_header.pixel_types[i] == TINYEXR_PIXELTYPE_HALF) {
            exr_header.requested_pixel_types[i] = TINYEXR_PIXELTYPE_FLOAT;
        }
    }

    EXRImage exr_image;
    InitEXRImage(&exr_image);
    if (LoadEXRImageFromFile(&exr_image, &exr_header, path.c_str(), &err) != TINYEXR_SUCCESS) {
        if (error_out) *error_out = err ? std::string(err) : "LoadEXRImageFromFile failed";
        FreeEXRErrorMessage(err);
        FreeEXRHeader(&exr_header);
        return false;
    }

    // Pick channel priority: "Y", "R", or channel 0.
    int chosen = 0;
    for (int i = 0; i < exr_header.num_channels; ++i) {
        if (std::strcmp(exr_header.channels[i].name, "Y") == 0) {
            chosen = i;
            break;
        }
        if (std::strcmp(exr_header.channels[i].name, "R") == 0) {
            chosen = i;
        }
    }

    out_width = static_cast<uint32_t>(exr_image.width);
    out_height = static_cast<uint32_t>(exr_image.height);
    const std::size_t count = static_cast<std::size_t>(out_width) * out_height;
    out_data.resize(count);

    const float* src = reinterpret_cast<const float*>(exr_image.images[chosen]);
    std::memcpy(out_data.data(), src, count * sizeof(float));

    FreeEXRImage(&exr_image);
    FreeEXRHeader(&exr_header);
    return true;
}

bool read_heightfield_file(const std::string& path,
                           uint32_t& out_width,
                           uint32_t& out_height,
                           std::vector<float>& out_data,
                           std::string* error_out) {
    const std::string ext = lower_ext(path);
    if (ext == ".exr") {
        return read_exr_f32(path, out_width, out_height, out_data, error_out);
    }
    if (ext == ".pfm") {
        return read_pfm_f32(path, out_width, out_height, out_data, error_out);
    }
    if (error_out) *error_out = "Unsupported heightfield extension (expected .exr or .pfm): " + path;
    return false;
}

} // namespace sx::io
