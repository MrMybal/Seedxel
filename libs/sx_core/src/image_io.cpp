#include "sx/core/image_io.hpp"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <filesystem>
#include <fstream>

namespace sx {

bool write_png_rgba8(const std::string& path,
                     uint32_t width,
                     uint32_t height,
                     const uint8_t* rgba,
                     std::string* error_out) {
    if (!rgba || width == 0 || height == 0) {
        if (error_out) *error_out = "Invalid image dimensions or null pixel buffer";
        return false;
    }

    std::error_code ec;
    const std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }

    const int stride = static_cast<int>(width * 4u);
    const int ok = stbi_write_png(path.c_str(), static_cast<int>(width), static_cast<int>(height), 4, rgba, stride);
    if (!ok) {
        if (error_out) *error_out = "stbi_write_png failed for: " + path;
        return false;
    }
    return true;
}

bool encode_png_rgba8(uint32_t width,
                      uint32_t height,
                      const uint8_t* rgba,
                      std::vector<uint8_t>& out_png) {
    if (!rgba || width == 0 || height == 0) return false;
    out_png.clear();
    auto writer = [](void* ctx, void* data, int size) {
        auto* dst = static_cast<std::vector<uint8_t>*>(ctx);
        const auto* bytes = static_cast<const uint8_t*>(data);
        dst->insert(dst->end(), bytes, bytes + size);
    };
    const int stride = static_cast<int>(width * 4u);
    return stbi_write_png_to_func(writer, &out_png, static_cast<int>(width), static_cast<int>(height), 4, rgba, stride) != 0;
}

bool write_pfm_f32(const std::string& path,
                   uint32_t width,
                   uint32_t height,
                   const float* data,
                   std::string* error_out) {
    if (!data || width == 0 || height == 0) {
        if (error_out) *error_out = "Invalid heightfield dimensions or null buffer";
        return false;
    }

    std::error_code ec;
    const std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        if (error_out) *error_out = "Cannot open PFM output file: " + path;
        return false;
    }
    out << "Pf\n" << width << " " << height << "\n-1.0\n";
    // PFM rows are stored bottom-to-top.
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t src_row = height - 1u - y;
        out.write(reinterpret_cast<const char*>(data + static_cast<std::size_t>(src_row) * width),
                  static_cast<std::streamsize>(width * sizeof(float)));
    }
    return static_cast<bool>(out);
}

} // namespace sx
