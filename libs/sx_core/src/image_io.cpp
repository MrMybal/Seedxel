#include "sx/core/image_io.hpp"

#include "sx/core/file.hpp"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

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

    std::vector<uint8_t> png;
    if (!encode_png_rgba8(width, height, rgba, png)) {
        if (error_out) *error_out = "Cannot encode PNG image: " + path;
        return false;
    }
    return write_file(path, {reinterpret_cast<const char*>(png.data()), png.size()}, error_out);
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

    AtomicFile file;
    if (!file.open(path, error_out)) return false;
    file.write("Pf\n" + std::to_string(width) + " " + std::to_string(height) + "\n-1.0\n");
    // PFM rows are stored bottom-to-top.
    for (uint32_t y = height; y-- > 0;) file.write(data + static_cast<std::size_t>(y) * width, width * sizeof(float));
    return file.commit(error_out);
}

} // namespace sx
