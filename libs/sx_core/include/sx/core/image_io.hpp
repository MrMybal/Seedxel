#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sx {

// Saves tightly packed RGBA8 pixels (row-major top-to-bottom) to a PNG file.
bool write_png_rgba8(const std::string& path,
                     uint32_t width,
                     uint32_t height,
                     const uint8_t* rgba,
                     std::string* error_out = nullptr);

// Saves a 32-bit float heightfield as Portable FloatMap (.pfm) for lossless inspection/exchange.
bool write_pfm_f32(const std::string& path,
                   uint32_t width,
                   uint32_t height,
                   const float* data,
                   std::string* error_out = nullptr);

} // namespace sx
