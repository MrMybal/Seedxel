#pragma once

#include "sx/core/geometry.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace sx::io::detail {

inline constexpr uint32_t kNone = 0xFFFFFFFFu;

inline Vec3f cross(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float dot(const Vec3f& a, const Vec3f& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

// Unit vector of any non-zero length, however small (sx::normalize gives up below 1e-8); +Y for a null vector.
inline Vec3f unit_or_up(const Vec3f& v) {
    const double x = v.x, y = v.y, z = v.z;
    const double len = std::sqrt(x * x + y * y + z * z);
    if (!(len > 0.0)) return {0.0f, 1.0f, 0.0f};
    return {static_cast<float>(x / len), static_cast<float>(y / len), static_cast<float>(z / len)};
}

// Lower-case extension of a UTF-8 path, dot included, and its file name without extension.
std::string lower_extension(const std::string& path);
std::string file_stem(const std::string& path);

// False, with a message naming `format`, unless the mesh is a non-empty triangle list with valid indices.
bool check_mesh(const PolyMesh& mesh, const char* format, std::string* error_out);

// Appends the triangles of a simple planar polygon as indices into `corners`, winding kept. Concave outlines are
// cut by ear clipping.
void triangulate_polygon(const std::vector<Vec3f>& corners, std::vector<uint32_t>& out);

// Area-weighted vertex normals of an indexed triangle list.
std::vector<Vec3f> smooth_normals(const std::vector<Vec3f>& positions, const std::vector<uint32_t>& indices);

// A triangle list as mesh files describe it: every corner has its own index into each attribute.
struct CornerMesh {
    std::vector<Vec3f> positions;
    std::vector<Vec3f> normals;
    std::vector<Vec2f> uvs;
    std::vector<Vec3f> colors;
    // Three entries per triangle. An attribute list is either empty or as long as `position_index`; kNone marks a
    // corner without a value.
    std::vector<uint32_t> position_index;
    std::vector<uint32_t> normal_index;
    std::vector<uint32_t> uv_index;
    std::vector<uint32_t> color_index;
};

// Welds identical corners into an indexed mesh. Vertices keep the order of the file when it uses one index for all
// attributes, and are numbered by first use otherwise. Missing normals are computed: faces that
// meet at less than 60 degrees are smoothed together, sharper edges stay hard.
PolyMesh weld(CornerMesh&& corners);

} // namespace sx::io::detail
