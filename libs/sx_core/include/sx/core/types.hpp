#pragma once

#include <cmath>
#include <cstdint>
#include <string>

namespace sx {

struct Vec2f {
    float x = 0.0f;
    float y = 0.0f;
};

struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Vec3f operator+(const Vec3f& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3f operator-(const Vec3f& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3f operator*(float s) const { return {x * s, y * s, z * s}; }
};

struct Vec4f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};

// Macro world-scale coordinates in double precision (wraps CySkalyr float32 SIMD in local tile space).
struct WorldPos {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    Vec3f to_local(const WorldPos& tile_origin) const {
        return {
            static_cast<float>(x - tile_origin.x),
            static_cast<float>(y - tile_origin.y),
            static_cast<float>(z - tile_origin.z),
        };
    }
};

struct Bounds3f {
    Vec3f min_pt{0.0f, 0.0f, 0.0f};
    Vec3f max_pt{0.0f, 0.0f, 0.0f};
    bool valid = false;

    void expand(const Vec3f& p) {
        if (!valid) {
            min_pt = p;
            max_pt = p;
            valid = true;
            return;
        }
        if (p.x < min_pt.x) min_pt.x = p.x;
        if (p.y < min_pt.y) min_pt.y = p.y;
        if (p.z < min_pt.z) min_pt.z = p.z;
        if (p.x > max_pt.x) max_pt.x = p.x;
        if (p.y > max_pt.y) max_pt.y = p.y;
        if (p.z > max_pt.z) max_pt.z = p.z;
    }
};

inline Vec3f normalize(const Vec3f& v) {
    const float len = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    if (len <= 1e-8f) {
        return {0.0f, 1.0f, 0.0f};
    }
    return {v.x / len, v.y / len, v.z / len};
}

} // namespace sx
