#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace sx {

// Deterministic 128-bit content hash used for DAG caching and shader cache keys.
struct Hash128 {
    uint64_t lo = 0;
    uint64_t hi = 0;

    bool operator==(const Hash128& other) const = default;
    std::string to_hex() const;
};

class Hasher {
public:
    Hasher();
    void update(const void* data, std::size_t size);
    void update(std::string_view text);
    void update_u64(uint64_t value);
    void update_f64(double value);
    Hash128 finalize() const;

private:
    uint64_t s0_ = 0;
    uint64_t s1_ = 0;
};

// Stateless deterministic counter-based hash (cross-platform Windows/Linux & GPU parity).
inline uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline float hash_unit_f32(uint32_t seed, uint32_t index, uint32_t salt = 0u) {
    const uint32_t h = hash_u32(seed * 747796405u ^ index * 2891336453u ^ salt * 277803737u);
    return static_cast<float>(h & 0x00FFFFFFu) / 16777216.0f;
}

} // namespace sx
