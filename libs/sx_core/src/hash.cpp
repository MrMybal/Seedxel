#include "sx/core/hash.hpp"

#include <cstring>
#include <iomanip>
#include <sstream>

namespace sx {

namespace {
constexpr uint64_t kFnvOffset0 = 0xcbf29ce484222325ull;
constexpr uint64_t kFnvOffset1 = 0x84222325cbf29ce4ull;
constexpr uint64_t kFnvPrime = 0x100000001b3ull;

uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
} // namespace

std::string Hash128::to_hex() const {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << hi << std::setw(16) << lo;
    return oss.str();
}

Hasher::Hasher() : s0_(kFnvOffset0), s1_(kFnvOffset1) {}

void Hasher::update(const void* data, std::size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        s0_ ^= bytes[i];
        s0_ *= kFnvPrime;
        s1_ ^= static_cast<uint64_t>(bytes[i]) + 0x9e3779b97f4a7c15ull + (s0_ << 6) + (s0_ >> 2);
        s1_ = mix64(s1_);
    }
}

void Hasher::update(std::string_view text) {
    update_u64(static_cast<uint64_t>(text.size()));
    if (!text.empty()) {
        update(text.data(), text.size());
    }
}

void Hasher::update_u64(uint64_t value) {
    update(&value, sizeof(value));
}

void Hasher::update_f64(double value) {
    uint64_t bits = 0;
    if (value == 0.0) {
        value = 0.0; // Normalize -0.0 -> +0.0 for deterministic hashing.
    }
    std::memcpy(&bits, &value, sizeof(bits));
    update_u64(bits);
}

Hash128 Hasher::finalize() const {
    return {mix64(s0_ ^ 0x243f6a8885a308d3ull), mix64(s1_ ^ 0x13198a2e03707344ull)};
}

} // namespace sx
