#include "sx/core/tree_mesh.hpp"

#include "sx/core/hash.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace sx {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr float kGoldenAngle = 2.39996323f;

float dot3(const Vec3f& a, const Vec3f& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

Vec3f mix(const Vec3f& a, const Vec3f& b, float t) { return a + (b - a) * t; }

Vec3f any_perpendicular(const Vec3f& d) {
    return normalize(cross3(d, std::abs(d.y) < 0.9f ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f}));
}

// Sequential deterministic random numbers in [0, 1). Every stage of the tree owns a stream, so changing how
// many numbers one stage draws never reshuffles the others.
class Rng {
public:
    Rng(uint32_t seed, uint32_t stream) : seed_(seed), stream_(stream) {}
    float unit() { return hash_unit_f32(seed_, stream_, counter_++); }
    float range(float lo, float hi) { return lo + (hi - lo) * unit(); }
    float signed_unit() { return unit() * 2.0f - 1.0f; }

private:
    uint32_t seed_;
    uint32_t stream_;
    uint32_t counter_ = 0;
};

enum class LeafShape { Broad, Needle, Scale };

struct Species {
    // Skeleton
    int stems = 1;
    float trunk_radius = 0.026f;     // Fraction of the height, at breast height
    float clear_height = 0.28f;      // Fraction of the height free of branches
    float trunk_top = 0.86f;         // Height reached by the wood of the trunk
    float sway = 0.035f;             // Sideways bend of the trunk, fraction of the height
    int primaries = 19;
    float elevation_low = 0.35f;     // Rise angle (radians) of the lowest and highest primary branches
    float elevation_high = 1.05f;
    float curl = 0.35f;              // > 0: branches turn up towards their tip, < 0: they droop
    int secondaries = 4;             // Per primary branch
    int twigs = 1;                   // Per secondary branch
    float spread = 0.80f;            // Angle between a branch and its children
    // Foliage
    LeafShape leaf = LeafShape::Broad;
    int leaves = 2300;               // At lod 0
    float leaf_size = 0.105f;        // Length of one leaf spray, fraction of the crown radius
    float leaf_scatter = 0.22f;      // Distance of the leaves to their twig, fraction of the crown radius
    std::array<Vec3f, 3> leaf_colors{};
    Vec3f bark{0.30f, 0.23f, 0.16f};
    bool birch_bark = false;
};

Species species_of(const std::string& name) {
    Species s; // The defaults describe an oak
    s.leaf_colors = {Vec3f{0.13f, 0.26f, 0.07f}, Vec3f{0.19f, 0.35f, 0.10f}, Vec3f{0.28f, 0.42f, 0.13f}};
    if (name == "autumn_maple") {
        s.trunk_radius = 0.022f; s.clear_height = 0.24f; s.sway = 0.025f;
        s.primaries = 20; s.elevation_low = 0.45f; s.elevation_high = 1.15f; s.curl = 0.25f;
        s.leaf_colors = {Vec3f{0.62f, 0.13f, 0.04f}, Vec3f{0.80f, 0.32f, 0.05f}, Vec3f{0.86f, 0.55f, 0.10f}};
        s.bark = {0.27f, 0.23f, 0.20f};
    } else if (name == "birch") {
        s.trunk_radius = 0.013f; s.clear_height = 0.22f; s.trunk_top = 0.93f; s.sway = 0.03f;
        s.primaries = 26; s.elevation_low = 0.75f; s.elevation_high = 1.15f; s.curl = -0.75f;
        s.secondaries = 3; s.twigs = 1; s.spread = 0.6f;
        s.leaves = 2250; s.leaf_size = 0.105f; s.leaf_scatter = 0.17f;
        s.leaf_colors = {Vec3f{0.24f, 0.38f, 0.09f}, Vec3f{0.36f, 0.49f, 0.14f}, Vec3f{0.50f, 0.56f, 0.18f}};
        s.bark = {0.80f, 0.79f, 0.74f};
        s.birch_bark = true;
    } else if (name == "pine") {
        s.trunk_radius = 0.016f; s.clear_height = 0.10f; s.trunk_top = 0.985f; s.sway = 0.008f;
        s.primaries = 62; s.elevation_low = -0.10f; s.elevation_high = 0.65f; s.curl = -0.30f;
        s.secondaries = 0; s.twigs = 0;
        s.leaf = LeafShape::Needle; s.leaves = 2700; s.leaf_size = 0.21f; s.leaf_scatter = 0.02f;
        s.leaf_colors = {Vec3f{0.05f, 0.14f, 0.07f}, Vec3f{0.08f, 0.20f, 0.09f}, Vec3f{0.13f, 0.27f, 0.12f}};
        s.bark = {0.28f, 0.19f, 0.13f};
    } else if (name == "cypress") {
        s.trunk_radius = 0.013f; s.clear_height = 0.05f; s.trunk_top = 0.95f; s.sway = 0.006f;
        s.primaries = 46; s.elevation_low = 1.05f; s.elevation_high = 1.30f; s.curl = 0.10f;
        s.secondaries = 0; s.twigs = 0;
        s.leaf = LeafShape::Scale; s.leaves = 3000; s.leaf_size = 0.34f; s.leaf_scatter = 0.16f;
        s.leaf_colors = {Vec3f{0.05f, 0.13f, 0.06f}, Vec3f{0.08f, 0.18f, 0.08f}, Vec3f{0.12f, 0.24f, 0.10f}};
        s.bark = {0.30f, 0.23f, 0.18f};
    } else if (name == "bush") {
        s.stems = 7;
        s.trunk_radius = 0.016f; s.clear_height = 0.10f; s.trunk_top = 0.84f; s.sway = 0.05f;
        s.primaries = 4; s.elevation_low = 0.35f; s.elevation_high = 1.0f; s.curl = 0.3f;
        s.secondaries = 3; s.twigs = 0;
        s.leaves = 2300; s.leaf_size = 0.13f; s.leaf_scatter = 0.17f;
        s.leaf_colors = {Vec3f{0.12f, 0.24f, 0.07f}, Vec3f{0.18f, 0.32f, 0.10f}, Vec3f{0.26f, 0.39f, 0.13f}};
        s.bark = {0.28f, 0.22f, 0.15f};
    }
    return s;
}

// Crown radius (0..1) at the relative crown height t (0 = lowest branch, 1 = top).
float envelope(const std::string& species, float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    if (species == "pine") return std::max(0.02f, std::min(1.0f, 0.75f + t * 2.5f) * std::pow(1.0f - t, 0.85f));
    if (species == "cypress") return std::max(0.05f, std::pow(std::sin(kPi * std::pow(t * 0.94f + 0.06f, 0.62f)), 0.70f));
    if (species == "birch") return std::max(0.12f, std::pow(std::sin(kPi * std::pow(t * 0.90f + 0.08f, 0.80f)), 0.75f));
    if (species == "bush") return std::max(0.15f, std::sqrt(std::max(0.0f, 1.0f - t * t * 0.96f)));
    // Broad dome: widest a little below the middle.
    const float d = (t - 0.40f) / (t < 0.40f ? 0.52f : 0.63f);
    return std::max(0.15f, std::sqrt(std::max(0.0f, 1.0f - d * d)));
}

struct Limb {
    std::vector<Vec3f> points;
    std::vector<float> radii;
    int level = 0;         // 0 = trunk, 1 = primary branch, 2 = secondary, 3 = twig
    bool root_flare = false;
    bool blunt_end = false; // Broken or cut: closed by a flat cap instead of a point
};

Vec3f point_on(const Limb& limb, float s) {
    const float f = std::clamp(s, 0.0f, 1.0f) * static_cast<float>(limb.points.size() - 1u);
    const std::size_t i = std::min(limb.points.size() - 2u, static_cast<std::size_t>(f));
    return mix(limb.points[i], limb.points[i + 1u], f - static_cast<float>(i));
}

float radius_on(const Limb& limb, float s) {
    const float f = std::clamp(s, 0.0f, 1.0f) * static_cast<float>(limb.radii.size() - 1u);
    const std::size_t i = std::min(limb.radii.size() - 2u, static_cast<std::size_t>(f));
    return limb.radii[i] + (limb.radii[i + 1u] - limb.radii[i]) * (f - static_cast<float>(i));
}

Vec3f direction_on(const Limb& limb, float s) {
    const float f = std::clamp(s, 0.0f, 1.0f) * static_cast<float>(limb.points.size() - 1u);
    const std::size_t i = std::min(limb.points.size() - 2u, static_cast<std::size_t>(f));
    return normalize(limb.points[i + 1u] - limb.points[i]);
}

// A branch of the given length that leaves `from` along `dir` and bends towards the sky (curl > 0) or the ground.
Limb grow_branch(const Vec3f& from, const Vec3f& dir, float length, float radius, float curl, int segments, int level, Rng& rng) {
    Limb limb;
    limb.level = level;
    Vec3f p = from;
    Vec3f d = dir;
    const float step = length / static_cast<float>(segments);
    const float wobble = 0.16f;
    limb.points.push_back(p);
    limb.radii.push_back(radius);
    for (int i = 1; i <= segments; ++i) {
        const float s = static_cast<float>(i) / static_cast<float>(segments);
        d = normalize(d + Vec3f{rng.signed_unit() * wobble, curl / static_cast<float>(segments) * 1.6f + rng.signed_unit() * wobble * 0.6f,
                                rng.signed_unit() * wobble});
        p = p + d * step;
        limb.points.push_back(p);
        limb.radii.push_back(radius * std::max(0.12f, 1.0f - 0.88f * std::pow(s, 0.9f)));
    }
    return limb;
}

struct MeshBuilder {
    std::vector<Vec3f> pos, nrm, col;
    std::vector<Vec2f> uvs;
    std::vector<uint32_t> idx;

    uint32_t add(const Vec3f& p, const Vec3f& n, const Vec2f& uv, const Vec3f& c) {
        pos.push_back(p); nrm.push_back(n); uvs.push_back(uv); col.push_back(c);
        return static_cast<uint32_t>(pos.size() - 1u);
    }
    void tri(uint32_t a, uint32_t b, uint32_t c) { idx.push_back(a); idx.push_back(b); idx.push_back(c); }
};

struct BarkStyle {
    Vec3f color;
    bool birch = false;
    uint32_t seed = 0;
};

Vec3f bark_color(const BarkStyle& bark, int level, uint32_t ring, uint32_t side) {
    const float n = hash_unit_f32(bark.seed ^ 0x51u, ring * 31u + static_cast<uint32_t>(level), side);
    if (bark.birch && level == 0) {
        // Peeling dark scars around a white trunk.
        const bool scar = hash_unit_f32(bark.seed ^ 0x77u, ring, side / 2u) > 0.80f;
        return scar ? Vec3f{0.13f, 0.12f, 0.11f} : bark.color * (0.88f + 0.14f * n);
    }
    const Vec3f base = bark.birch ? Vec3f{0.33f, 0.27f, 0.23f} : bark.color;
    return base * ((level == 0 ? 0.80f : 0.92f) + 0.26f * n);
}

// Skins a limb with `sides` faces, keeping one point out of `stride` (both ends always stay).
void skin_limb(MeshBuilder& mb, const Limb& limb, int sides, std::size_t stride, const BarkStyle& bark) {
    std::vector<std::size_t> keep;
    for (std::size_t i = 0; i < limb.points.size(); i += stride) keep.push_back(i);
    if (keep.back() + 1u != limb.points.size()) keep.push_back(limb.points.size() - 1u);
    const std::size_t rings = keep.size();
    const auto row = static_cast<uint32_t>(sides + 1);

    Vec3f u = any_perpendicular(normalize(limb.points[keep[1]] - limb.points[keep[0]]));
    const uint32_t base = static_cast<uint32_t>(mb.pos.size());
    float along = 0.0f;
    Vec3f tangent{0.0f, 1.0f, 0.0f};
    for (std::size_t r = 0; r < rings; ++r) {
        const Vec3f& p = limb.points[keep[r]];
        const Vec3f& before = limb.points[keep[r > 0 ? r - 1u : 0u]];
        const Vec3f& after = limb.points[keep[std::min(rings - 1u, r + 1u)]];
        tangent = r == 0 && limb.level == 0 ? Vec3f{0.0f, 1.0f, 0.0f} : normalize(after - before); // Trunks meet the ground flat
        u = normalize(u - tangent * dot3(u, tangent)); // Parallel transport: the section never twists
        const Vec3f v = cross3(tangent, u);
        const Vec3f span = after - before;
        const float run = std::max(1e-5f, std::sqrt(dot3(span, span)));
        const float slope = (limb.radii[keep[r > 0 ? r - 1u : 0u]] - limb.radii[keep[std::min(rings - 1u, r + 1u)]]) / run;
        if (r > 0) {
            const Vec3f step = p - before;
            along += std::sqrt(dot3(step, step));
        }
        const bool pointed = r + 1u == rings && !limb.blunt_end;
        for (int k = 0; k <= sides; ++k) {
            const int kk = k % sides;
            const float a = kTwoPi * static_cast<float>(kk) / static_cast<float>(sides);
            const Vec3f radial = u * std::cos(a) + v * std::sin(a);
            float radius = pointed ? limb.radii[keep[r]] * 0.15f : limb.radii[keep[r]];
            if (limb.root_flare) {
                // Buttress roots: five lobes that fade out above the ground.
                const float lobe = 0.5f + 0.5f * std::cos(5.0f * a + static_cast<float>(bark.seed % 7u));
                radius *= 1.0f + (0.35f + 0.75f * lobe) * std::exp(-along / std::max(1e-4f, limb.radii[0] * 1.8f));
            }
            mb.add(p + radial * radius, normalize(radial + tangent * slope),
                   {static_cast<float>(k) / static_cast<float>(sides), along},
                   bark_color(bark, limb.level, static_cast<uint32_t>(r), static_cast<uint32_t>(kk)));
        }
    }
    for (std::size_t r = 0; r + 1u < rings; ++r) {
        for (int k = 0; k < sides; ++k) {
            const uint32_t a = base + static_cast<uint32_t>(r) * row + static_cast<uint32_t>(k);
            const uint32_t b = a + row;
            mb.tri(a, a + 1u, b + 1u);
            mb.tri(a, b + 1u, b);
        }
    }
    // Tip: a cone for a living twig, a pale flat section for a broken or sawn one.
    const uint32_t last = base + static_cast<uint32_t>(rings - 1u) * row;
    const Vec3f end = limb.points[keep.back()];
    const Vec3f wood{0.58f, 0.46f, 0.30f};
    if (limb.blunt_end) {
        const uint32_t centre = mb.add(end, tangent, {0.5f, 0.5f}, wood * 0.85f);
        const auto rim = static_cast<uint32_t>(mb.pos.size());
        for (int k = 0; k < sides; ++k) {
            const float a = kTwoPi * static_cast<float>(k) / static_cast<float>(sides);
            mb.add(mb.pos[last + static_cast<uint32_t>(k)], tangent, {0.5f + 0.5f * std::cos(a), 0.5f + 0.5f * std::sin(a)}, wood);
        }
        for (int k = 0; k < sides; ++k) mb.tri(centre, rim + static_cast<uint32_t>(k), rim + static_cast<uint32_t>((k + 1) % sides));
    } else {
        const uint32_t apex = mb.add(end + tangent * (limb.radii.back() * 0.5f), tangent, {0.5f, along}, mb.col[last]);
        for (int k = 0; k < sides; ++k) mb.tri(last + static_cast<uint32_t>(k), last + static_cast<uint32_t>(k) + 1u, apex);
    }
}

struct Leaf {
    Vec3f center;
    Vec3f along;    // Unit direction of the leaf axis
    Vec3f outward;  // Unit direction away from the heart of the crown
    float size = 0.3f;
    float light = 1.0f; // 0 = heart of the crown, 1 = its surface
    uint32_t id = 0;
};

// One leaf spray: a pointed quad creased along its axis, facing away from the heart of the crown.
void add_leaf(MeshBuilder& mb, const Leaf& leaf, const Species& sp, float grow) {
    const float width = sp.leaf == LeafShape::Needle ? 0.42f : (sp.leaf == LeafShape::Scale ? 0.42f : 0.66f);
    const float half = 0.5f * leaf.size * grow;
    Vec3f side = cross3(leaf.along, leaf.outward);
    side = dot3(side, side) > 1e-6f ? normalize(side) : any_perpendicular(leaf.along);
    // A random roll about the leaf axis, small enough to keep the front of the leaf outside.
    const float roll = (hash_unit_f32(leaf.id, 3u, 0x1eafu) - 0.5f) * 1.9f;
    const Vec3f up = cross3(side, leaf.along);
    side = normalize(side * std::cos(roll) + up * std::sin(roll));
    Vec3f face = normalize(cross3(side, leaf.along));
    if (dot3(face, leaf.outward) < 0.0f) { side = side * -1.0f; face = face * -1.0f; }

    const float pick = hash_unit_f32(leaf.id, 5u, 0x1eafu) * 1.999f;
    const auto ci = static_cast<std::size_t>(pick);
    const Vec3f hue = mix(sp.leaf_colors[ci], sp.leaf_colors[ci + 1u], pick - static_cast<float>(ci));
    const Vec3f color = hue * (0.50f + 0.55f * leaf.light + 0.12f * (hash_unit_f32(leaf.id, 7u, 0x1eafu) - 0.5f));
    // Shading normal: mostly the crown surface, so the foliage reads as one lit volume.
    const Vec3f n = normalize(leaf.outward * 0.75f + face * 0.5f);

    const Vec3f belly = leaf.center - leaf.along * (half * 0.1f);
    const Vec3f lift = face * (half * 0.18f);
    const uint32_t root = mb.add(leaf.center - leaf.along * half, n, {0.5f, 0.0f}, color * 0.85f);
    const uint32_t right = mb.add(belly + side * (half * width) - lift, normalize(n + side * 0.25f), {1.0f, 0.45f}, color);
    const uint32_t tip = mb.add(leaf.center + leaf.along * half - lift, n, {0.5f, 1.0f}, color * 1.08f);
    const uint32_t left = mb.add(belly - side * (half * width) - lift, normalize(n - side * 0.25f), {0.0f, 0.45f}, color);
    mb.tri(root, right, tip);
    mb.tri(root, tip, left);
}

// A closed, slightly lumpy ellipsoid: far foliage.
void add_foliage_blob(MeshBuilder& mb, const Vec3f& center, const Vec3f& radius, const Species& sp, int rings, int segs, uint32_t seed) {
    const auto base = static_cast<uint32_t>(mb.pos.size());
    const auto emit = [&](float phi, float th, uint32_t key) {
        const Vec3f dir{std::sin(phi) * std::cos(th), -std::cos(phi), std::sin(phi) * std::sin(th)};
        const float lump = 0.86f + 0.22f * hash_unit_f32(seed, key, 91u);
        const float shade = 0.72f + 0.30f * (dir.y * 0.5f + 0.5f) + 0.10f * (hash_unit_f32(seed, key, 92u) - 0.5f);
        mb.add({center.x + dir.x * radius.x * lump, std::max(0.0f, center.y + dir.y * radius.y * lump), center.z + dir.z * radius.z * lump},
               normalize({dir.x / radius.x, dir.y / radius.y, dir.z / radius.z}),
               {th / kTwoPi, phi / kPi}, sp.leaf_colors[1] * shade);
    };
    emit(0.0f, 0.0f, 0u);
    for (int r = 1; r < rings; ++r) {
        for (int s = 0; s < segs; ++s) {
            emit(kPi * static_cast<float>(r) / static_cast<float>(rings),
                 kTwoPi * (static_cast<float>(s) + 0.5f * static_cast<float>(r % 2)) / static_cast<float>(segs),
                 static_cast<uint32_t>(r * 64 + s + 1));
        }
    }
    emit(kPi, 0.0f, 9999u);
    const auto ring = [&](int r, int s) { return base + 1u + static_cast<uint32_t>((r - 1) * segs + s % segs); };
    const uint32_t top = static_cast<uint32_t>(mb.pos.size() - 1u);
    for (int s = 0; s < segs; ++s) {
        mb.tri(base, ring(1, s), ring(1, s + 1));
        mb.tri(top, ring(rings - 1, s + 1), ring(rings - 1, s));
    }
    for (int r = 1; r + 1 < rings; ++r) {
        for (int s = 0; s < segs; ++s) {
            // Odd rings are turned by half a segment: pick the diagonal that follows the offset.
            if (r % 2 == 1) {
                mb.tri(ring(r, s), ring(r + 1, s + 1), ring(r, s + 1));
                mb.tri(ring(r, s), ring(r + 1, s), ring(r + 1, s + 1));
            } else {
                mb.tri(ring(r, s), ring(r + 1, s), ring(r, s + 1));
                mb.tri(ring(r, s + 1), ring(r + 1, s), ring(r + 1, s + 1));
            }
        }
    }
}

Limb grow_stump(float height, float radius, Rng& rng) {
    Limb limb;
    limb.root_flare = true;
    limb.blunt_end = true;
    const Vec3f lean{rng.signed_unit() * 0.06f, 0.0f, rng.signed_unit() * 0.06f};
    for (int i = 0; i <= 4; ++i) {
        const float s = static_cast<float>(i) / 4.0f;
        limb.points.push_back({lean.x * height * s, height * s, lean.z * height * s});
        limb.radii.push_back(radius * (1.12f - 0.12f * s));
    }
    return limb;
}

} // namespace

std::shared_ptr<const PolyMesh> build_tree_mesh(const TreeMeshParams& p) {
    const Species sp = species_of(p.species);
    const uint32_t lod = std::min(p.lod, 3u);
    const float height = std::isfinite(p.height_m) ? std::max(0.2f, p.height_m) : 12.0f;
    const float crown_r = std::isfinite(p.crown_radius_m) ? std::max(0.1f, p.crown_radius_m) : 4.0f;
    const uint32_t seed = hash_u32(p.seed ^ 0x7ee5u);
    const bool leafless = p.dead || p.stump;

    BarkStyle bark{sp.bark, sp.birch_bark, seed};
    if (p.dead) bark = {{0.42f, 0.39f, 0.35f}, false, seed}; // Weathered grey wood
    MeshBuilder mb;

    // ---- Skeleton: the same at every lod, so the levels swap without a jump ----
    const float trunk_r = height * sp.trunk_radius;
    std::vector<Limb> limbs;
    std::vector<uint32_t> carriers; // Limbs that hold leaves
    const float crown_y0 = height * sp.clear_height;
    const float crown_h = height - crown_y0;
    const auto crown_t = [&](float y) { return (y - crown_y0) / crown_h; };

    if (p.stump) {
        Rng rng(seed, 1u);
        limbs.push_back(grow_stump(height * 0.1f, std::max(0.02f, trunk_r * 1.15f), rng));
    } else {
        for (int stem = 0; stem < sp.stems; ++stem) {
            Rng rng(seed, 10u + static_cast<uint32_t>(stem));
            Limb trunk;
            trunk.root_flare = sp.stems == 1;
            const float stem_angle = static_cast<float>(stem) * kGoldenAngle + rng.unit();
            const float stem_out = sp.stems == 1 ? 0.0f : crown_r * (0.18f + 0.42f * std::sqrt(static_cast<float>(stem) / static_cast<float>(sp.stems)));
            const float bend_a = rng.range(0.0f, kTwoPi), bend_b = rng.range(0.0f, kTwoPi);
            const float stem_h = height * sp.trunk_top * (sp.stems == 1 ? 1.0f : rng.range(0.72f, 1.0f));
            const int segments = sp.stems == 1 ? 14 : 6;
            for (int i = 0; i <= segments; ++i) {
                const float s = static_cast<float>(i) / static_cast<float>(segments);
                const float sway = height * sp.sway;
                const float b1 = std::sin(s * kPi * 1.1f), b2 = std::sin(s * kPi * 2.3f) * 0.45f;
                trunk.points.push_back({std::cos(stem_angle) * stem_out * (0.12f + s) + sway * (std::cos(bend_a) * b1 + std::cos(bend_b) * b2),
                                        stem_h * s,
                                        std::sin(stem_angle) * stem_out * (0.12f + s) + sway * (std::sin(bend_a) * b1 + std::sin(bend_b) * b2)});
                trunk.radii.push_back(trunk_r * std::max(0.10f, std::pow(1.0f - s * 0.93f, 0.85f)));
            }
            trunk.points.front() = {trunk.points.front().x, 0.0f, trunk.points.front().z};
            const float keep = p.dead ? rng.range(0.80f, 1.0f) : 1.0f;
            if (keep < 0.97f) {
                trunk.points.back() = point_on(trunk, keep);
                trunk.blunt_end = true;
            }

            limbs.push_back(trunk);
            for (int b = 0; b < sp.primaries; ++b) {
                const float f = (static_cast<float>(b) + 0.5f) / static_cast<float>(sp.primaries);
                const float s0 = sp.clear_height / sp.trunk_top;
                const float s = std::min(0.985f, s0 + (1.0f - s0) * std::pow(f, sp.leaf == LeafShape::Broad ? 1.0f : 0.92f) + rng.signed_unit() * 0.015f);
                const Vec3f from = point_on(trunk, s);
                const float azimuth = static_cast<float>(b) * kGoldenAngle + stem_angle + rng.signed_unit() * 0.35f;
                const float elevation = sp.elevation_low + (sp.elevation_high - sp.elevation_low) * f + rng.signed_unit() * 0.12f;
                const Vec3f dir{std::cos(azimuth) * std::cos(elevation), std::sin(elevation), std::sin(azimuth) * std::cos(elevation)};
                // Long enough to touch the crown envelope where the branch ends.
                const float rise = std::sin(elevation);
                float length = crown_r * 0.5f;
                for (int it = 0; it < 4; ++it) {
                    const float end_t = crown_t(from.y + rise * length);
                    const float reach = envelope(p.species, end_t) * crown_r * (sp.stems == 1 ? 0.90f : 0.55f);
                    length = std::clamp(reach / std::max(0.25f, std::cos(elevation)), crown_r * 0.06f, height * 0.75f);
                    if (rise > 0.0f) length = std::min(length, std::max(crown_r * 0.06f, (height * 0.99f - from.y) / rise));
                }
                length *= rng.range(0.86f, 1.0f);
                const float radius = std::min(radius_on(trunk, s) * 0.62f, length * (sp.leaf == LeafShape::Broad ? 0.045f : 0.022f));
                Limb primary = grow_branch(from, dir, length, radius, sp.curl, 6, 1, rng);
                if (p.dead) {
                    if (rng.unit() < 0.28f) continue; // Fallen branch
                    if (rng.unit() < 0.60f) {
                        const float cut = rng.range(0.25f, 0.80f);
                        const auto n = std::max<std::size_t>(2u, static_cast<std::size_t>(cut * 6.0f) + 1u);
                        primary.points.resize(n);
                        primary.radii.resize(n);
                        primary.blunt_end = true;
                    }
                }
                const auto primary_id = static_cast<uint32_t>(limbs.size());
                limbs.push_back(primary);
                if (sp.secondaries == 0) carriers.push_back(primary_id);
                for (int c = 0; c < sp.secondaries; ++c) {
                    const float cs = 0.28f + 0.70f * (static_cast<float>(c) + rng.range(0.2f, 0.8f)) / static_cast<float>(sp.secondaries);
                    const Vec3f d0 = direction_on(primary, cs);
                    const Vec3f lateral = any_perpendicular(d0);
                    const float turn = (c % 2 == 0 ? 0.0f : kPi) + rng.signed_unit() * 0.8f;
                    const Vec3f away = lateral * std::cos(turn) + cross3(d0, lateral) * std::sin(turn);
                    const Vec3f d1 = normalize(d0 * std::cos(sp.spread) + away * std::sin(sp.spread) + Vec3f{0.0f, sp.curl * 0.25f, 0.0f});
                    const float len2 = length * rng.range(0.34f, 0.52f) * (1.15f - 0.5f * cs);
                    Limb secondary = grow_branch(point_on(primary, cs), d1, len2, radius_on(primary, cs) * 0.60f, sp.curl, 3, 2, rng);
                    if (p.dead && rng.unit() < 0.45f) continue;
                    const auto secondary_id = static_cast<uint32_t>(limbs.size());
                    limbs.push_back(secondary);
                    carriers.push_back(secondary_id);
                    for (int w = 0; w < sp.twigs; ++w) {
                        const float ws = 0.45f + 0.5f * (static_cast<float>(w) + rng.unit()) / static_cast<float>(sp.twigs);
                        const Vec3f e0 = direction_on(secondary, ws);
                        const Vec3f e1 = normalize(e0 + Vec3f{rng.signed_unit(), rng.signed_unit() * 0.6f + sp.curl * 0.4f, rng.signed_unit()} * 0.9f);
                        const Limb twig = grow_branch(point_on(secondary, ws), e1, len2 * rng.range(0.40f, 0.65f),
                                                      radius_on(secondary, ws) * 0.6f, sp.curl, 2, 3, rng);
                        if (p.dead && rng.unit() < 0.5f) continue;
                        carriers.push_back(static_cast<uint32_t>(limbs.size()));
                        limbs.push_back(twig);
                    }
                }
            }
        }
    }

    // ---- Wood ----
    struct Skin { int sides; std::size_t stride; };
    static constexpr Skin kSkins[4][4] = {
        {{12, 1}, {6, 1}, {4, 1}, {3, 1}},
        {{8, 2}, {4, 2}, {3, 3}, {0, 1}},
        {{6, 3}, {3, 3}, {0, 1}, {0, 1}},
        {{4, 7}, {0, 1}, {0, 1}, {0, 1}},
    };
    const bool many_limbs = sp.primaries * sp.stems > 40; // Conifers: thin branches hidden in the needles
    for (const Limb& limb : limbs) {
        Skin skin = kSkins[lod][std::min(limb.level, 3)];
        if (limb.level == 1 && many_limbs) skin = lod == 0 ? Skin{4, 2} : (lod == 1 ? Skin{3, 6} : Skin{0, 1});
        if (limb.level == 0 && sp.stems > 1) skin = lod == 0 ? Skin{6, 1} : (lod == 1 ? Skin{4, 2} : Skin{3, 6});
        if (p.dead && lod == 3u && limb.level == 1) skin = {3, 6};    // The bare branches are the silhouette
        if (p.dead && lod == 2u && limb.level == 2) skin = {3, 3};
        if (skin.sides < 3) continue;
        skin_limb(mb, limb, skin.sides, skin.stride, bark);
    }

    // ---- Foliage ----
    if (!leafless && lod == 3u) {
        // A stack of closed volumes following the crown envelope.
        const int stack = sp.leaf == LeafShape::Broad ? 1 : 3;
        const int satellites = sp.leaf == LeafShape::Broad ? 4 : 0;
        for (int i = 0; i < stack; ++i) {
            const float t0 = static_cast<float>(i) / static_cast<float>(stack), t1 = static_cast<float>(i + 1) / static_cast<float>(stack);
            const float tm = stack == 1 ? 0.45f : t0 + 0.18f;
            const float rr = crown_r * envelope(p.species, tm) * (satellites > 0 ? 0.80f : 1.0f);
            const float cy = crown_y0 + crown_h * (stack == 1 ? 0.52f : 0.5f * (t0 + t1));
            const float hh = crown_h * (stack == 1 ? 0.47f : 0.5f * (t1 - t0) * 1.35f);
            add_foliage_blob(mb, {0.0f, std::min(cy, height - hh * 0.95f), 0.0f}, {rr, hh, rr}, sp, 5, 7, seed + static_cast<uint32_t>(i));
        }
        for (int i = 0; i < satellites; ++i) {
            const float a = static_cast<float>(i) * kGoldenAngle * 1.7f + hash_unit_f32(seed, 71u, static_cast<uint32_t>(i));
            const float rr = crown_r * 0.46f;
            const float cy = crown_y0 + crown_h * (0.30f + 0.34f * hash_unit_f32(seed, 72u, static_cast<uint32_t>(i)));
            add_foliage_blob(mb, {std::cos(a) * (crown_r - rr), cy, std::sin(a) * (crown_r - rr)}, {rr, std::min(rr, crown_h * 0.3f), rr},
                             sp, 4, 6, seed + 100u + static_cast<uint32_t>(i));
        }
    } else if (!leafless && !carriers.empty()) {
        // Lower levels keep one leaf out of `skip` and grow it so the crown stays as dense.
        static constexpr int kSkip[3] = {1, 4, 11};
        static constexpr float kGrow[3] = {1.0f, 1.85f, 2.9f};
        const Vec3f heart{0.0f, crown_y0 + crown_h * 0.42f, 0.0f};
        for (int i = 0; i < sp.leaves; i += kSkip[lod]) {
            const auto key = static_cast<uint32_t>(i);
            const Limb& limb = limbs[carriers[key % carriers.size()]];
            const auto h = [&](uint32_t channel) { return hash_unit_f32(seed ^ 0xf01au, key, channel); };
            const float s = sp.leaf == LeafShape::Broad ? 0.35f + 0.65f * h(1u) : 0.12f + 0.88f * std::sqrt(h(1u));
            const Vec3f on = point_on(limb, s);
            const Vec3f dir = direction_on(limb, s);
            const Vec3f jitter{h(2u) * 2.0f - 1.0f, h(3u) * 2.0f - 1.0f, h(4u) * 2.0f - 1.0f};
            Leaf leaf;
            leaf.id = hash_u32(seed + key * 2654435761u);
            leaf.size = crown_r * sp.leaf_size * (0.75f + 0.5f * h(5u));
            if (sp.leaf == LeafShape::Broad) leaf.size *= 1.45f;
            leaf.center = on + jitter * (crown_r * sp.leaf_scatter);
            if (sp.leaf == LeafShape::Needle) {
                // Flat sprays on both sides of the branch, shorter towards its tip.
                const Vec3f lateral = normalize(cross3(dir, {0.0f, 1.0f, 0.0f}));
                const float sidewards = key / carriers.size() % 2u == 0u ? 1.0f : -1.0f;
                leaf.along = normalize(dir * 0.75f + lateral * (sidewards * (0.35f + 0.55f * h(6u))) + Vec3f{0.0f, -0.18f - 0.22f * h(7u), 0.0f});
                leaf.size *= 1.25f - 0.55f * s;
                leaf.center = leaf.center + leaf.along * (leaf.size * 0.45f);
                leaf.outward = normalize(Vec3f{on.x, 0.0f, on.z} * (0.35f / crown_r) + Vec3f{0.0f, 1.0f, 0.0f} + jitter * 0.25f);
            } else if (sp.leaf == LeafShape::Scale) {
                const Vec3f radial = normalize(Vec3f{leaf.center.x, crown_r * 0.12f, leaf.center.z});
                leaf.along = normalize(Vec3f{0.0f, 1.0f, 0.0f} + radial * 0.35f + jitter * 0.25f);
                leaf.outward = radial;
            } else {
                const Vec3f from_heart{leaf.center.x / crown_r, (leaf.center.y - heart.y) / crown_h * 1.6f, leaf.center.z / crown_r};
                leaf.outward = normalize(from_heart + jitter * 0.22f + Vec3f{0.0f, 0.18f, 0.0f});
                leaf.along = normalize(dir * 0.5f + jitter * 0.9f + Vec3f{0.0f, -0.25f, 0.0f});
            }
            // Pull stray leaves back inside the crown envelope.
            const float radius = std::sqrt(leaf.center.x * leaf.center.x + leaf.center.z * leaf.center.z);
            const float limit = crown_r * envelope(p.species, crown_t(leaf.center.y));
            if (radius > limit) {
                leaf.center.x *= limit / radius;
                leaf.center.z *= limit / radius;
            }
            leaf.center.y = std::max(leaf.center.y, crown_y0 * 0.6f);
            leaf.light = std::clamp(0.65f * std::min(1.0f, radius / std::max(1e-3f, limit)) + 0.45f * std::clamp(crown_t(leaf.center.y), 0.0f, 1.0f), 0.0f, 1.0f);
            add_leaf(mb, leaf, sp, kGrow[lod]);
        }
    }

    // ---- Exact dimensions ----
    if (!p.stump) {
        float top = 0.0f, reach2 = 0.0f;
        for (const Vec3f& v : mb.pos) {
            top = std::max(top, v.y);
            reach2 = std::max(reach2, v.x * v.x + v.z * v.z);
        }
        const float ky = height / std::max(1e-4f, top);
        const float kr = crown_r / std::max(1e-4f, std::sqrt(reach2));
        for (Vec3f& v : mb.pos) v = {v.x * kr, v.y * ky, v.z * kr};
        for (Vec3f& n : mb.nrm) n = normalize({n.x / kr, n.y / ky, n.z / kr});
    }

    auto mesh = std::make_shared<PolyMesh>();
    mesh->positions = std::make_shared<std::vector<Vec3f>>(std::move(mb.pos));
    mesh->normals = std::make_shared<std::vector<Vec3f>>(std::move(mb.nrm));
    mesh->uvs = std::make_shared<std::vector<Vec2f>>(std::move(mb.uvs));
    mesh->colors = std::make_shared<std::vector<Vec3f>>(std::move(mb.col));
    mesh->indices = std::make_shared<std::vector<uint32_t>>(std::move(mb.idx));
    mesh->material_name = "SeedxelTree_" + p.species;
    return mesh;
}

} // namespace sx
