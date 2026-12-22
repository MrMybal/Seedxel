#include "humanoid.hpp"

#include "sx/core/hash.hpp"

#include <algorithm>
#include <array>
#include <cmath>

#ifdef SEEDXEL_HAS_CYNSD
#include <cynsd/core/skinning.hpp>
#endif

namespace sx::ops {

namespace {

constexpr float kPi = 3.14159265358979323846f;

enum BoneId : uint32_t {
    Pelvis, Spine, Chest, Neck, Head,
    ArmL, ForearmL, HandL, ArmR, ForearmR, HandR,
    ThighL, ShinL, FootL, ThighR, ShinR, FootR,
    BoneCount
};

enum class Part : uint8_t { Skin, Hair, Top, Trousers, Shoes };

struct Affine {
    float m[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};

    Vec3f point(const Vec3f& p) const {
        return {m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
                m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
                m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3]};
    }
    Vec3f vector(const Vec3f& p) const {
        return {m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z,
                m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z,
                m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z};
    }
};

Affine operator*(const Affine& a, const Affine& b) {
    Affine r;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 4; ++j) {
            r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j] + (j == 3 ? a.m[i][3] : 0.0f);
        }
    }
    return r;
}

// Rotation of `pitch` about X (positive swings a hanging limb backwards), then `yaw` about Y, around `pivot`.
Affine rotation_about(const Vec3f& pivot, float pitch, float yaw) {
    const float cp = std::cos(pitch), sp = std::sin(pitch), cy = std::cos(yaw), sy = std::sin(yaw);
    Affine r;
    r.m[0][0] = cy;  r.m[0][1] = sy * sp; r.m[0][2] = sy * cp;
    r.m[1][0] = 0;   r.m[1][1] = cp;      r.m[1][2] = -sp;
    r.m[2][0] = -sy; r.m[2][1] = cy * sp; r.m[2][2] = cy * cp;
    const Vec3f moved = r.vector(pivot);
    r.m[0][3] = pivot.x - moved.x;
    r.m[1][3] = pivot.y - moved.y;
    r.m[2][3] = pivot.z - moved.z;
    return r;
}

struct Ring {
    Vec3f center;
    float ru, rv;     // Radii along the two axes of the section
    uint32_t bone_a, bone_b;
    float weight_b;
    Part part;
};

struct RestMesh {
    std::vector<Vec3f> pos, nrm;
    std::vector<Vec2f> uv;
    std::vector<Part> part;
    std::vector<uint32_t> bones;   // 4 per vertex
    std::vector<float> weights;    // 4 per vertex
    std::vector<uint32_t> idx;

    uint32_t add(const Vec3f& p, const Vec3f& n, const Vec2f& t, const Ring& r) {
        pos.push_back(p);
        nrm.push_back(normalize(n));
        uv.push_back(t);
        part.push_back(r.part);
        for (const uint32_t b : {r.bone_a, r.bone_b, 0u, 0u}) bones.push_back(b);
        for (const float w : {1.0f - r.weight_b, r.weight_b, 0.0f, 0.0f}) weights.push_back(w);
        return static_cast<uint32_t>(pos.size() - 1u);
    }

    // Closed tube through the rings, in the direction `axis`. `u` x `v` must equal `axis`.
    void tube(const std::vector<Ring>& rings, int sides, const Vec3f& u, const Vec3f& v, const Vec3f& axis) {
        const auto first = static_cast<uint32_t>(pos.size());
        const auto row = static_cast<uint32_t>(sides + 1);
        for (std::size_t r = 0; r < rings.size(); ++r) {
            const Ring& ring = rings[r];
            const Ring& before = rings[r > 0 ? r - 1u : 0u];
            const Ring& after = rings[std::min(rings.size() - 1u, r + 1u)];
            const Vec3f span = after.center - before.center;
            const float run = std::max(1e-4f, std::abs(span.x * axis.x + span.y * axis.y + span.z * axis.z));
            const float slope = 0.5f * ((before.ru + before.rv) - (after.ru + after.rv)) / run;
            for (int k = 0; k <= sides; ++k) {
                const float a = 2.0f * kPi * static_cast<float>(k % sides) / static_cast<float>(sides);
                const float c = std::cos(a), s = std::sin(a);
                const Vec3f radial = normalize(u * (c / ring.ru) + v * (s / ring.rv));
                add(ring.center + u * (c * ring.ru) + v * (s * ring.rv), radial + axis * slope,
                    {static_cast<float>(k) / static_cast<float>(sides), static_cast<float>(r) / static_cast<float>(rings.size() - 1u)}, ring);
            }
        }
        const uint32_t start = add(rings.front().center, axis * -1.0f, {0.5f, 0.0f}, rings.front());
        const uint32_t end = add(rings.back().center, axis, {0.5f, 1.0f}, rings.back());
        const uint32_t last = first + static_cast<uint32_t>(rings.size() - 1u) * row;
        for (uint32_t k = 0; k < static_cast<uint32_t>(sides); ++k) {
            for (uint32_t r = 0; r + 1u < rings.size(); ++r) {
                const uint32_t a = first + r * row + k, b = a + row;
                for (const uint32_t i : {a, a + 1u, b + 1u, a, b + 1u, b}) idx.push_back(i);
            }
            for (const uint32_t i : {start, first + k + 1u, first + k, end, last + k, last + k + 1u}) idx.push_back(i);
        }
    }
};

RestMesh build_rest_mesh() {
    RestMesh m;
    const Vec3f X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
    const auto level = [](float y, float rx, float rz, uint32_t a, uint32_t b, float w, Part part, float z = 0.0f) {
        return Ring{{0.0f, y, z}, rz, rx, a, b, w, part}; // Section axes of an upright tube: u = +Z, v = +X
    };
    // Trunk and neck, from the crotch up.
    m.tube({level(0.80f, 0.040f, 0.040f, Pelvis, Pelvis, 0.0f, Part::Trousers),
            level(0.84f, 0.135f, 0.095f, Pelvis, Pelvis, 0.0f, Part::Trousers),
            level(0.93f, 0.168f, 0.115f, Pelvis, Pelvis, 0.0f, Part::Trousers),
            level(1.02f, 0.152f, 0.104f, Pelvis, Spine, 0.35f, Part::Trousers),
            level(1.03f, 0.158f, 0.110f, Pelvis, Spine, 0.40f, Part::Top),
            level(1.14f, 0.152f, 0.104f, Spine, Chest, 0.40f, Part::Top),
            level(1.27f, 0.176f, 0.116f, Chest, Chest, 0.0f, Part::Top),
            level(1.38f, 0.184f, 0.112f, Chest, Chest, 0.0f, Part::Top),
            level(1.45f, 0.150f, 0.088f, Chest, Chest, 0.0f, Part::Top),
            level(1.485f, 0.070f, 0.066f, Chest, Neck, 0.5f, Part::Top),
            level(1.49f, 0.052f, 0.056f, Chest, Neck, 0.6f, Part::Skin),
            level(1.58f, 0.050f, 0.054f, Neck, Head, 0.5f, Part::Skin, 0.01f)},
           10, Z, X, Y);
    // Head: a slightly long ellipsoid, hair on its upper part.
    std::vector<Ring> head;
    for (int i = 0; i <= 7; ++i) {
        const float phi = kPi * (0.06f + 0.88f * static_cast<float>(i) / 7.0f);
        const float y = 1.655f - 0.122f * std::cos(phi), r = std::sin(phi);
        head.push_back(level(y, 0.080f * r, 0.100f * r, Head, Head, 0.0f, i >= 5 ? Part::Hair : Part::Skin, 0.018f));
    }
    m.tube(head, 10, Z, X, Y);

    for (const float side : {-1.0f, 1.0f}) {
        const uint32_t arm = side < 0.0f ? ArmL : ArmR, fore = arm + 1u, hand = arm + 2u;
        const uint32_t thigh = side < 0.0f ? ThighL : ThighR, shin = thigh + 1u, foot = thigh + 2u;
        // Arms run downwards: u = X and v = Z give the axis X x Z = -Y.
        const auto arm_ring = [&](float y, float rx, float rz, uint32_t a, uint32_t b, float w, Part part) {
            const float x = side * (0.186f + (1.43f - y) * 0.085f);
            return Ring{{x, y, 0.0f}, rx, rz, a, b, w, part};
        };
        m.tube({arm_ring(1.455f, 0.022f, 0.022f, Chest, arm, 0.5f, Part::Top),
                arm_ring(1.440f, 0.050f, 0.052f, Chest, arm, 0.6f, Part::Top),
                arm_ring(1.380f, 0.056f, 0.060f, Chest, arm, 0.85f, Part::Top),
                arm_ring(1.270f, 0.048f, 0.052f, arm, arm, 0.0f, Part::Top),
                arm_ring(1.170f, 0.043f, 0.046f, arm, fore, 0.25f, Part::Top),
                arm_ring(1.140f, 0.042f, 0.046f, arm, fore, 0.5f, Part::Top),
                arm_ring(1.110f, 0.042f, 0.045f, arm, fore, 0.75f, Part::Top),
                arm_ring(1.000f, 0.037f, 0.040f, fore, fore, 0.0f, Part::Top),
                arm_ring(0.900f, 0.032f, 0.034f, fore, hand, 0.2f, Part::Top),
                arm_ring(0.895f, 0.022f, 0.028f, fore, hand, 0.4f, Part::Skin),
                arm_ring(0.840f, 0.020f, 0.042f, hand, hand, 0.0f, Part::Skin),
                arm_ring(0.770f, 0.017f, 0.036f, hand, hand, 0.0f, Part::Skin),
                arm_ring(0.715f, 0.009f, 0.018f, hand, hand, 0.0f, Part::Skin)},
               7, X, Z, Y * -1.0f);
        const auto leg_ring = [&](float y, float r, uint32_t a, uint32_t b, float w, Part part) {
            return Ring{{side * 0.092f, y, 0.0f}, r, r * 1.06f, a, b, w, part};
        };
        m.tube({leg_ring(0.960f, 0.050f, Pelvis, thigh, 0.40f, Part::Trousers),
                leg_ring(0.900f, 0.084f, Pelvis, thigh, 0.60f, Part::Trousers),
                leg_ring(0.820f, 0.086f, Pelvis, thigh, 0.85f, Part::Trousers),
                leg_ring(0.660f, 0.072f, thigh, thigh, 0.0f, Part::Trousers),
                leg_ring(0.545f, 0.061f, thigh, shin, 0.25f, Part::Trousers),
                leg_ring(0.500f, 0.060f, thigh, shin, 0.5f, Part::Trousers),
                leg_ring(0.455f, 0.058f, thigh, shin, 0.75f, Part::Trousers),
                leg_ring(0.330f, 0.056f, shin, shin, 0.0f, Part::Trousers),
                leg_ring(0.180f, 0.047f, shin, shin, 0.0f, Part::Trousers),
                leg_ring(0.075f, 0.046f, shin, foot, 0.4f, Part::Trousers)},
               8, X, Z, Y * -1.0f);
        // Shoes run from the heel to the toes.
        const auto shoe_ring = [&](float z, float top, float half_width) {
            return Ring{{side * 0.095f, top * 0.5f, z}, half_width, top * 0.5f, foot, foot, 0.0f, Part::Shoes};
        };
        m.tube({shoe_ring(-0.075f, 0.050f, 0.024f), shoe_ring(-0.060f, 0.090f, 0.040f), shoe_ring(0.020f, 0.105f, 0.044f),
                shoe_ring(0.100f, 0.068f, 0.048f), shoe_ring(0.160f, 0.050f, 0.040f), shoe_ring(0.185f, 0.028f, 0.020f)},
               8, X, Y, Z);
    }
    return m;
}

struct BonePose { float pitch = 0.0f, yaw = 0.0f; };

std::array<BonePose, BoneCount> pose_of(const HumanoidPlacement& p) {
    std::array<BonePose, BoneCount> pose{};
    if (p.seated) {
        for (const uint32_t thigh : {uint32_t{ThighL}, uint32_t{ThighR}}) {
            const float open = thigh == ThighL ? -0.10f : 0.10f;
            pose[thigh] = {-1.50f, open};
            pose[thigh + 1u] = {1.46f, 0.0f};
            pose[thigh + 2u] = {0.04f, 0.0f};
        }
        pose[Spine].pitch = 0.05f;
        for (const uint32_t arm : {uint32_t{ArmL}, uint32_t{ArmR}}) {
            pose[arm].pitch = -0.42f;
            pose[arm + 1u].pitch = -0.85f; // Hands on the thighs
        }
        return pose;
    }
    const float amp = std::clamp(p.walk_amplitude, 0.0f, 1.0f);
    for (int leg = 0; leg < 2; ++leg) {
        const float phase = p.walk_phase + (leg == 0 ? 0.0f : kPi);
        const float s = std::sin(phase), lift = std::max(0.0f, std::cos(phase));
        const uint32_t thigh = leg == 0 ? ThighL : ThighR, arm = leg == 0 ? ArmL : ArmR;
        // The leg swings forward while sin(phase) grows: that is when the knee folds to clear the ground.
        pose[thigh].pitch = amp * (-0.46f * s - 0.10f - 0.12f * lift);
        pose[thigh + 1u].pitch = amp * (0.12f + 0.75f * lift);
        pose[thigh + 2u].pitch = -0.75f * (pose[thigh].pitch + pose[thigh + 1u].pitch);
        pose[arm].pitch = amp * 0.42f * s; // Opposite to the leg on the same side
        pose[arm + 1u].pitch = -0.12f - amp * (0.18f + 0.22f * std::max(0.0f, -s));
    }
    const float twist = amp * 0.10f * std::sin(p.walk_phase);
    pose[Pelvis] = {0.0f, twist * 0.6f};
    pose[Spine] = {0.03f * amp, -twist * 0.8f};
    pose[Chest] = {0.02f * amp, -twist * 0.8f};
    pose[Head] = {-0.04f * amp, twist};
    return pose;
}

Vec3f part_color(Part part, uint32_t variant) {
    static constexpr Vec3f kSkin[] = {{0.80f, 0.60f, 0.47f}, {0.67f, 0.46f, 0.33f}, {0.45f, 0.29f, 0.20f}, {0.27f, 0.17f, 0.12f}};
    static constexpr Vec3f kHair[] = {{0.05f, 0.04f, 0.03f}, {0.16f, 0.09f, 0.05f}, {0.42f, 0.29f, 0.13f}, {0.42f, 0.41f, 0.40f}};
    static constexpr Vec3f kTop[] = {{0.55f, 0.12f, 0.11f}, {0.13f, 0.22f, 0.42f}, {0.70f, 0.67f, 0.60f}, {0.16f, 0.33f, 0.22f},
                                     {0.09f, 0.09f, 0.10f}, {0.66f, 0.45f, 0.13f}, {0.35f, 0.38f, 0.42f}, {0.38f, 0.20f, 0.36f}};
    static constexpr Vec3f kTrousers[] = {{0.09f, 0.12f, 0.21f}, {0.10f, 0.10f, 0.11f}, {0.36f, 0.30f, 0.21f}, {0.22f, 0.23f, 0.25f}};
    static constexpr Vec3f kShoes[] = {{0.05f, 0.05f, 0.05f}, {0.20f, 0.12f, 0.07f}, {0.60f, 0.60f, 0.58f}};
    const auto pick = [&](const auto& palette, uint32_t channel) {
        const auto n = static_cast<uint32_t>(std::size(palette));
        return palette[std::min(n - 1u, static_cast<uint32_t>(hash_unit_f32(variant, channel, 0x9e0u) * static_cast<float>(n)))];
    };
    switch (part) {
    case Part::Skin: return pick(kSkin, 1u);
    case Part::Hair: return pick(kHair, 2u);
    case Part::Top: return pick(kTop, 3u);
    case Part::Trousers: return pick(kTrousers, 4u);
    default: return pick(kShoes, 5u);
    }
}

} // namespace

const std::vector<HumanoidBone>& humanoid_bones() {
    static const std::vector<HumanoidBone> bones = {
        {"Pelvis", -1, {0.0f, 0.93f, 0.0f}},
        {"Spine", Pelvis, {0.0f, 1.05f, 0.0f}},
        {"Chest", Spine, {0.0f, 1.22f, 0.0f}},
        {"Neck", Chest, {0.0f, 1.48f, 0.0f}},
        {"Head", Neck, {0.0f, 1.57f, 0.01f}},
        {"ArmL", Chest, {-0.186f, 1.41f, 0.0f}},
        {"ForearmL", ArmL, {-0.211f, 1.14f, 0.0f}},
        {"HandL", ForearmL, {-0.231f, 0.90f, 0.0f}},
        {"ArmR", Chest, {0.186f, 1.41f, 0.0f}},
        {"ForearmR", ArmR, {0.211f, 1.14f, 0.0f}},
        {"HandR", ForearmR, {0.231f, 0.90f, 0.0f}},
        {"ThighL", Pelvis, {-0.092f, 0.90f, 0.0f}},
        {"ShinL", ThighL, {-0.092f, 0.50f, 0.0f}},
        {"FootL", ShinL, {-0.092f, 0.08f, 0.0f}},
        {"ThighR", Pelvis, {0.092f, 0.90f, 0.0f}},
        {"ShinR", ThighR, {0.092f, 0.50f, 0.0f}},
        {"FootR", ShinR, {0.092f, 0.08f, 0.0f}},
    };
    return bones;
}

bool append_humanoid(HumanoidMesh& out, const HumanoidPlacement& placement) {
    static const RestMesh rest = build_rest_mesh();
    const auto& bones = humanoid_bones();
    const auto pose = pose_of(placement);

    // A bone turns about its joint, then follows its parent: these are directly the skinning matrices.
    std::array<Affine, BoneCount> skin;
    for (std::size_t b = 0; b < bones.size(); ++b) {
        const Affine local = rotation_about(bones[b].joint, pose[b].pitch, pose[b].yaw);
        skin[b] = bones[b].parent < 0 ? local : skin[static_cast<std::size_t>(bones[b].parent)] * local;
    }

    const std::size_t n = rest.pos.size();
    std::vector<Vec3f> pos(n), nrm(n);
    bool by_cynsd = false;
#ifdef SEEDXEL_HAS_CYNSD
    {
        static_assert(sizeof(cynsd::Vec3) == sizeof(Vec3f));
        std::vector<cynsd::Vec3> rp(n), rn(n), op(n), on(n);
        for (std::size_t i = 0; i < n; ++i) {
            rp[i] = {rest.pos[i].x, rest.pos[i].y, rest.pos[i].z};
            rn[i] = {rest.nrm[i].x, rest.nrm[i].y, rest.nrm[i].z};
        }
        std::array<cynsd::Mat3x4, BoneCount> palette;
        for (std::size_t b = 0; b < palette.size(); ++b) {
            for (int r = 0; r < 3; ++r) std::copy(skin[b].m[r], skin[b].m[r] + 4, palette[b].m[r]);
        }
        cynsd::MeshView view;
        view.restPositions = rp;
        view.restNormals = rn;
        view.skinIndices = rest.bones;
        view.skinWeights = rest.weights;
        cynsd::DeformOutput deformed;
        deformed.positions = op;
        deformed.normals = on;
        by_cynsd = cynsd::skinMesh(cynsd::SkinningMethod::DualQuaternion, view, {}, {}, palette, deformed).ok();
        for (std::size_t i = 0; by_cynsd && i < n; ++i) {
            pos[i] = {op[i].x, op[i].y, op[i].z};
            nrm[i] = {on[i].x, on[i].y, on[i].z};
        }
    }
#endif
    if (!by_cynsd) {
        for (std::size_t i = 0; i < n; ++i) {
            Vec3f p{0, 0, 0}, d{0, 0, 0};
            for (std::size_t k = 0; k < 4; ++k) {
                const float w = rest.weights[i * 4u + k];
                if (w <= 0.0f) continue;
                const Affine& m = skin[rest.bones[i * 4u + k]];
                p = p + m.point(rest.pos[i]) * w;
                d = d + m.vector(rest.nrm[i]) * w;
            }
            pos[i] = p;
            nrm[i] = normalize(d);
        }
    }

    float low = pos[0].y;
    for (const Vec3f& p : pos) low = std::min(low, p.y);
    const float scale = 0.93f + 0.13f * hash_unit_f32(placement.variant, 0u, 0x9e0u);
    const float cy = std::cos(placement.yaw), sy = std::sin(placement.yaw);
    const auto turn = [&](const Vec3f& v) { return Vec3f{v.x * cy + v.z * sy, v.y, -v.x * sy + v.z * cy}; };
    std::array<Vec3f, 5> colors;
    for (std::size_t c = 0; c < colors.size(); ++c) colors[c] = part_color(static_cast<Part>(c), placement.variant);

    const auto base = static_cast<uint32_t>(out.pos.size());
    for (std::size_t i = 0; i < n; ++i) {
        out.pos.push_back(placement.ground + turn(Vec3f{pos[i].x, pos[i].y - low, pos[i].z} * scale));
        out.nrm.push_back(turn(nrm[i]));
        out.uv.push_back(rest.uv[i]);
        out.col.push_back(colors[static_cast<std::size_t>(rest.part[i])]);
    }
    for (const uint32_t i : rest.idx) out.idx.push_back(base + i);
    return by_cynsd;
}

} // namespace sx::ops
