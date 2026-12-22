#include "sx/core/building_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace sx {

// ===============================================================================================================
// Planar helpers
// ===============================================================================================================

float signed_area_xz(const std::vector<Vec3f>& poly) {
    double a = 0.0;
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const auto& p0 = poly[i];
        const auto& p1 = poly[(i + 1) % n];
        a += static_cast<double>(p0.x) * p1.z - static_cast<double>(p1.x) * p0.z;
    }
    return static_cast<float>(a * 0.5);
}

bool point_in_poly_xz(float px, float pz, const std::vector<Vec3f>& poly) {
    bool inside = false;
    const std::size_t n = poly.size();
    for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
        const float xi = poly[i].x, zi = poly[i].z;
        const float xj = poly[j].x, zj = poly[j].z;
        if (((zi > pz) != (zj > pz)) && (px < (xj - xi) * (pz - zi) / (zj - zi) + xi)) inside = !inside;
    }
    return inside;
}

bool is_convex_xz(const std::vector<Vec3f>& poly) {
    const std::size_t n = poly.size();
    if (n < 3) return false;
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f& a = poly[i];
        const Vec3f& b = poly[(i + 1) % n];
        const Vec3f& c = poly[(i + 2) % n];
        const float e0x = b.x - a.x, e0z = b.z - a.z, e1x = c.x - b.x, e1z = c.z - b.z;
        const float l0 = std::sqrt(e0x * e0x + e0z * e0z), l1 = std::sqrt(e1x * e1x + e1z * e1z);
        if (e0x * e1z - e0z * e1x < -1e-4f * l0 * l1) return false;
    }
    return true;
}

std::vector<Vec3f> clip_poly_to_convex_xz(const std::vector<Vec3f>& subject, const std::vector<Vec3f>& clip_ccw) {
    if (subject.size() < 3 || clip_ccw.size() < 3) return subject;
    std::vector<Vec3f> output = subject;
    std::vector<Vec3f> input;
    const std::size_t cn = clip_ccw.size();
    for (std::size_t i = 0; i < cn && !output.empty(); ++i) {
        const Vec3f& cp1 = clip_ccw[i];
        const Vec3f& cp2 = clip_ccw[(i + 1) % cn];
        const float ex = cp2.x - cp1.x, ez = cp2.z - cp1.z;
        auto side = [&](const Vec3f& p) { return ex * (p.z - cp1.z) - ez * (p.x - cp1.x); };
        input.swap(output);
        output.clear();
        Vec3f s = input.back();
        float ds = side(s);
        for (const Vec3f& e : input) {
            const float de = side(e);
            const bool in_s = ds >= -1e-4f, in_e = de >= -1e-4f;
            if (in_s != in_e) {
                const float t = std::clamp(ds / (ds - de), 0.0f, 1.0f);
                output.push_back({s.x + (e.x - s.x) * t, s.y + (e.y - s.y) * t, s.z + (e.z - s.z) * t});
            }
            if (in_e) output.push_back(e);
            s = e;
            ds = de;
        }
    }
    return output;
}

std::vector<std::vector<Vec3f>> convex_parts_xz(const std::vector<Vec3f>& in_poly) {
    if (in_poly.size() < 3) return {};
    std::vector<Vec3f> poly = in_poly;
    if (signed_area_xz(poly) < 0.0f) std::reverse(poly.begin(), poly.end());
    if (is_convex_xz(poly)) return {std::move(poly)};
    // Ear clipping
    std::vector<std::vector<Vec3f>> out;
    auto cross = [](const Vec3f& a, const Vec3f& b, const Vec3f& c) {
        return (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);
    };
    while (poly.size() > 3) {
        const std::size_t n = poly.size();
        bool cut = false;
        for (std::size_t i = 0; i < n && !cut; ++i) {
            const Vec3f a = poly[(i + n - 1) % n], b = poly[i], c = poly[(i + 1) % n];
            if (cross(a, b, c) <= 1e-6f) continue;
            bool empty = true;
            for (std::size_t k = 0; k < n && empty; ++k) {
                if (k == i || k == (i + n - 1) % n || k == (i + 1) % n) continue;
                const Vec3f& p = poly[k];
                if (cross(a, b, p) >= 0.0f && cross(b, c, p) >= 0.0f && cross(c, a, p) >= 0.0f) empty = false;
            }
            if (!empty) continue;
            out.push_back({a, b, c});
            poly.erase(poly.begin() + static_cast<std::ptrdiff_t>(i));
            cut = true;
        }
        if (!cut) return out; // Not a simple polygon
    }
    out.push_back(std::move(poly));
    return out;
}

std::vector<Vec3f> offset_polygon_xz(const std::vector<Vec3f>& poly, const std::vector<float>& inset) {
    const std::size_t n = poly.size();
    if (n < 3 || inset.size() != n) return {};
    struct Line { float px, pz, dx, dz; };
    std::vector<Line> lines(n);
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f& a = poly[i];
        const Vec3f& b = poly[(i + 1) % n];
        const float ex = b.x - a.x, ez = b.z - a.z;
        const float el = std::sqrt(ex * ex + ez * ez);
        if (el < 1e-4f) return {};
        lines[i] = {a.x - ez / el * inset[i], a.z + ex / el * inset[i], ex / el, ez / el};
    }
    std::vector<Vec3f> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        const Line& l0 = lines[(i + n - 1) % n];
        const Line& l1 = lines[i];
        const float det = l0.dx * l1.dz - l0.dz * l1.dx;
        if (std::abs(det) < 1e-4f) {
            out[i] = {l1.px, poly[i].y, l1.pz};
        } else {
            const float t = ((l1.px - l0.px) * l1.dz - (l1.pz - l0.pz) * l1.dx) / det;
            out[i] = {l0.px + l0.dx * t, poly[i].y, l0.pz + l0.dz * t};
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f& a = out[i];
        const Vec3f& b = out[(i + 1) % n];
        if ((b.x - a.x) * lines[i].dx + (b.z - a.z) * lines[i].dz < 1e-3f) return {};
    }
    return signed_area_xz(out) > 1e-3f ? out : std::vector<Vec3f>{};
}

std::vector<Vec3f> offset_polygon_xz(const std::vector<Vec3f>& poly, float inset) {
    return offset_polygon_xz(poly, std::vector<float>(poly.size(), inset));
}

// ===============================================================================================================
// Convex solids: a box cut by planes
// ===============================================================================================================

namespace {

struct ConvexFace {
    Vec3f normal;
    std::vector<Vec3f> points; // Counter-clockwise seen from outside
};

float dot3(const Vec3f& a, const Vec3f& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

struct BoxFace {
    Vec3f n;
    float v[4][3];
};

constexpr int kBoxFaceCount = 6;
const BoxFace kBoxFaces[kBoxFaceCount] = {
    {{0, 0, 1}, {{-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}}},
    {{0, 0, -1}, {{1, -1, -1}, {-1, -1, -1}, {-1, 1, -1}, {1, 1, -1}}},
    {{1, 0, 0}, {{1, -1, 1}, {1, -1, -1}, {1, 1, -1}, {1, 1, 1}}},
    {{-1, 0, 0}, {{-1, -1, -1}, {-1, -1, 1}, {-1, 1, 1}, {-1, 1, -1}}},
    {{0, 1, 0}, {{-1, 1, 1}, {1, 1, 1}, {1, 1, -1}, {-1, 1, -1}}},
    {{0, -1, 0}, {{-1, -1, -1}, {1, -1, -1}, {1, -1, 1}, {-1, -1, 1}}},
};

// Faces of the solid in its own frame; empty when the planes remove everything.
std::vector<ConvexFace> convex_faces(const Vec3f& h, const std::vector<ClipPlane>& planes) {
    std::vector<ConvexFace> faces;
    faces.reserve(kBoxFaceCount + planes.size());
    for (const auto& bf : kBoxFaces) {
        ConvexFace f;
        f.normal = bf.n;
        for (const auto& v : bf.v) f.points.push_back({v[0] * h.x, v[1] * h.y, v[2] * h.z});
        faces.push_back(std::move(f));
    }
    constexpr float kEps = 1e-4f;
    for (const ClipPlane& pl : planes) {
        std::vector<Vec3f> cap;
        bool cuts = false;
        for (auto& f : faces) {
            bool out_any = false;
            for (const auto& p : f.points) out_any = out_any || dot3(pl.normal, p) - pl.distance > kEps;
            if (!out_any) continue;
            cuts = true;
            std::vector<Vec3f> kept;
            Vec3f s = f.points.back();
            float ds = dot3(pl.normal, s) - pl.distance;
            for (const auto& e : f.points) {
                const float de = dot3(pl.normal, e) - pl.distance;
                if ((ds > kEps) != (de > kEps)) {
                    const float t = std::clamp(ds / (ds - de), 0.0f, 1.0f);
                    kept.push_back(s + (e - s) * t);
                }
                if (de <= kEps) kept.push_back(e);
                s = e;
                ds = de;
            }
            f.points = std::move(kept);
        }
        if (!cuts) continue;
        faces.erase(std::remove_if(faces.begin(), faces.end(), [](const ConvexFace& f) { return f.points.size() < 3; }),
                    faces.end());
        for (const auto& f : faces) {
            for (const auto& p : f.points) {
                if (std::abs(dot3(pl.normal, p) - pl.distance) > 2.0f * kEps) continue;
                bool known = false;
                for (const auto& q : cap) {
                    const Vec3f d = p - q;
                    known = known || dot3(d, d) < 1e-7f;
                }
                if (!known) cap.push_back(p);
            }
        }
        if (cap.size() < 3) continue;
        Vec3f mid{0.0f, 0.0f, 0.0f};
        for (const auto& p : cap) mid = mid + p;
        mid = mid * (1.0f / static_cast<float>(cap.size()));
        const Vec3f helper = std::abs(pl.normal.y) < 0.9f ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
        const Vec3f u = normalize(cross3(helper, pl.normal));
        const Vec3f v = cross3(pl.normal, u);
        std::sort(cap.begin(), cap.end(), [&](const Vec3f& a, const Vec3f& b) {
            const Vec3f da = a - mid, db = b - mid;
            return std::atan2(dot3(da, v), dot3(da, u)) < std::atan2(dot3(db, v), dot3(db, u));
        });
        faces.push_back({pl.normal, std::move(cap)});
    }
    if (faces.size() < 4) faces.clear();
    return faces;
}

} // namespace

std::vector<Vec3f> structural_element_vertices(const StructuralElement& e) {
    const float c = std::cos(e.yaw_rad), s = std::sin(e.yaw_rad);
    std::vector<Vec3f> local;
    for (const auto& f : convex_faces(e.half_extents, e.clip_planes)) {
        for (const auto& p : f.points) {
            bool known = false;
            for (const auto& q : local) {
                const Vec3f d = p - q;
                known = known || dot3(d, d) < 1e-7f;
            }
            if (!known) local.push_back(p);
        }
    }
    for (auto& p : local) {
        p = {e.world_center.x + p.x * c - p.z * s, e.world_center.y + p.y, e.world_center.z + p.x * s + p.z * c};
    }
    return local;
}

float structural_element_volume(const StructuralElement& e) {
    if (e.clip_planes.empty()) return 8.0f * e.half_extents.x * e.half_extents.y * e.half_extents.z;
    double v = 0.0;
    for (const auto& f : convex_faces(e.half_extents, e.clip_planes)) {
        for (std::size_t i = 1; i + 1 < f.points.size(); ++i) {
            v += static_cast<double>(dot3(f.points[0], cross3(f.points[i], f.points[i + 1])));
        }
    }
    return static_cast<float>(v / 6.0);
}

void append_structural_element(SolidMesh& mesh, const StructuralElement& e, const Vec3f& color) {
    const float c = std::cos(e.yaw_rad), s = std::sin(e.yaw_rad);
    auto emit = [&](const Vec3f& n, const Vec3f* pts, std::size_t count) {
        const uint32_t base = static_cast<uint32_t>(mesh.positions.size());
        const Vec3f wn{n.x * c - n.z * s, n.y, n.x * s + n.z * c};
        const bool flat = std::abs(n.y) > 0.7f;
        const bool along_z = std::abs(n.x) > std::abs(n.z);
        for (std::size_t i = 0; i < count; ++i) {
            const Vec3f& p = pts[i];
            mesh.positions.push_back(
                {e.world_center.x + p.x * c - p.z * s, e.world_center.y + p.y, e.world_center.z + p.x * s + p.z * c});
            mesh.normals.push_back(wn);
            mesh.uvs.push_back(flat ? Vec2f{p.x + e.half_extents.x, p.z + e.half_extents.z}
                                    : Vec2f{(along_z ? p.z + e.half_extents.z : p.x + e.half_extents.x), p.y + e.half_extents.y});
            mesh.colors.push_back(color);
        }
        for (uint32_t i = 1; i + 1 < static_cast<uint32_t>(count); ++i) {
            mesh.indices.push_back(base);
            mesh.indices.push_back(base + i);
            mesh.indices.push_back(base + i + 1u);
        }
    };
    if (e.clip_planes.empty()) {
        for (const auto& bf : kBoxFaces) {
            Vec3f pts[4];
            for (int k = 0; k < 4; ++k) {
                pts[k] = {bf.v[k][0] * e.half_extents.x, bf.v[k][1] * e.half_extents.y, bf.v[k][2] * e.half_extents.z};
            }
            emit(bf.n, pts, 4);
        }
        return;
    }
    for (const auto& f : convex_faces(e.half_extents, e.clip_planes)) emit(f.normal, f.points.data(), f.points.size());
}

// ===============================================================================================================
// Building shell
// ===============================================================================================================

std::vector<BuildingTier> building_tiers(const BuildingSpec& b) {
    if (!b.tiers.empty()) return b.tiers;
    BuildingTier t;
    t.floor_count = std::max(1u, b.floors);
    if (b.footprint_polygon.size() >= 3) {
        const float c = std::cos(b.yaw_rad), s = std::sin(b.yaw_rad);
        for (const auto& p : b.footprint_polygon) {
            const float dx = p.x - b.center.x, dz = p.z - b.center.z;
            t.outline.push_back({dx * c + dz * s, 0.0f, -dx * s + dz * c});
        }
        if (signed_area_xz(t.outline) < 0.0f) std::reverse(t.outline.begin(), t.outline.end());
    } else {
        const float hw = b.width_m * 0.5f, hd = b.depth_m * 0.5f;
        t.outline = {{-hw, 0, -hd}, {hw, 0, -hd}, {hw, 0, hd}, {-hw, 0, hd}};
        t.parts = {{-hw, hw, -hd, hd}};
    }
    return {std::move(t)};
}

FacadeOpening facade_opening(const std::string& piece, float w, float h, const std::string& material) {
    FacadeOpening o;
    float jamb = 0.0f, sill = 0.0f, lintel = 0.0f;
    if (piece == "wall_door") {
        jamb = 0.24f * w;
        lintel = 0.22f * h;
    } else if (piece == "wall_arcade") {
        jamb = std::max(0.10f * w, kFacadeThicknessM + 0.05f);
        sill = 0.12f * h;
        lintel = 0.20f * h;
        o.glazed = true;
    } else if (piece == "wall_window") {
        const bool curtain = material == "glass";
        jamb = curtain ? std::max(0.06f * w, kFacadeThicknessM + 0.05f) : 0.24f * w;
        sill = (curtain ? 0.10f : 0.28f) * h;
        lintel = (curtain ? 0.12f : 0.22f) * h;
        o.glazed = true;
    } else {
        return o;
    }
    if (w - 2.0f * jamb < 0.3f) return {};
    o.jamb_m = jamb;
    o.sill_m = sill;
    o.lintel_m = lintel;
    o.open_w = w - 2.0f * jamb;
    o.open_h = h - sill - lintel;
    return o;
}

uint32_t stair_steps_for_rise(float rise_m) {
    return std::max(1u, static_cast<uint32_t>(std::ceil(rise_m / 0.185f - 1e-3f)));
}

namespace {

constexpr float kRoofThicknessM = 0.22f;
constexpr float kPitchedSlope = 0.70f; // Rise over run of gable and hip roofs
constexpr float kEaveOverhangM = 0.35f;
constexpr float kParapetHeightM = 0.9f;
constexpr float kParapetThicknessM = 0.2f;
constexpr float kStairWaistM = 0.16f;

struct MansardShape {
    std::vector<Vec3f> crown; // Upper outline, empty when the roof does not fit (flat roof instead)
    float run = 0.0f;
    float rise = 0.0f;
};

float narrowest_span(const std::vector<Vec3f>& poly) {
    float best = std::numeric_limits<float>::max();
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f& a = poly[i];
        const Vec3f& b = poly[(i + 1) % n];
        const float ex = b.x - a.x, ez = b.z - a.z, el = std::max(1e-4f, std::sqrt(ex * ex + ez * ez));
        float far = 0.0f;
        for (const auto& p : poly) far = std::max(far, ((p.z - a.z) * ex - (p.x - a.x) * ez) / el);
        best = std::min(best, far);
    }
    return best;
}

// Sloped shell with a flat top: steep for a mansard, gentle for the hip roof of an outline that is not a rectangle.
MansardShape mansard_shape(const std::vector<Vec3f>& outline, RoofStyle style) {
    MansardShape m;
    m.rise = style == RoofStyle::Mansard ? 3.0f : 2.4f;
    const float span = narrowest_span(outline);
    for (float run = std::min(style == RoofStyle::Mansard ? 1.5f : 3.0f, span * 0.3f); run > 0.5f; run *= 0.6f) {
        m.crown = offset_polygon_xz(outline, run);
        if (m.crown.empty()) continue;
        m.run = run;
        return m;
    }
    m.rise = 0.0f;
    return m;
}

enum class RoofForm { Flat, Shell, Pitched, Sawtooth, Dome };

RoofForm roof_form(const BuildingSpec& b, const BuildingTier& top) {
    switch (b.roof_style) {
        case RoofStyle::Mansard: return RoofForm::Shell;
        case RoofStyle::Gable: return top.parts.empty() ? RoofForm::Shell : RoofForm::Pitched;
        case RoofStyle::Hip: return top.parts.empty() ? RoofForm::Shell : RoofForm::Pitched;
        case RoofStyle::Sawtooth: return top.parts.empty() ? RoofForm::Flat : RoofForm::Sawtooth;
        case RoofStyle::DomeCrown: return is_convex_xz(top.outline) ? RoofForm::Dome : RoofForm::Flat;
        default: return RoofForm::Flat;
    }
}

bool ridge_along_x(const BuildingTier& top) {
    const LocalRect& m = top.parts.front();
    return top.parts.size() > 1 || (m.max_x - m.min_x) >= (m.max_z - m.min_z) - 0.01f;
}

struct Palette {
    Vec3f wall, wall_alt, roof;
};

Palette palette_of(const BuildingSpec& b) {
    static const Vec3f frame[4] = {{0.36f, 0.42f, 0.48f}, {0.30f, 0.33f, 0.37f}, {0.52f, 0.50f, 0.46f}, {0.40f, 0.48f, 0.50f}};
    const uint32_t k = b.id % 4u;
    Palette p;
    p.wall = b.facade_material == "glass" ? frame[k] : building_wall_color(b); // Solids: the panes are apart
    p.wall_alt = {p.wall.x * 0.82f + 0.12f, p.wall.y * 0.82f + 0.12f, p.wall.z * 0.82f + 0.12f};
    p.roof = b.roof_style == RoofStyle::Mansard ? Vec3f{0.20f, 0.23f, 0.29f}
           : (b.roof_style == RoofStyle::Gable || b.roof_style == RoofStyle::Hip) ? Vec3f{0.46f, 0.24f, 0.17f}
           : Vec3f{0.34f, 0.35f, 0.37f};
    return p;
}

Vec3f furniture_color(const std::string& kind) {
    struct Entry { const char* kind; Vec3f color; };
    static const Entry table[] = {
        {"bed", {0.72f, 0.74f, 0.80f}},        {"sofa", {0.36f, 0.42f, 0.50f}},      {"armchair", {0.52f, 0.36f, 0.28f}},
        {"chair", {0.44f, 0.32f, 0.22f}},      {"table", {0.52f, 0.36f, 0.22f}},     {"desk", {0.58f, 0.44f, 0.30f}},
        {"counter", {0.70f, 0.68f, 0.64f}},    {"shelf", {0.48f, 0.36f, 0.25f}},     {"wardrobe", {0.55f, 0.42f, 0.30f}},
        {"lamp", {0.95f, 0.88f, 0.66f}},       {"ceiling_light", {1.0f, 0.97f, 0.88f}}, {"toilet", {0.92f, 0.92f, 0.92f}},
        {"sink", {0.90f, 0.91f, 0.92f}},       {"bathtub", {0.93f, 0.93f, 0.94f}},   {"shower", {0.72f, 0.82f, 0.86f}},
        {"fridge", {0.80f, 0.82f, 0.84f}},     {"stove", {0.22f, 0.22f, 0.24f}},     {"plant", {0.20f, 0.42f, 0.18f}},
        {"crate", {0.60f, 0.46f, 0.28f}},      {"machine", {0.30f, 0.44f, 0.40f}},   {"tv", {0.06f, 0.06f, 0.07f}},
        {"whiteboard", {0.94f, 0.95f, 0.95f}}, {"boiler", {0.62f, 0.30f, 0.22f}},    {"bench", {0.50f, 0.38f, 0.26f}},
    };
    for (const auto& e : table) {
        if (kind == e.kind) return e.color;
    }
    return {0.55f, 0.48f, 0.40f};
}

class SolidEmitter {
public:
    SolidEmitter(const BuildingSpec& building, const BuildingSolidOptions& options,
                 const std::function<void(const StructuralElement&, const Vec3f&)>& visit)
        : b_(building), opt_(options), visit_(visit), tiers_(building_tiers(building)), pal_(palette_of(building)),
          cos_(std::cos(building.yaw_rad)), sin_(std::sin(building.yaw_rad)) {
        const BuildingTier& base = tiers_.front();
        if (base.parts.empty()) {
            for (auto& t : tiers_) clip_.push_back(convex_parts_xz(offset_polygon_xz(t.outline, kFacadeThicknessM)));
        }
        lowest_y_ = b_.center.y - static_cast<float>(b_.basement_floors) * b_.floor_height_m;
    }

    void run() {
        foundation();
        for (const auto& pl : b_.placements) {
            if (pl.is_interior && !opt_.interiors) continue;
            placement(pl);
        }
        if (opt_.interiors && opt_.furniture) furniture();
    }

private:
    struct Style {
        StructuralKind kind = StructuralKind::ExteriorWall;
        const std::string* material = nullptr;
        bool bearing = false;
        uint32_t floor = 0;
        uint32_t group = 0;
        Vec3f color{0.7f, 0.7f, 0.7f};
    };

    const BuildingSpec& b_;
    const BuildingSolidOptions& opt_;
    const std::function<void(const StructuralElement&, const Vec3f&)>& visit_;
    std::vector<BuildingTier> tiers_;
    Palette pal_;
    float cos_, sin_;
    float lowest_y_ = 0.0f;
    std::vector<std::vector<std::vector<Vec3f>>> clip_; // Per tier: convex parts of the area inside the walls
    uint32_t next_group_ = 1;
    StructuralElement e_;
    const std::string concrete_ = "concrete", brick_ = "brick", wood_ = "wood", glass_ = "glass";

    void begin(const Style& st) {
        e_.kind = st.kind;
        e_.material = *st.material;
        e_.load_bearing = st.bearing;
        e_.floor_index = st.floor;
        e_.group_id = st.group;
        e_.clip_planes.clear();
    }

    // Box in the frame of a module: X along it, Y up from its base, +Z its front.
    void module_box(const ModularPlacement& pl, const Style& st, float cx, float cy, float cz, float w, float h, float d,
                    const ClipPlane* planes = nullptr, int plane_count = 0) {
        if (!(w > 1e-3f && h > 1e-3f && d > 1e-3f)) return;
        const float c = std::cos(pl.yaw_rad), s = std::sin(pl.yaw_rad);
        begin(st);
        e_.world_center = {pl.world_pos.x + cx * c - cz * s, pl.world_pos.y + cy, pl.world_pos.z + cx * s + cz * c};
        e_.yaw_rad = pl.yaw_rad;
        e_.half_extents = {w * 0.5f, h * 0.5f, d * 0.5f};
        for (int i = 0; i < plane_count; ++i) {
            const Vec3f& n = planes[i].normal;
            e_.clip_planes.push_back({n, planes[i].distance - (n.x * cx + n.y * cy + n.z * cz)});
        }
        visit_(e_, st.color);
    }

    static ClipPlane plane(float nx, float ny, float nz, float px, float py, float pz) {
        const float l = std::max(1e-6f, std::sqrt(nx * nx + ny * ny + nz * nz));
        const Vec3f n{nx / l, ny / l, nz / l};
        return {n, n.x * px + n.y * py + n.z * pz};
    }

    // Vertical plane through a and b of the building frame that keeps the left side of a -> b.
    static ClipPlane keep_left(const Vec3f& a, const Vec3f& b) { return plane(b.z - a.z, 0.0f, a.x - b.x, a.x, 0.0f, a.z); }

    // Convex solid given by planes in the building frame (origin b.center); the box is fitted around the result.
    void convex(const Style& st, const std::vector<ClipPlane>& planes, const Vec3f& lo, const Vec3f& hi) {
        const Vec3f mid = (lo + hi) * 0.5f, half = (hi - lo) * 0.5f;
        if (!(half.x > 0.0f && half.y > 0.0f && half.z > 0.0f)) return;
        std::vector<ClipPlane> rel = planes;
        for (auto& p : rel) p.distance -= dot3(p.normal, mid);
        Bounds3f box;
        for (const auto& f : convex_faces(half, rel)) {
            for (const auto& p : f.points) box.expand(p);
        }
        if (!box.valid) return;
        const Vec3f c = (box.min_pt + box.max_pt) * 0.5f, h = (box.max_pt - box.min_pt) * 0.5f;
        if (!(h.x > 2e-3f && h.y > 2e-3f && h.z > 2e-3f)) return;
        begin(st);
        e_.half_extents = h;
        for (auto& p : rel) {
            p.distance -= dot3(p.normal, c);
            const float reach = std::abs(p.normal.x) * h.x + std::abs(p.normal.y) * h.y + std::abs(p.normal.z) * h.z;
            if (reach > p.distance + 1e-3f) e_.clip_planes.push_back(p);
        }
        e_.world_center = b_.local_to_world(mid + c);
        e_.yaw_rad = b_.yaw_rad;
        visit_(e_, st.color);
    }

    void prism(const Style& st, const std::vector<Vec3f>& poly, float y0, float y1) {
        if (poly.size() < 3 || signed_area_xz(poly) < 0.02f) return;
        std::vector<ClipPlane> planes;
        Vec3f lo{poly[0].x, y0, poly[0].z}, hi{poly[0].x, y1, poly[0].z};
        for (std::size_t i = 0; i < poly.size(); ++i) {
            const Vec3f& p = poly[i];
            const Vec3f& q = poly[(i + 1) % poly.size()];
            lo.x = std::min(lo.x, p.x); lo.z = std::min(lo.z, p.z);
            hi.x = std::max(hi.x, p.x); hi.z = std::max(hi.z, p.z);
            if (std::abs(q.x - p.x) > 1e-4f || std::abs(q.z - p.z) > 1e-4f) planes.push_back(keep_left(p, q));
        }
        convex(st, planes, lo, hi);
    }

    // Wall standing on the inner side of an outline edge, mitred with its neighbours.
    void edge_wall(const Style& st, const std::vector<Vec3f>& outline, std::size_t i, float thickness, float y0, float y1) {
        const std::size_t n = outline.size();
        const std::vector<Vec3f> inner = offset_polygon_xz(outline, thickness);
        if (inner.size() != n) return;
        prism(st, {outline[i], outline[(i + 1) % n], inner[(i + 1) % n], inner[i]}, y0, y1);
    }

    void foundation() {
        if (!(b_.foundation_depth_m > 0.01f)) return;
        const auto& outline = tiers_.front().outline;
        for (std::size_t i = 0; i < outline.size(); ++i) {
            const Style st{StructuralKind::ExteriorWall, &concrete_, true, 0u, next_group_++, {0.52f, 0.51f, 0.49f}};
            edge_wall(st, outline, i, kFacadeThicknessM, -b_.foundation_depth_m, 0.0f);
        }
    }

    void placement(const ModularPlacement& pl) {
        const std::string& id = pl.piece_id;
        const float w = pl.scale.x, h = pl.scale.y, d = pl.scale.z;
        Style st;
        st.floor = pl.floor_index;
        st.group = next_group_++;
        if (id.rfind("wall_", 0) == 0) {
            wall(pl, st);
        } else if (id == "floor_slab") {
            slab(pl, st);
        } else if (id.rfind("roof_", 0) == 0) {
            if (id == "roof_dormer") dormer(pl, st);
            else roof(pl, st);
        } else if (id == "balcony_slab") {
            st.kind = StructuralKind::FloorSlab;
            st.material = &concrete_;
            st.color = pal_.wall_alt;
            const float rail = 0.05f, th = 0.15f;
            module_box(pl, st, 0.0f, th * 0.5f, 0.0f, w, th, d);
            st.color = {0.16f, 0.17f, 0.19f};
            module_box(pl, st, 0.0f, (h + th) * 0.5f, (d - rail) * 0.5f, w, h - th, rail);
            for (float sx : {-1.0f, 1.0f}) {
                module_box(pl, st, sx * (w - rail) * 0.5f, (h + th) * 0.5f, -rail * 0.5f, rail, h - th, d - rail);
            }
        } else if (id == "stair_flight") {
            flight(pl, st);
        } else if (id == "stair_landing") {
            st.kind = StructuralKind::Stair;
            st.material = &concrete_;
            st.color = {0.60f, 0.59f, 0.57f};
            module_box(pl, st, 0.0f, h * 0.5f, 0.0f, w, h, d);
        } else if (id == "interior_partition" || id == "core_wall") {
            const bool core = id == "core_wall";
            st.kind = core ? StructuralKind::LoadBearingWall : StructuralKind::Partition;
            st.material = core ? &concrete_ : &brick_;
            st.bearing = core;
            st.color = core ? Vec3f{0.66f, 0.65f, 0.63f} : Vec3f{0.86f, 0.84f, 0.80f};
            inner_wall(pl, st, 0.0f, h);
        } else if (id == "partition_door") {
            const bool core = d > kPartitionThicknessM + 0.01f;
            st.kind = core ? StructuralKind::LoadBearingWall : StructuralKind::Partition;
            st.material = core ? &concrete_ : &brick_;
            st.bearing = core;
            st.color = core ? Vec3f{0.66f, 0.65f, 0.63f} : Vec3f{0.86f, 0.84f, 0.80f};
            inner_wall(pl, st, kDoorHeightM, h);
        } else if (id == "pilaster") {
            st.kind = StructuralKind::Column;
            st.material = &b_.facade_material;
            st.color = pal_.wall_alt;
            module_box(pl, st, 0.0f, h * 0.5f, 0.0f, w, h, d);
        } else if (id == "corner_turret") {
            turret(pl, st);
        }
    }

    void wall(const ModularPlacement& pl, Style st) {
        const float w = pl.scale.x, h = pl.scale.y, d = pl.scale.z;
        st.kind = StructuralKind::ExteriorWall;
        st.material = b_.facade_material == "glass" ? &concrete_ : &b_.facade_material;
        st.bearing = true;
        st.color = pal_.wall;
        // The ends are cut along the bisector of the corner.
        auto end_piece = [&](float x0, float x1, bool at_start, bool at_end) {
            ClipPlane cuts[2];
            int count = 0;
            if (at_start && std::abs(pl.miter_start_m) > 1e-3f) {
                cuts[count++] = plane(-d, 0.0f, -pl.miter_start_m, -w * 0.5f, 0.0f, d * 0.5f);
                x0 -= std::max(0.0f, -pl.miter_start_m);
            }
            if (at_end && std::abs(pl.miter_end_m) > 1e-3f) {
                cuts[count++] = plane(d, 0.0f, -pl.miter_end_m, w * 0.5f, 0.0f, d * 0.5f);
                x1 += std::max(0.0f, -pl.miter_end_m);
            }
            module_box(pl, st, (x0 + x1) * 0.5f, h * 0.5f, 0.0f, x1 - x0, h, d, cuts, count);
        };
        const FacadeOpening o = opt_.pierce_openings ? facade_opening(pl.piece_id, w, h, b_.facade_material) : FacadeOpening{};
        if (!(o.open_w > 0.0f)) {
            end_piece(-w * 0.5f, w * 0.5f, true, true);
            return;
        }
        end_piece(-w * 0.5f, -w * 0.5f + o.jamb_m, true, false);
        end_piece(w * 0.5f - o.jamb_m, w * 0.5f, false, true);
        module_box(pl, st, 0.0f, h - o.lintel_m * 0.5f, 0.0f, o.open_w, o.lintel_m, d);
        module_box(pl, st, 0.0f, o.sill_m * 0.5f, 0.0f, o.open_w, o.sill_m, d);
        if (o.glazed && opt_.glazing) {
            st.kind = StructuralKind::Glazing;
            st.material = &glass_;
            st.bearing = false;
            st.color = {0.24f, 0.36f, 0.46f};
            module_box(pl, st, 0.0f, o.sill_m + o.open_h * 0.5f, 0.0f, o.open_w, o.open_h, 0.04f);
        }
    }

    const std::vector<std::vector<Vec3f>>* clip_for_floor(uint32_t floor) const {
        if (clip_.empty()) return nullptr;
        std::size_t k = 0;
        for (std::size_t i = 0; i < tiers_.size(); ++i) {
            if (floor < b_.floors && floor >= tiers_[i].first_floor) k = i;
        }
        if (floor == b_.floors) k = tiers_.size() - 1;
        return &clip_[k];
    }

    // Rectangle of the building frame covered by a module that is parallel to it.
    std::vector<Vec3f> local_rect(const ModularPlacement& pl) const {
        const float dx = pl.world_pos.x - b_.center.x, dz = pl.world_pos.z - b_.center.z;
        const float x = dx * cos_ + dz * sin_, z = -dx * sin_ + dz * cos_;
        const float rel = pl.yaw_rad - b_.yaw_rad;
        const float c = std::cos(rel), s = std::sin(rel), hw = pl.scale.x * 0.5f, hd = pl.scale.z * 0.5f;
        auto at = [&](float u, float v) { return Vec3f{x + u * c - v * s, 0.0f, z + u * s + v * c}; };
        return {at(-hw, -hd), at(hw, -hd), at(hw, hd), at(-hw, hd)};
    }

    void clipped_module(const ModularPlacement& pl, const Style& st, float y0, float y1) {
        const float base = pl.world_pos.y - b_.center.y;
        const std::vector<Vec3f> rect = local_rect(pl);
        // The slab of level L rests on the walls of level L - 1.
        const uint32_t support = pl.piece_id == "floor_slab" && pl.floor_index > 0 && pl.floor_index < b_.floors
                                     ? pl.floor_index - 1u : pl.floor_index;
        for (const auto& part : *clip_for_floor(support)) prism(st, clip_poly_to_convex_xz(rect, part), base + y0, base + y1);
    }

    void slab(const ModularPlacement& pl, Style st) {
        const bool top = pl.floor_index == b_.floors && !b_.has_attic;
        st.kind = top ? StructuralKind::RoofSlab : StructuralKind::FloorSlab;
        st.material = &concrete_;
        st.bearing = true;
        st.color = {0.64f, 0.63f, 0.61f};
        if (clip_.empty()) module_box(pl, st, 0.0f, pl.scale.y * 0.5f, 0.0f, pl.scale.x, pl.scale.y, pl.scale.z);
        else clipped_module(pl, st, 0.0f, pl.scale.y);
    }

    void inner_wall(const ModularPlacement& pl, const Style& st, float y0, float y1) {
        if (clip_.empty()) module_box(pl, st, 0.0f, (y0 + y1) * 0.5f, 0.0f, pl.scale.x, y1 - y0, pl.scale.z);
        else clipped_module(pl, st, y0, y1);
    }

    // Climbs from the local -Z end to the +Z end.
    void flight(const ModularPlacement& pl, Style st) {
        const float w = pl.scale.x, rise = pl.scale.y, run = pl.scale.z;
        st.kind = StructuralKind::Stair;
        st.material = &concrete_;
        st.color = {0.62f, 0.60f, 0.57f};
        const uint32_t n = stair_steps_for_rise(rise);
        const float r = rise / static_cast<float>(n), g = run / static_cast<float>(n);
        const bool on_ground = pl.world_pos.y < lowest_y_ + 0.05f;
        for (uint32_t k = 0; k < n; ++k) {
            const float z0 = -run * 0.5f + static_cast<float>(k) * g, y1 = static_cast<float>(k + 1) * r;
            const float soffit = static_cast<float>(k) * r - kStairWaistM;
            const float y0 = on_ground ? std::max(0.0f, soffit) : soffit;
            const ClipPlane under = plane(0.0f, -g, r, 0.0f, soffit, z0);
            module_box(pl, st, 0.0f, (y0 + y1) * 0.5f, z0 + g * 0.5f, w, y1 - y0, g, &under, 1);
        }
    }

    // ---- Roof -----------------------------------------------------------------------------------------------------

    // Sloped slab above the edge a -> b of an outline. Its lower face passes through the edge at height y (its upper
    // face when `outer`), and rises inwards. `cuts` bound it sideways and at the ridge.
    void roof_panel(const Style& st, const Vec3f& a, const Vec3f& b, float y, float slope, float overhang, bool outer,
                    float y_max, std::vector<ClipPlane> cuts, const Vec3f& lo, const Vec3f& hi) {
        const float ex = b.x - a.x, ez = b.z - a.z, el = std::max(1e-4f, std::sqrt(ex * ex + ez * ez));
        const float ix = -ez / el, iz = ex / el; // Inwards
        const float lift = kRoofThicknessM * std::sqrt(1.0f + slope * slope);
        const float up = outer ? 0.0f : lift, down = outer ? -lift : 0.0f;
        cuts.push_back(plane(-ix * slope, 1.0f, -iz * slope, a.x, y + up, a.z));
        cuts.push_back(plane(ix * slope, -1.0f, iz * slope, a.x, y + down, a.z));
        cuts.push_back(plane(-ix, 0.0f, -iz, a.x - ix * overhang, 0.0f, a.z - iz * overhang));
        Vec3f l = lo, h = hi;
        l.y = outer ? y : y - overhang * slope;
        h.y = y_max;
        convex(st, cuts, l, h);
    }

    static void grow(Vec3f& lo, Vec3f& hi, const std::vector<Vec3f>& poly, float pad) {
        for (const auto& p : poly) {
            lo.x = std::min(lo.x, p.x - pad); lo.z = std::min(lo.z, p.z - pad);
            hi.x = std::max(hi.x, p.x + pad); hi.z = std::max(hi.z, p.z + pad);
        }
    }

    void parapets(const Style& base, const BuildingTier& tier, const BuildingTier* above, float y) {
        Style st = base;
        st.kind = StructuralKind::ExteriorWall;
        st.material = b_.facade_material == "glass" ? &concrete_ : &b_.facade_material;
        st.color = pal_.wall_alt;
        const auto& o = tier.outline;
        const std::size_t n = o.size();
        const std::vector<Vec3f> inner = offset_polygon_xz(o, kParapetThicknessM);
        if (inner.size() != n) return;
        for (std::size_t i = 0; i < n; ++i) {
            const Vec3f a = o[i], d = o[(i + 1) % n] - o[i];
            const Vec3f ia = inner[i], id = inner[(i + 1) % n] - inner[i];
            // Stretches of the edge that carry the walls of the next tier get no parapet.
            std::vector<float> ts{0.0f, 1.0f};
            const float len2 = d.x * d.x + d.z * d.z;
            if (above) {
                for (const auto& p : above->outline) {
                    const float t = ((p.x - a.x) * d.x + (p.z - a.z) * d.z) / std::max(1e-6f, len2);
                    if (t > 1e-3f && t < 1.0f - 1e-3f) ts.push_back(t);
                }
                std::sort(ts.begin(), ts.end());
            }
            for (std::size_t k = 0; k + 1 < ts.size(); ++k) {
                if (ts[k + 1] - ts[k] < 1e-3f) continue;
                if (above) {
                    const Vec3f m = a + d * ((ts[k] + ts[k + 1]) * 0.5f);
                    const float el = std::sqrt(len2);
                    if (point_in_poly_xz(m.x - d.z / el * 0.05f, m.z + d.x / el * 0.05f, above->outline)) continue;
                }
                auto inner_at = [&](float t) { return ia + id * (t <= 0.0f || t >= 1.0f ? t : std::clamp(
                    ((a.x + d.x * t - ia.x) * id.x + (a.z + d.z * t - ia.z) * id.z) / std::max(1e-6f, id.x * id.x + id.z * id.z), 0.0f, 1.0f)); };
                prism(st, {a + d * ts[k], a + d * ts[k + 1], inner_at(ts[k + 1]), inner_at(ts[k])}, y, y + kParapetHeightM);
            }
        }
    }

    void gable_wall(const Style& base, const std::vector<Vec3f>& footprint, float y, std::vector<ClipPlane> slopes, float y_max) {
        Style st = base;
        st.kind = StructuralKind::ExteriorWall;
        st.material = b_.facade_material == "glass" ? &concrete_ : &b_.facade_material;
        st.color = pal_.wall;
        Vec3f lo{1e9f, y, 1e9f}, hi{-1e9f, y_max, -1e9f};
        grow(lo, hi, footprint, 0.0f);
        convex(st, slopes, lo, hi);
    }

    // Gable or hip roof over an axis-aligned rectangle. With `joins` the +Z end runs into the roof of the street wing.
    void pitched(const Style& st, const LocalRect& r, float y, bool along_x, bool hip, bool joins) {
        const float s = kPitchedSlope, t = kFacadeThicknessM;
        const float half = (along_x ? r.max_z - r.min_z : r.max_x - r.min_x) * 0.5f;
        const float y_max = y + half * s + kRoofThicknessM * std::sqrt(1.0f + s * s);
        const std::vector<Vec3f> c = {{r.min_x, 0, r.min_z}, {r.max_x, 0, r.min_z}, {r.max_x, 0, r.max_z}, {r.min_x, 0, r.max_z}};
        const float mx = (r.min_x + r.max_x) * 0.5f, mz = (r.min_z + r.max_z) * 0.5f;
        Vec3f lo{1e9f, 0, 1e9f}, hi{-1e9f, 0, -1e9f};
        grow(lo, hi, c, hip ? kEaveOverhangM : 0.0f);
        if (along_x) { lo.z = r.min_z - kEaveOverhangM; hi.z = r.max_z + kEaveOverhangM; }
        else { lo.x = r.min_x - kEaveOverhangM; hi.x = r.max_x + kEaveOverhangM; }
        if (joins) hi.z = r.max_z + half;
        // Edges: 0 = -Z, 1 = +X, 2 = +Z, 3 = -X
        for (int i = 0; i < 4; ++i) {
            const bool eave = along_x ? (i == 0 || i == 2) : (i == 1 || i == 3);
            if (!eave && !hip) continue;
            if (joins && i == 2) continue;
            const Vec3f& a = c[static_cast<std::size_t>(i)];
            const Vec3f& b = c[static_cast<std::size_t>((i + 1) % 4)];
            std::vector<ClipPlane> cuts;
            if (hip) { // 45 degree hips through both corners
                const float ix = i == 1 ? -1.0f : i == 3 ? 1.0f : 0.0f, iz = i == 0 ? 1.0f : i == 2 ? -1.0f : 0.0f;
                const float dx = iz, dz = -ix; // Direction a -> b
                if (!(joins && i == 3)) cuts.push_back(plane(ix - dx, 0.0f, iz - dz, a.x, 0.0f, a.z));
                if (!(joins && i == 1)) cuts.push_back(plane(ix + dx, 0.0f, iz + dz, b.x, 0.0f, b.z));
            }
            if (joins && (i == 1 || i == 3)) { // Valley with the roof of the street wing
                const float sx = i == 1 ? 1.0f : -1.0f;
                cuts.push_back(plane(sx, 0.0f, 1.0f, i == 1 ? r.max_x : r.min_x, 0.0f, r.max_z));
            }
            if (along_x && eave) cuts.push_back(plane(0, 0, i == 0 ? 1.0f : -1.0f, 0, 0, mz));
            if (!along_x && eave) cuts.push_back(plane(i == 3 ? 1.0f : -1.0f, 0, 0, mx, 0, 0));
            roof_panel(st, a, b, y, s, kEaveOverhangM, false, y_max, cuts, lo, hi);
        }
        if (hip) return;
        for (int end = 0; end < 2; ++end) {
            if (joins && end == 1) continue;
            std::vector<Vec3f> foot;
            std::vector<ClipPlane> slopes;
            if (along_x) {
                const float x0 = end == 0 ? r.min_x : r.max_x - t, x1 = x0 + t;
                foot = {{x0, 0, r.min_z}, {x1, 0, r.min_z}, {x1, 0, r.max_z}, {x0, 0, r.max_z}};
                slopes = {plane(0, 1, -s, 0, y, r.min_z), plane(0, 1, s, 0, y, r.max_z)};
            } else {
                const float z0 = end == 0 ? r.min_z : r.max_z - t, z1 = z0 + t;
                foot = {{r.min_x, 0, z0}, {r.max_x, 0, z0}, {r.max_x, 0, z1}, {r.min_x, 0, z1}};
                slopes = {plane(-s, 1, 0, r.min_x, y, 0), plane(s, 1, 0, r.max_x, y, 0)};
            }
            gable_wall(st, foot, y, slopes, y_max);
        }
    }

    void sawtooth(const Style& st, const LocalRect& r, float y) {
        const int teeth = std::max(1, static_cast<int>(std::round((r.max_x - r.min_x) / 6.0f)));
        const float run = (r.max_x - r.min_x) / static_cast<float>(teeth), rise = std::min(2.0f, run * 0.36f), s = rise / run;
        const float lift = kRoofThicknessM * std::sqrt(1.0f + s * s);
        for (int i = 0; i < teeth; ++i) {
            const float x0 = r.min_x + run * static_cast<float>(i), x1 = x0 + run;
            const Vec3f lo{x0, 0, r.min_z}, hi{x1, 0, r.max_z};
            roof_panel(st, {x0, 0, r.max_z}, {x0, 0, r.min_z}, y, s, 0.0f, false, y + rise + lift, {}, lo, hi);
            for (int end = 0; end < 2; ++end) {
                const float z0 = end == 0 ? r.min_z : r.max_z - 0.2f, z1 = z0 + 0.2f;
                gable_wall(st, {{x0, 0, z0}, {x1, 0, z0}, {x1, 0, z1}, {x0, 0, z1}}, y, {plane(-s, 1, 0, x0, y, 0)}, y + rise);
            }
            if (opt_.glazing) {
                Style g = st;
                g.kind = StructuralKind::Glazing;
                g.material = &glass_;
                g.bearing = false;
                g.color = {0.30f, 0.44f, 0.54f};
                prism(g, {{x1 - 0.06f, 0, r.min_z + 0.2f}, {x1, 0, r.min_z + 0.2f}, {x1, 0, r.max_z - 0.2f}, {x1 - 0.06f, 0, r.max_z - 0.2f}},
                      y, y + rise - 0.06f * s);
            }
        }
    }

    void shell(const Style& st, const std::vector<Vec3f>& outline, const MansardShape& m, float y) {
        const std::size_t n = outline.size();
        const float s = m.rise / m.run;
        Vec3f lo{1e9f, 0, 1e9f}, hi{-1e9f, 0, -1e9f};
        for (std::size_t i = 0; i < n; ++i) {
            const Vec3f &a = outline[i], &b = outline[(i + 1) % n], &ca = m.crown[i], &cb = m.crown[(i + 1) % n];
            lo = {1e9f, 0, 1e9f};
            hi = {-1e9f, 0, -1e9f};
            grow(lo, hi, {a, b, ca, cb}, 0.4f);
            roof_panel(st, a, b, y, s, 0.0f, true, y + m.rise, {keep_left(ca, a), keep_left(b, cb)}, lo, hi);
        }
        Style cap = st;
        cap.color = {pal_.roof.x * 1.25f, pal_.roof.y * 1.25f, pal_.roof.z * 1.25f};
        for (const auto& part : convex_parts_xz(m.crown)) prism(cap, part, y + m.rise, y + m.rise + kRoofThicknessM);
    }

    void dome(const Style& st, const std::vector<Vec3f>& outline, float y) {
        Vec3f mid{0, 0, 0};
        for (const auto& p : outline) mid = mid + p;
        mid = mid * (1.0f / static_cast<float>(outline.size()));
        const float radius = narrowest_span(outline) * 0.5f;
        const float k[4] = {1.0f, 0.84f, 0.52f, 0.12f}, hgt[4] = {0.0f, 0.24f, 0.44f, 0.54f};
        for (int i = 0; i < 3; ++i) {
            const float y0 = y + radius * hgt[i], y1 = y + radius * hgt[i + 1];
            std::vector<ClipPlane> planes;
            Vec3f lo{1e9f, 0, 1e9f}, hi{-1e9f, 0, -1e9f};
            grow(lo, hi, outline, 0.0f);
            lo.y = y0;
            hi.y = y1;
            const std::size_t n = outline.size();
            for (std::size_t e = 0; e < n; ++e) {
                const Vec3f a = mid + (outline[e] - mid) * k[i], b = mid + (outline[(e + 1) % n] - mid) * k[i];
                const Vec3f a1 = mid + (outline[e] - mid) * k[i + 1];
                const float ex = b.x - a.x, ez = b.z - a.z, el = std::max(1e-4f, std::sqrt(ex * ex + ez * ez));
                const float in = ((a1.x - a.x) * -ez + (a1.z - a.z) * ex) / el;
                planes.push_back(plane(ez / el, in / (y1 - y0), -ex / el, a.x, y0, a.z));
            }
            convex(st, planes, lo, hi);
        }
    }

    void roof(const ModularPlacement& pl, Style st) {
        st.kind = StructuralKind::RoofSlab;
        st.material = b_.zone == BuildingZone::Residential && b_.roof_style != RoofStyle::FlatParapet ? &wood_ : &concrete_;
        st.bearing = true;
        st.color = pal_.roof;
        st.floor = pl.floor_index;
        const float fh = b_.floor_height_m;
        for (std::size_t i = 0; i + 1 < tiers_.size(); ++i) {
            parapets(st, tiers_[i], &tiers_[i + 1], static_cast<float>(tiers_[i].first_floor + tiers_[i].floor_count) * fh);
        }
        const BuildingTier& top = tiers_.back();
        const float y = static_cast<float>(b_.floors) * fh;
        switch (roof_form(b_, top)) {
            case RoofForm::Shell: {
                const MansardShape m = mansard_shape(top.outline, b_.roof_style);
                if (!m.crown.empty()) shell(st, top.outline, m, y);
                else parapets(st, top, nullptr, y);
                break;
            }
            case RoofForm::Pitched: {
                const bool hip = b_.roof_style == RoofStyle::Hip;
                pitched(st, top.parts[0], y, ridge_along_x(top), hip, false);
                for (std::size_t i = 1; i < top.parts.size(); ++i) pitched(st, top.parts[i], y, false, hip, true);
                break;
            }
            case RoofForm::Sawtooth:
                for (const auto& r : top.parts) sawtooth(st, r, y);
                break;
            case RoofForm::Dome: dome(st, top.outline, y); break;
            default: parapets(st, top, nullptr, y); break;
        }
    }

    // Window box standing on the slope of a mansard. The module origin is on the outline, at the height of the top slab.
    void dormer(const ModularPlacement& pl, Style st) {
        const MansardShape m = mansard_shape(tiers_.back().outline, b_.roof_style);
        if (m.crown.empty()) return;
        const float w = pl.scale.x, h = pl.scale.y, base = 0.5f;
        const float s = m.rise / m.run;
        const float z_front = -base / s - 0.05f, z_back = -(base + h) / s;
        st.kind = StructuralKind::RoofSlab;
        st.material = &wood_;
        st.color = pal_.wall_alt;
        const ClipPlane slope = plane(0.0f, -1.0f, -s, 0.0f, 0.0f, 0.0f);
        module_box(pl, st, 0.0f, base + h * 0.5f, (z_front + z_back) * 0.5f, w, h, z_front - z_back, &slope, 1);
        if (!opt_.glazing) return;
        st.kind = StructuralKind::Glazing;
        st.material = &glass_;
        st.color = {0.24f, 0.36f, 0.46f};
        module_box(pl, st, 0.0f, base + h * 0.52f, z_front + 0.02f, w * 0.66f, h * 0.7f, 0.04f);
    }

    void turret(const ModularPlacement& pl, Style st) {
        const float r = pl.scale.x * 0.5f, h = pl.scale.y;
        const float dx = pl.world_pos.x - b_.center.x, dz = pl.world_pos.z - b_.center.z;
        const Vec3f mid{dx * cos_ + dz * sin_, 0.0f, -dx * sin_ + dz * cos_};
        const float y = pl.world_pos.y - b_.center.y;
        std::vector<Vec3f> ring;
        for (int i = 0; i < 8; ++i) {
            const float a = (static_cast<float>(i) + 0.5f) * 0.78539816f;
            ring.push_back({mid.x + std::cos(a) * r, 0.0f, mid.z + std::sin(a) * r});
        }
        st.kind = StructuralKind::ExteriorWall;
        st.material = b_.facade_material == "glass" ? &concrete_ : &b_.facade_material;
        st.color = pal_.wall_alt;
        const uint32_t storeys = std::max(1u, static_cast<uint32_t>(std::round(h / b_.floor_height_m)));
        const float sh = h / static_cast<float>(storeys);
        for (uint32_t i = 0; i < storeys; ++i) {
            st.floor = pl.floor_index + i;
            prism(st, ring, y + sh * static_cast<float>(i), y + sh * static_cast<float>(i + 1));
        }
        std::vector<ClipPlane> cone;
        const float ch = r * 2.4f;
        for (std::size_t i = 0; i < ring.size(); ++i) {
            const Vec3f& a = ring[i];
            const Vec3f& b = ring[(i + 1) % ring.size()];
            const float ex = b.x - a.x, ez = b.z - a.z, el = std::sqrt(ex * ex + ez * ez);
            const float in = r * std::cos(0.39269908f);
            cone.push_back(plane(ez / el, in / ch, -ex / el, a.x, y + h, a.z));
        }
        Vec3f lo{1e9f, 0, 1e9f}, hi{-1e9f, 0, -1e9f};
        grow(lo, hi, ring, 0.0f);
        lo.y = y + h;
        hi.y = y + h + ch;
        st.kind = StructuralKind::RoofSlab;
        st.color = pal_.roof;
        convex(st, cone, lo, hi);
    }

    // ---- Furniture ------------------------------------------------------------------------------------------------

    void furniture() {
        for (const auto& fp : b_.floorplans) {
            const float fy = fp.elevation_y - b_.center.y;
            for (const auto& room : fp.rooms) {
                for (const auto& f : room.furniture) piece(f, fp.floor_index, fy);
            }
        }
    }

    void piece(const InteriorFurniture& f, uint32_t floor, float fy) {
        ModularPlacement pl;
        pl.world_pos = b_.local_to_world({f.local_pos.x, fy + f.local_pos.y, f.local_pos.z});
        pl.yaw_rad = b_.yaw_rad + f.local_yaw;
        const Style st{StructuralKind::Furniture, &wood_, false, floor, next_group_++, furniture_color(f.kind)};
        const float w = f.size.x, h = f.size.y, d = f.size.z;
        if (f.kind == "table" || f.kind == "desk" || f.kind == "bench") {
            const float top = 0.05f, leg = 0.06f;
            module_box(pl, st, 0.0f, h - top * 0.5f, 0.0f, w, top, d);
            for (float sx : {-1.0f, 1.0f}) {
                module_box(pl, st, sx * (w * 0.5f - leg), (h - top) * 0.5f, 0.0f, leg, h - top, d * 0.8f);
            }
        } else if (f.kind == "chair") {
            const float seat = h * 0.5f;
            module_box(pl, st, 0.0f, seat - 0.03f, 0.0f, w, 0.06f, d);
            module_box(pl, st, 0.0f, (seat - 0.06f) * 0.5f, 0.0f, w * 0.7f, seat - 0.06f, d * 0.7f);
            module_box(pl, st, 0.0f, (seat + h) * 0.5f, -d * 0.5f + 0.03f, w, h - seat, 0.06f);
        } else if (f.kind == "sofa" || f.kind == "armchair") {
            const float seat = h * 0.5f, arm = 0.16f, back = 0.22f;
            module_box(pl, st, 0.0f, seat * 0.5f, 0.0f, w, seat, d);
            module_box(pl, st, 0.0f, (seat + h) * 0.5f, -d * 0.5f + back * 0.5f, w, h - seat, back);
            for (float sx : {-1.0f, 1.0f}) {
                module_box(pl, st, sx * (w - arm) * 0.5f, seat + h * 0.1f, back * 0.5f, arm, h * 0.2f, d - back);
            }
        } else if (f.kind == "bed") {
            const float board = 0.08f, base = h * 0.75f;
            module_box(pl, st, 0.0f, h * 0.5f, -d * 0.5f + board * 0.5f, w, h, board);
            module_box(pl, st, 0.0f, base * 0.5f, board * 0.5f, w, base, d - board);
            Style pillow = st;
            pillow.color = {0.93f, 0.93f, 0.91f};
            module_box(pl, pillow, 0.0f, base + h * 0.08f, -d * 0.5f + board + 0.22f, w * 0.85f, h * 0.16f, 0.4f);
        } else {
            module_box(pl, st, 0.0f, h * 0.5f, 0.0f, w, h, d);
        }
    }
};

} // namespace

float roof_headroom_at(const BuildingSpec& b, float x, float z) {
    const std::vector<BuildingTier> tiers = building_tiers(b);
    const BuildingTier& top = tiers.back();
    const RoofForm form = roof_form(b, top);
    if (form == RoofForm::Shell) {
        const MansardShape m = mansard_shape(top.outline, b.roof_style);
        if (m.crown.empty() || !point_in_poly_xz(x, z, top.outline)) return 0.0f;
        float edge = std::numeric_limits<float>::max();
        const std::size_t n = top.outline.size();
        for (std::size_t i = 0; i < n; ++i) {
            const Vec3f& p = top.outline[i];
            const Vec3f& q = top.outline[(i + 1) % n];
            const float ex = q.x - p.x, ez = q.z - p.z, el = std::max(1e-4f, std::sqrt(ex * ex + ez * ez));
            const float t = std::clamp(((x - p.x) * ex + (z - p.z) * ez) / (el * el), 0.0f, 1.0f);
            const float dx = x - p.x - ex * t, dz = z - p.z - ez * t;
            edge = std::min(edge, std::sqrt(dx * dx + dz * dz));
        }
        const float slope = m.rise / m.run;
        return std::clamp(edge * slope - kRoofThicknessM * std::sqrt(1.0f + slope * slope), 0.0f, m.rise);
    }
    if (form == RoofForm::Pitched) {
        const LocalRect& r = top.parts.front();
        const float ex = std::min(x - r.min_x, r.max_x - x), ez = std::min(z - r.min_z, r.max_z - z);
        const float run = b.roof_style == RoofStyle::Hip ? std::min(ex, ez) : (ridge_along_x(top) ? ez : ex);
        return std::max(0.0f, run * kPitchedSlope);
    }
    return 0.0f;
}

void visit_building_solids(const BuildingSpec& b, const BuildingSolidOptions& options,
                           const std::function<void(const StructuralElement&, const Vec3f&)>& visit) {
    SolidEmitter(b, options, visit).run();
}

Vec3f building_wall_color(const BuildingSpec& b) {
    static const Vec3f residential[4] = {{0.84f, 0.69f, 0.54f}, {0.88f, 0.83f, 0.74f}, {0.76f, 0.48f, 0.40f}, {0.73f, 0.77f, 0.71f}};
    static const Vec3f commercial[4] = {{0.82f, 0.75f, 0.64f}, {0.66f, 0.40f, 0.32f}, {0.78f, 0.79f, 0.81f}, {0.72f, 0.66f, 0.58f}};
    static const Vec3f glass[4] = {{0.34f, 0.58f, 0.88f}, {0.28f, 0.66f, 0.68f}, {0.62f, 0.52f, 0.42f}, {0.46f, 0.56f, 0.68f}};
    static const Vec3f brick[4] = {{0.66f, 0.40f, 0.32f}, {0.76f, 0.48f, 0.40f}, {0.56f, 0.36f, 0.30f}, {0.70f, 0.50f, 0.40f}};
    static const Vec3f wood[4] = {{0.62f, 0.46f, 0.30f}, {0.74f, 0.70f, 0.62f}, {0.46f, 0.36f, 0.27f}, {0.55f, 0.60f, 0.58f}};
    const uint32_t k = b.id % 4u;
    if (b.is_landmark) return {0.26f, 0.62f, 0.92f};
    if (b.facade_material == "glass") return glass[k];
    if (b.facade_material == "brick") return brick[k];
    if (b.facade_material == "wood") return wood[k];
    switch (b.zone) {
    case BuildingZone::Downtown: return k % 2u == 0u ? Vec3f{0.78f, 0.74f, 0.67f} : Vec3f{0.64f, 0.63f, 0.65f};
    case BuildingZone::Historic: return k % 2u == 0u ? Vec3f{0.89f, 0.85f, 0.76f} : Vec3f{0.84f, 0.79f, 0.70f};
    case BuildingZone::Industrial: return k % 2u == 0u ? Vec3f{0.58f, 0.56f, 0.54f} : Vec3f{0.52f, 0.36f, 0.30f};
    case BuildingZone::Commercial: return commercial[k];
    default: return residential[k];
    }
}

std::vector<StructuralElement> build_structural_elements(const BuildingSpec& b, bool include_furniture) {
    std::vector<StructuralElement> out;
    out.reserve(b.placements.size() * 4u);
    BuildingSolidOptions options;
    options.furniture = include_furniture;
    visit_building_solids(b, options, [&](const StructuralElement& e, const Vec3f&) { out.push_back(e); });
    return out;
}

} // namespace sx
