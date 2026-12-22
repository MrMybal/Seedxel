#include "road_junctions.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace sx::ops::roads {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kSidewalkHeight = 0.12f;
constexpr float kMarkingLift = 0.03f;
constexpr float kMaxTrimRatio = 0.45f; // Of the edge length, so the mouths of both ends never overlap
constexpr float kCrosswalkDepth = 3.0f;
constexpr int kCornerSteps = 6;

const Vec3f kUp{0.0f, 1.0f, 0.0f};
const Vec3f kAsphalt{0.055f, 0.057f, 0.063f};
const Vec3f kPavement{0.33f, 0.32f, 0.30f};
const Vec3f kKerb{0.45f, 0.44f, 0.42f};
const Vec3f kPaint{0.80f, 0.80f, 0.78f};
const Vec3f kBallast{0.17f, 0.15f, 0.13f};
const Vec3f kDirt{0.22f, 0.15f, 0.09f};
const Vec3f kGrass{0.07f, 0.17f, 0.04f};

Vec3f cross(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

float dot(const Vec3f& a, const Vec3f& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

Vec3f lifted(Vec3f p, float dy) {
    p.y += dy;
    return p;
}

bool is_junction_road(const CurveEdge& e) {
    if (e.samples.size() < 2 || e.is_tunnel || e.is_elevated) return false;
    return e.road_class == RoadClass::Highway || e.road_class == RoadClass::Avenue ||
           e.road_class == RoadClass::Street || e.road_class == RoadClass::Alley;
}

bool is_paved(const CurveEdge& e) {
    return e.road_class != RoadClass::Rail && e.road_class != RoadClass::Path && e.road_class != RoadClass::River;
}

int road_rank(RoadClass c) {
    switch (c) {
        case RoadClass::Highway: return 3;
        case RoadClass::Avenue: return 2;
        case RoadClass::Street: return 1;
        default: return 0;
    }
}

float half_carriageway(const CurveEdge& e) { return std::clamp(e.width * 0.5f, 0.25f, 100.0f); }
float half_total(const CurveEdge& e) { return half_carriageway(e) + std::clamp(e.sidewalk_width, 0.0f, 50.0f); }

float wrap_positive(float a) {
    while (a < 0.0f) a += 2.0f * kPi;
    while (a >= 2.0f * kPi) a -= 2.0f * kPi;
    return a;
}

float heading(const Vec3f& d) { return std::atan2(d.z, d.x); }

// Outline between the mouths of two neighbouring approaches: from `a` (road direction da) to `b` (direction db),
// rounded towards the point where the two road sides would meet.
std::array<Vec3f, kCornerSteps + 1> corner_curve(const Vec3f& a, const Vec3f& da, const Vec3f& b, const Vec3f& db, float reach) {
    Vec3f control = (a + b) * 0.5f;
    const float det = da.x * db.z - da.z * db.x;
    if (std::abs(det) > 0.05f) {
        const float rx = a.x - b.x, rz = a.z - b.z;
        const float ta = (rx * db.z - rz * db.x) / det; // a - da * ta == b - db * tb
        const float tb = (rx * da.z - rz * da.x) / det;
        if (ta >= 0.0f && tb >= 0.0f && ta <= reach && tb <= reach) {
            control.x = a.x - da.x * ta;
            control.z = a.z - da.z * ta;
        }
    }
    std::array<Vec3f, kCornerSteps + 1> out;
    for (int k = 0; k <= kCornerSteps; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kCornerSteps), u = 1.0f - t;
        out[static_cast<std::size_t>(k)] = a * (u * u) + control * (2.0f * u * t) + b * (t * t);
    }
    return out;
}

// Outline of a roundabout between two approaches: the arc of radius `radius`, joined to both mouth corners.
std::array<Vec3f, kCornerSteps + 1> ring_curve(const Vec3f& center, const Vec3f& a, const Vec3f& b, float radius) {
    const float aa = std::atan2(a.z - center.z, a.x - center.x);
    const float ab = std::atan2(b.z - center.z, b.x - center.x);
    const float ra = std::hypot(a.x - center.x, a.z - center.z);
    const float rb = std::hypot(b.x - center.x, b.z - center.z);
    float sweep = wrap_positive(ab - aa);
    if (sweep > 1.95f * kPi) sweep = 0.0f; // Neighbouring mouths touch
    std::array<Vec3f, kCornerSteps + 1> out;
    for (int k = 0; k <= kCornerSteps; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kCornerSteps);
        const float blend = std::min(1.0f, 3.0f * std::sin(t * kPi));
        const float r = (ra + (rb - ra) * t) * (1.0f - blend) + radius * blend;
        const float ang = aa + sweep * t;
        out[static_cast<std::size_t>(k)] = {center.x + std::cos(ang) * r, a.y + (b.y - a.y) * t, center.z + std::sin(ang) * r};
    }
    out.front() = a;
    out.back() = b;
    return out;
}

struct CornerPair {
    std::array<Vec3f, kCornerSteps + 1> inner; // Kerb line
    std::array<Vec3f, kCornerSteps + 1> outer; // Back of the sidewalk
};

CornerPair corner_between(const CurveNetwork& net, const RoadJunction& j, std::size_t i) {
    const JunctionApproach& a = j.approaches[i];
    const JunctionApproach& b = j.approaches[(i + 1) % j.approaches.size()];
    const CurveEdge& ea = net.edges[a.edge_id];
    const CurveEdge& eb = net.edges[b.edge_id];
    const Vec3f ra = right_of(a.direction), rb = right_of(b.direction);
    const Vec3f ia = a.mouth + ra * half_carriageway(ea), ib = b.mouth - rb * half_carriageway(eb);
    const Vec3f oa = a.mouth + ra * half_total(ea), ob = b.mouth - rb * half_total(eb);
    if (j.is_roundabout) {
        const float walk = std::max({1.5f, ea.sidewalk_width, eb.sidewalk_width});
        return {ring_curve(j.center, ia, ib, j.roundabout_radius_m), ring_curve(j.center, oa, ob, j.roundabout_radius_m + walk)};
    }
    const float reach = std::max(a.trim_m, b.trim_m) + 3.0f * std::max(half_total(ea), half_total(eb));
    return {corner_curve(ia, a.direction, ib, b.direction, reach), corner_curve(oa, a.direction, ob, b.direction, reach)};
}

class MeshWriter {
public:
    explicit MeshWriter(bool with_colors) : with_colors_(with_colors) {}

    uint32_t vertex(const Vec3f& p, const Vec3f& n, const Vec2f& uv, const Vec3f& color) {
        positions->push_back(p);
        normals->push_back(n);
        uvs->push_back(uv);
        if (with_colors_) colors->push_back(color);
        return static_cast<uint32_t>(positions->size() - 1u);
    }

    void index(uint32_t a, uint32_t b, uint32_t c) {
        indices->push_back(a);
        indices->push_back(b);
        indices->push_back(c);
    }

    // Flat triangle whose front face looks towards `facing`.
    void triangle(const Vec3f& a, const Vec3f& b, const Vec3f& c, const Vec3f& facing, const Vec3f& color) {
        Vec3f n = cross(b - a, c - a);
        if (dot(n, n) < 1.0e-10f) return;
        const bool flip = dot(n, facing) < 0.0f;
        n = normalize(flip ? n * -1.0f : n);
        const uint32_t ia = vertex(a, n, {a.x * 0.1f, a.z * 0.1f}, color);
        const uint32_t ib = vertex(b, n, {b.x * 0.1f, b.z * 0.1f}, color);
        const uint32_t ic = vertex(c, n, {c.x * 0.1f, c.z * 0.1f}, color);
        if (flip) index(ia, ic, ib);
        else index(ia, ib, ic);
    }

    void quad(const Vec3f& a, const Vec3f& b, const Vec3f& c, const Vec3f& d, const Vec3f& facing, const Vec3f& color) {
        triangle(a, b, c, facing, color);
        triangle(a, c, d, facing, color);
    }

    void box(const Vec3f& c, const Vec3f& h, const Vec3f& color) {
        const Vec3f axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        const float half[3] = {h.x, h.y, h.z};
        for (int k = 0; k < 3; ++k) {
            const Vec3f u = axes[(k + 1) % 3] * half[(k + 1) % 3], v = axes[(k + 2) % 3] * half[(k + 2) % 3];
            for (const float side : {-1.0f, 1.0f}) {
                const Vec3f n = axes[k] * side;
                const Vec3f f = c + n * half[k];
                quad(f - u - v, f + u - v, f + u + v, f - u + v, n, color);
            }
        }
    }

    std::shared_ptr<PolyMesh> finish(const std::string& material) const {
        auto mesh = std::make_shared<PolyMesh>();
        mesh->positions = positions;
        mesh->normals = normals;
        mesh->uvs = uvs;
        if (with_colors_) mesh->colors = colors;
        mesh->indices = indices;
        mesh->material_name = material;
        mesh->residency = BufferResidency::CpuOnly;
        return mesh;
    }

private:
    bool with_colors_ = false;
    std::shared_ptr<std::vector<Vec3f>> positions = std::make_shared<std::vector<Vec3f>>();
    std::shared_ptr<std::vector<Vec3f>> normals = std::make_shared<std::vector<Vec3f>>();
    std::shared_ptr<std::vector<Vec2f>> uvs = std::make_shared<std::vector<Vec2f>>();
    std::shared_ptr<std::vector<Vec3f>> colors = std::make_shared<std::vector<Vec3f>>();
    std::shared_ptr<std::vector<uint32_t>> indices = std::make_shared<std::vector<uint32_t>>();
};

struct Station {
    Vec3f position;
    Vec3f right;
    Vec3f tangent;
    float along = 0.0f;
};

// Cross-section positions of an edge between two arc lengths measured from its start.
std::vector<Station> edge_stations(const CurveEdge& edge, float from_m, float to_m) {
    std::vector<Station> out;
    const float length = edge_length_xz(edge);
    auto push = [&](const Vec3f& p, const Vec3f& t, float along) {
        const float len = std::hypot(t.x, t.z);
        const Vec3f dir = len > 1.0e-5f ? t * (1.0f / len) : Vec3f{1.0f, 0.0f, 0.0f};
        out.push_back({p, right_of({dir.x, 0.0f, dir.z}), dir, along});
    };
    if (from_m > 0.0f) {
        const EdgeFrame f = edge_frame(edge, true, from_m);
        push(f.position, f.direction, from_m);
    }
    float along = 0.0f;
    const std::size_t n = edge.samples.size();
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f& cur = edge.samples[i];
        if (i > 0) along += std::hypot(cur.x - edge.samples[i - 1].x, cur.z - edge.samples[i - 1].z);
        if ((from_m > 0.0f && along <= from_m + 1.0e-3f) || (to_m < length && along >= to_m - 1.0e-3f)) continue;
        const Vec3f& prev = edge.samples[i > 0 ? i - 1 : 0];
        const Vec3f& next = edge.samples[i + 1 < n ? i + 1 : n - 1];
        push(cur, next - prev, along);
    }
    if (to_m < length) {
        const EdgeFrame f = edge_frame(edge, false, length - to_m);
        push(f.position, f.direction * -1.0f, to_m);
    }
    return out;
}

// Strip joining two parallel offsets of the stations. Offsets go left to right for an upward face.
void append_strip(MeshWriter& w, const std::vector<Station>& st, float off0, float y0, float off1, float y1,
                  float half_width, const Vec3f& color) {
    const float v_scale = 1.0f / std::max(1.0f, 2.0f * half_width);
    const float u0 = (off0 + half_width) / (2.0f * half_width), u1 = (off1 + half_width) / (2.0f * half_width);
    const float len = std::max(1.0e-5f, std::hypot(off1 - off0, y1 - y0));
    uint32_t base = 0;
    for (std::size_t i = 0; i < st.size(); ++i) {
        const Station& s = st[i];
        const Vec3f across = s.right * ((off1 - off0) / len) + kUp * ((y1 - y0) / len);
        const Vec3f n = normalize(cross(across, s.tangent));
        const uint32_t a = w.vertex(lifted(s.position + s.right * off0, y0), n, {u0, s.along * v_scale}, color);
        const uint32_t b = w.vertex(lifted(s.position + s.right * off1, y1), n, {u1, s.along * v_scale}, color);
        if (i > 0) {
            w.index(base, base + 1u, a);
            w.index(base + 1u, b, a);
        }
        base = a;
    }
}

// Painted rectangle on the carriageway. Distances run along the edge from its start, offsets to the right.
void append_marking(MeshWriter& w, const CurveEdge& edge, bool from_start, float s0, float s1, float off0, float off1, float y) {
    const EdgeFrame f0 = edge_frame(edge, from_start, s0), f1 = edge_frame(edge, from_start, s1);
    const Vec3f r0 = right_of(f0.direction), r1 = right_of(f1.direction);
    w.quad(lifted(f0.position + r0 * off0, y), lifted(f1.position + r1 * off0, y), lifted(f1.position + r1 * off1, y),
           lifted(f0.position + r0 * off1, y), kUp, kPaint);
}

struct EdgeSpan {
    float trim_start = 0.0f, trim_end = 0.0f; // Replaced by a junction surface
    float mark_start = 0.0f, mark_end = 0.0f; // Lane lines stop before the crosswalk and the stop line
    bool miter_start = false, miter_end = false;
    Vec3f right_start{}, right_end{};
};

void append_junction_surface(MeshWriter& w, const CurveNetwork& net, const RoadJunction& j, float y) {
    const Vec3f center = lifted(j.center, y);
    for (std::size_t i = 0; i < j.approaches.size(); ++i) {
        const JunctionApproach& a = j.approaches[i];
        const float half = half_carriageway(net.edges[a.edge_id]);
        const Vec3f r = right_of(a.direction);
        w.triangle(center, lifted(a.mouth - r * half, y), lifted(a.mouth + r * half, y), kUp, kAsphalt);
        const CornerPair c = corner_between(net, j, i);
        for (std::size_t k = 0; k < static_cast<std::size_t>(kCornerSteps); ++k) {
            const Vec3f in0 = lifted(c.inner[k], y), in1 = lifted(c.inner[k + 1], y);
            w.triangle(center, in0, in1, kUp, kAsphalt);
            const Vec3f out0 = c.outer[k], out1 = c.outer[k + 1];
            if (std::hypot(out0.x - c.inner[k].x, out0.z - c.inner[k].z) + std::hypot(out1.x - c.inner[k + 1].x, out1.z - c.inner[k + 1].z) < 0.1f) continue;
            const Vec3f top0 = lifted(in0, kSidewalkHeight), top1 = lifted(in1, kSidewalkHeight);
            const Vec3f mid = (in0 + in1) * 0.5f;
            w.quad(in0, in1, top1, top0, {center.x - mid.x, 0.0f, center.z - mid.z}, kKerb);
            w.quad(top0, top1, lifted(out1, y + kSidewalkHeight), lifted(out0, y + kSidewalkHeight), kUp, kPavement);
        }
    }
    if (!j.is_roundabout) return;
    const float island = std::max(2.0f, j.roundabout_radius_m - 7.5f);
    constexpr int kSides = 24;
    const Vec3f top = lifted(center, 0.55f);
    for (int k = 0; k < kSides; ++k) {
        const float a0 = 2.0f * kPi * static_cast<float>(k) / kSides, a1 = 2.0f * kPi * static_cast<float>(k + 1) / kSides;
        const Vec3f d0{std::cos(a0), 0.0f, std::sin(a0)}, d1{std::cos(a1), 0.0f, std::sin(a1)};
        const Vec3f p0 = center + d0 * island, p1 = center + d1 * island;
        w.quad(p0, p1, lifted(p1, 0.18f), lifted(p0, 0.18f), d0 + d1, kKerb);
        const Vec3f g0 = lifted(center + d0 * (island - 0.35f), 0.18f), g1 = lifted(center + d1 * (island - 0.35f), 0.18f);
        w.quad(lifted(p0, 0.18f), lifted(p1, 0.18f), g1, g0, kUp, kKerb);
        w.triangle(top, g0, g1, kUp, kGrass);
    }
}

std::shared_ptr<const PolyMesh> traffic_light_mesh() {
    MeshWriter w(true);
    const Vec3f steel{0.09f, 0.10f, 0.11f};
    w.box({0.0f, 1.9f, 0.0f}, {0.07f, 1.9f, 0.07f}, steel);
    w.box({0.0f, 3.45f, 0.12f}, {0.17f, 0.50f, 0.12f}, {0.02f, 0.02f, 0.02f});
    w.box({0.0f, 3.78f, 0.25f}, {0.10f, 0.10f, 0.02f}, {0.85f, 0.03f, 0.02f});
    w.box({0.0f, 3.45f, 0.25f}, {0.10f, 0.10f, 0.02f}, {0.45f, 0.22f, 0.01f});
    w.box({0.0f, 3.12f, 0.25f}, {0.10f, 0.10f, 0.02f}, {0.02f, 0.28f, 0.07f});
    return w.finish("SeedxelTrafficLight");
}

// Regular polygon plate facing +Z on a post; `start` is the angle of its first corner.
std::shared_ptr<const PolyMesh> sign_mesh(int sides, float start, const Vec3f& border, const Vec3f& face, const std::string& material) {
    MeshWriter w(true);
    w.box({0.0f, 1.25f, -0.04f}, {0.035f, 1.25f, 0.035f}, {0.30f, 0.31f, 0.32f});
    const Vec3f c{0.0f, 2.25f, 0.0f};
    auto plate = [&](float radius, float z, float facing, const Vec3f& color) {
        const Vec3f o{c.x, c.y, z};
        for (int k = 0; k < sides; ++k) {
            const float a0 = start + 2.0f * kPi * static_cast<float>(k) / static_cast<float>(sides);
            const float a1 = start + 2.0f * kPi * static_cast<float>(k + 1) / static_cast<float>(sides);
            w.triangle(o, {std::cos(a0) * radius, c.y + std::sin(a0) * radius, z}, {std::cos(a1) * radius, c.y + std::sin(a1) * radius, z},
                       {0.0f, 0.0f, facing}, color);
        }
    };
    plate(0.42f, 0.02f, 1.0f, border);
    plate(0.33f, 0.03f, 1.0f, face);
    plate(0.42f, 0.0f, -1.0f, {0.35f, 0.36f, 0.37f});
    return w.finish(material);
}

} // namespace

float edge_length_xz(const CurveEdge& edge) {
    float len = 0.0f;
    for (std::size_t i = 1; i < edge.samples.size(); ++i) {
        len += std::hypot(edge.samples[i].x - edge.samples[i - 1].x, edge.samples[i].z - edge.samples[i - 1].z);
    }
    return len;
}

EdgeFrame edge_frame(const CurveEdge& edge, bool from_start, float distance_m) {
    const std::size_t n = edge.samples.size();
    auto at = [&](std::size_t i) -> const Vec3f& { return edge.samples[from_start ? i : n - 1 - i]; };
    EdgeFrame frame;
    if (n == 0) return frame;
    frame.position = at(0);
    float remaining = std::max(0.0f, distance_m);
    for (std::size_t i = 1; i < n; ++i) {
        const Vec3f d = at(i) - at(i - 1);
        const float len = std::hypot(d.x, d.z);
        if (len < 1.0e-5f) continue;
        frame.direction = {d.x / len, 0.0f, d.z / len};
        frame.position = at(i - 1) + d * std::min(1.0f, remaining / len);
        if (remaining <= len) break;
        remaining -= len;
    }
    return frame;
}

std::vector<RoadJunction> compute_junctions(const CurveNetwork& net, const JunctionOptions& options) {
    std::vector<std::vector<std::pair<uint32_t, bool>>> incident(net.nodes.size());
    for (std::size_t i = 0; i < net.edges.size(); ++i) {
        const CurveEdge& e = net.edges[i];
        if (!is_junction_road(e) || !(edge_length_xz(e) > 1.0f)) continue;
        if (e.start_node < incident.size()) incident[e.start_node].push_back({static_cast<uint32_t>(i), true});
        if (e.end_node < incident.size()) incident[e.end_node].push_back({static_cast<uint32_t>(i), false});
    }

    std::vector<RoadJunction> out;
    for (std::size_t ni = 0; ni < net.nodes.size(); ++ni) {
        if (incident[ni].size() < 3u) continue;
        const CurveNode& node = net.nodes[ni];
        RoadJunction j;
        j.node_id = static_cast<uint32_t>(ni);
        j.center = node.position;
        j.is_roundabout = node.is_roundabout;

        float widest = 0.0f;
        for (const auto& [eid, at_start] : incident[ni]) {
            JunctionApproach a;
            a.edge_id = eid;
            a.at_start = at_start;
            const CurveEdge& e = net.edges[eid];
            const EdgeFrame ahead = edge_frame(e, at_start, std::min(12.0f, 0.5f * edge_length_xz(e)));
            const Vec3f d{ahead.position.x - node.position.x, 0.0f, ahead.position.z - node.position.z};
            a.direction = std::hypot(d.x, d.z) > 1.0e-3f ? normalize(d) : ahead.direction;
            widest = std::max(widest, half_total(e));
            j.approaches.push_back(a);
        }
        std::stable_sort(j.approaches.begin(), j.approaches.end(), [](const JunctionApproach& a, const JunctionApproach& b) {
            return heading(a.direction) < heading(b.direction);
        });

        const std::size_t n = j.approaches.size();
        if (j.is_roundabout) j.roundabout_radius_m = std::max(widest + 6.5f, node.roundabout_radius_m);
        for (std::size_t i = 0; i < n; ++i) {
            JunctionApproach& a = j.approaches[i];
            const CurveEdge& e = net.edges[a.edge_id];
            const float half = half_total(e);
            float trim = 0.0f;
            if (j.is_roundabout) {
                const float r = j.roundabout_radius_m;
                trim = std::sqrt(std::max(0.36f * r * r, r * r - half * half));
            } else {
                // Distance at which the side of this road meets the side of each neighbour.
                for (const std::size_t other : {(i + 1) % n, (i + n - 1) % n}) {
                    const JunctionApproach& b = j.approaches[other];
                    const float cos_t = std::clamp(dot(a.direction, b.direction), -1.0f, 1.0f);
                    const float sin_t = std::sqrt(1.0f - cos_t * cos_t);
                    if (sin_t < 0.08f && cos_t < 0.0f) continue; // Straight through
                    trim = std::max(trim, (half_total(net.edges[b.edge_id]) + half * cos_t) / std::max(0.08f, sin_t));
                }
                trim = std::clamp(trim + 1.5f, 2.0f, 40.0f);
            }
            a.trim_m = std::min(trim, kMaxTrimRatio * edge_length_xz(e));
        }
        for (JunctionApproach& a : j.approaches) {
            const EdgeFrame mouth = edge_frame(net.edges[a.edge_id], a.at_start, a.trim_m);
            a.mouth = mouth.position;
            a.direction = mouth.direction;
        }

        // Right of way.
        int top_rank = 0;
        std::size_t arterials = 0;
        for (const JunctionApproach& a : j.approaches) {
            const int rank = road_rank(net.edges[a.edge_id].road_class);
            top_rank = std::max(top_rank, rank);
            if (rank >= 2) ++arterials;
        }
        if (j.is_roundabout) {
            if (options.signs) for (JunctionApproach& a : j.approaches) a.control = JunctionControl::Yield;
        } else if (options.traffic_lights && ((arterials >= 2u && n >= 4u) || arterials >= 3u)) {
            for (JunctionApproach& a : j.approaches) a.control = JunctionControl::TrafficLight;
        } else if (options.signs) {
            // The straightest pair of the highest class keeps priority.
            std::size_t p0 = n, p1 = n;
            float straightest = 2.0f;
            for (std::size_t a = 0; a < n; ++a) {
                if (road_rank(net.edges[j.approaches[a].edge_id].road_class) != top_rank) continue;
                if (p0 == n) p0 = a;
                for (std::size_t b = a + 1; b < n; ++b) {
                    if (road_rank(net.edges[j.approaches[b].edge_id].road_class) != top_rank) continue;
                    const float c = dot(j.approaches[a].direction, j.approaches[b].direction);
                    if (c < straightest) {
                        straightest = c;
                        p0 = a;
                        p1 = b;
                    }
                }
            }
            for (std::size_t a = 0; a < n; ++a) {
                if (a != p0 && a != p1) j.approaches[a].control = top_rank >= 2 ? JunctionControl::Stop : JunctionControl::Yield;
            }
        }

        for (JunctionApproach& a : j.approaches) {
            const CurveEdge& e = net.edges[a.edge_id];
            const float room = kMaxTrimRatio * edge_length_xz(e) - a.trim_m;
            a.has_crosswalk = options.crosswalks && e.sidewalk_width >= 1.0f && e.road_class != RoadClass::Alley && room > 6.0f;
            if (a.has_crosswalk) a.crosswalk_m = 0.5f + 0.5f * kCrosswalkDepth;
            if (a.control != JunctionControl::None && room > 1.5f) a.stop_line_m = a.has_crosswalk ? kCrosswalkDepth + 1.7f : 0.6f;
        }
        for (std::size_t i = 0; i < n; ++i) {
            const JunctionApproach& a = j.approaches[i];
            j.polygon.push_back(a.mouth - right_of(a.direction) * half_total(net.edges[a.edge_id]));
            const CornerPair c = corner_between(net, j, i);
            j.polygon.insert(j.polygon.end(), c.outer.begin(), c.outer.end() - 1);
        }
        out.push_back(std::move(j));
    }
    return out;
}

std::shared_ptr<PolyMesh> build_road_mesh(const CurveNetwork& net, const RoadMeshOptions& options, RoadMeshStats& stats) {
    MeshWriter w(options.intersections);
    std::vector<RoadJunction> computed;
    if (options.intersections && net.junctions.empty()) computed = compute_junctions(net, {});
    const std::vector<RoadJunction>& junctions = net.junctions.empty() ? computed : net.junctions;

    const float y = options.deck_offset_m;
    std::vector<EdgeSpan> spans(net.edges.size());
    if (options.intersections) {
        for (const RoadJunction& j : junctions) {
            bool valid = j.approaches.size() >= 3u;
            for (const JunctionApproach& a : j.approaches) {
                valid = valid && a.edge_id < net.edges.size() && net.edges[a.edge_id].samples.size() >= 2u;
            }
            if (!valid) continue;
            ++stats.junctions;
            append_junction_surface(w, net, j, y);
            for (const JunctionApproach& a : j.approaches) {
                const CurveEdge& e = net.edges[a.edge_id];
                EdgeSpan& span = spans[a.edge_id];
                const float half = half_carriageway(e);
                const float mark = a.trim_m + std::max(a.stop_line_m + 0.6f, a.has_crosswalk ? kCrosswalkDepth + 1.0f : 0.0f);
                (a.at_start ? span.trim_start : span.trim_end) = a.trim_m;
                (a.at_start ? span.mark_start : span.mark_end) = mark;
                if (a.has_crosswalk) {
                    ++stats.crosswalks;
                    const float s0 = a.trim_m + a.crosswalk_m - 0.5f * kCrosswalkDepth;
                    const int stripes = std::max(2, static_cast<int>((2.0f * half - 0.4f) / 1.0f));
                    const float step = (2.0f * half - 0.4f) / static_cast<float>(stripes);
                    for (int k = 0; k < stripes; ++k) {
                        const float mid = -half + 0.2f + (static_cast<float>(k) + 0.5f) * step;
                        append_marking(w, e, a.at_start, s0, s0 + kCrosswalkDepth, mid - 0.25f, mid + 0.25f, y + kMarkingLift);
                    }
                }
                if (a.stop_line_m > 0.0f) {
                    ++stats.stop_lines;
                    // Seen from the junction, vehicles that arrive keeping right are on the left-hand half.
                    const float s0 = a.trim_m + a.stop_line_m;
                    const float side = options.drive_on_left ? 1.0f : -1.0f;
                    const float inner = e.lanes >= 2u ? 0.1f : -half + 0.15f;
                    const float outer = half - 0.15f;
                    if (a.control == JunctionControl::Yield) {
                        const int dashes = std::max(1, static_cast<int>((outer - inner) / 0.9f));
                        const float step = (outer - inner) / static_cast<float>(dashes);
                        for (int k = 0; k < dashes; ++k) {
                            const float o = inner + step * static_cast<float>(k);
                            append_marking(w, e, a.at_start, s0, s0 + 0.4f, side * o, side * (o + 0.6f * step), y + kMarkingLift);
                        }
                    } else {
                        append_marking(w, e, a.at_start, s0, s0 + 0.4f, side * inner, side * outer, y + kMarkingLift);
                    }
                }
            }
        }
        // Two roads meeting end to end share one mitred cross-section, so a bend leaves no wedge.
        std::vector<std::vector<std::pair<uint32_t, bool>>> ends(net.nodes.size());
        for (std::size_t i = 0; i < net.edges.size(); ++i) {
            const CurveEdge& e = net.edges[i];
            if (e.samples.size() < 2 || e.road_class == RoadClass::River) continue;
            if (e.start_node < ends.size()) ends[e.start_node].push_back({static_cast<uint32_t>(i), true});
            if (e.end_node < ends.size()) ends[e.end_node].push_back({static_cast<uint32_t>(i), false});
        }
        for (const auto& pair : ends) {
            if (pair.size() != 2u) continue;
            const EdgeFrame f0 = edge_frame(net.edges[pair[0].first], pair[0].second, 0.0f);
            const EdgeFrame f1 = edge_frame(net.edges[pair[1].first], pair[1].second, 0.0f);
            const Vec3f through = f0.direction - f1.direction;
            const float len = std::hypot(through.x, through.z);
            if (len < 0.7f) continue; // Hairpin: a miter would shoot far away
            const Vec3f right = right_of(through * (1.0f / len)) * (2.0f / len);
            for (const std::size_t k : {std::size_t{0}, std::size_t{1}}) {
                EdgeSpan& span = spans[pair[k].first];
                const bool at_start = pair[k].second;
                // `through` points away from the node along edge 0 and into the node along edge 1.
                const float sign = ((k == 0) == at_start) ? 1.0f : -1.0f;
                (at_start ? span.miter_start : span.miter_end) = true;
                (at_start ? span.right_start : span.right_end) = right * sign;
            }
        }
    }

    for (std::size_t i = 0; i < net.edges.size(); ++i) {
        const CurveEdge& e = net.edges[i];
        // Rivers share the CurveNetwork container but are water, not pavement.
        if (e.samples.size() < 2 || e.road_class == RoadClass::River) continue;
        ++stats.edges;
        const EdgeSpan& span = spans[i];
        const float length = edge_length_xz(e);
        const float half = std::max(0.05f, 0.5f * e.total_width());
        std::vector<Station> st = edge_stations(e, span.trim_start, length - span.trim_end);
        if (st.size() < 2) continue;
        if (span.miter_start) st.front().right = span.right_start;
        if (span.miter_end) st.back().right = span.right_end;

        const bool paved = is_paved(e);
        if (!options.intersections || !paved) {
            append_strip(w, st, -half, y, half, y, half, e.road_class == RoadClass::Rail ? kBallast : (paved ? kAsphalt : kDirt));
            continue;
        }
        const float road = half_carriageway(e), total = half_total(e);
        append_strip(w, st, -road, y, road, y, total, kAsphalt);
        if (total - road > 0.05f) {
            const float top = y + kSidewalkHeight;
            append_strip(w, st, -total, y - 0.25f, -total, top, total, kKerb);
            append_strip(w, st, -total, top, -road, top, total, kPavement);
            append_strip(w, st, -road, top, -road, y, total, kKerb);
            append_strip(w, st, road, y, road, top, total, kKerb);
            append_strip(w, st, road, top, total, top, total, kPavement);
            append_strip(w, st, total, top, total, y - 0.25f, total, kKerb);
        }
        const uint32_t lanes = std::min(e.lanes, 8u);
        const float line_begin = std::max(span.mark_start, 1.0f), line_end = length - std::max(span.mark_end, 1.0f);
        for (uint32_t lane = 1; lane < lanes; ++lane) {
            const float off = -road + 2.0f * road * static_cast<float>(lane) / static_cast<float>(lanes);
            for (float s = line_begin; s + 3.0f <= line_end; s += 9.0f) {
                append_marking(w, e, true, s, s + 3.0f, off - 0.08f, off + 0.08f, y + kMarkingLift);
            }
        }
    }
    return w.finish("SeedxelRoads");
}

void append_junction_furniture(const CurveNetwork& net, bool drive_on_left, InstanceSet& set, StreetFurnitureStats& stats) {
    const std::size_t before = set.count();
    set.normals.resize(before, kUp);
    set.yaw_radians.resize(before, 0.0f);
    set.scales.resize(before, 1.0f);
    set.prototype_ids.resize(before, 0u);
    set.health.resize(before, 1.0f);

    uint32_t first_id = static_cast<uint32_t>(set.prototypes.size());
    for (const InstancePrototype& p : set.prototypes) first_id = std::max(first_id, p.id + 1u);
    const float start_stop = kPi / 8.0f, start_yield = -0.5f * kPi;
    const Vec3f red{0.60f, 0.02f, 0.02f}, white{0.80f, 0.80f, 0.80f};
    set.prototypes.push_back({first_id, "TrafficLight", "traffic_light", "", 0.3f, 1.0f, 1.0f, 4u, traffic_light_mesh()});
    set.prototypes.push_back({first_id + 1u, "StopSign", "road_sign", "", 0.3f, 1.0f, 1.0f, 4u, sign_mesh(8, start_stop, white, red, "SeedxelStopSign")});
    set.prototypes.push_back({first_id + 2u, "YieldSign", "road_sign", "", 0.3f, 1.0f, 1.0f, 4u, sign_mesh(3, start_yield, red, white, "SeedxelYieldSign")});

    auto place = [&](const JunctionApproach& a, const CurveEdge& e, uint32_t proto, float side) {
        const EdgeFrame f = edge_frame(e, a.at_start, a.trim_m + a.stop_line_m);
        const float off = half_carriageway(e) + std::clamp(0.5f * e.sidewalk_width, 0.35f, 0.7f);
        const Vec3f p = f.position + right_of(f.direction) * (side * off);
        set.positions.push_back(lifted(p, 0.15f + (e.sidewalk_width > 0.05f ? kSidewalkHeight : 0.0f)));
        set.normals.push_back(kUp);
        set.yaw_radians.push_back(std::atan2(-f.direction.x, f.direction.z)); // Local +Z faces the arriving traffic
        set.scales.push_back(1.0f);
        set.prototype_ids.push_back(first_id + proto);
        set.health.push_back(1.0f);
    };
    for (const RoadJunction& j : net.junctions) {
        for (const JunctionApproach& a : j.approaches) {
            if (a.control == JunctionControl::None || a.edge_id >= net.edges.size()) continue;
            const CurveEdge& e = net.edges[a.edge_id];
            const float side = drive_on_left ? 1.0f : -1.0f;
            switch (a.control) {
                case JunctionControl::TrafficLight:
                    place(a, e, 0u, side);
                    ++stats.traffic_lights;
                    if (e.lanes >= 4u) {
                        place(a, e, 0u, -side);
                        ++stats.traffic_lights;
                    }
                    break;
                case JunctionControl::Stop:
                    place(a, e, 1u, side);
                    ++stats.stop_signs;
                    break;
                default:
                    place(a, e, 2u, side);
                    ++stats.yield_signs;
                    break;
            }
        }
    }
    if (!set.scales3.empty()) set.scales3.resize(set.count(), {1.0f, 1.0f, 1.0f});
    if (!set.tilts_rad.empty()) set.tilts_rad.resize(set.count(), Vec3f{});
    if (!set.ages_years.empty()) set.ages_years.resize(set.count(), 0.0f);
}

} // namespace sx::ops::roads
