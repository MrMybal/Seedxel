#include "sx/ops/world_ops.hpp"

#include "road_junctions.hpp"
#include "sx/core/parallel.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sx::ops {

namespace {

using world_detail::clamp_index;
using world_detail::json_f32;
using world_detail::optional_layer;
using world_detail::param_f32;
using world_detail::param_seed;
using world_detail::required_height;
using world_detail::safe_cell;

constexpr float kPi = 3.14159265358979323846f;

// Hard cap on the half-extent (in blocks) of the generated street lattice. Keeps node / edge counts and the
// lattice allocation bounded no matter which world_size / city_radius / block_size combination is requested.
constexpr int kMaxHalfCells = 128;

// World-space bilinear sample (NaN-safe: non-finite coordinates sample the grid origin).
float sample_hf_bilinear(const Heightfield& hf, const std::vector<float>& data, float wx, float wz) {
    const float u_raw = wx / std::max(1e-4f, hf.world_size_x);
    const float v_raw = wz / std::max(1e-4f, hf.world_size_z);
    const float u = (u_raw == u_raw) ? std::clamp(u_raw, 0.0f, 1.0f) : 0.0f;
    const float v = (v_raw == v_raw) ? std::clamp(v_raw, 0.0f, 1.0f) : 0.0f;
    return world_detail::bilinear_grid(data, hf.width, hf.height,
                                       u * static_cast<float>(hf.width - 1u),
                                       v * static_cast<float>(hf.height - 1u));
}

bool is_finite_point(const Vec3f& p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

// A surface edge that ordinary vehicles can reach from the street network (used to pick ramp touch-down nodes).
bool is_drivable_surface_edge(const CurveEdge& e) {
    if (e.samples.size() < 2 || e.is_tunnel || e.is_elevated) return false;
    return e.road_class == RoadClass::Highway || e.road_class == RoadClass::Avenue ||
           e.road_class == RoadClass::Street || e.road_class == RoadClass::Alley;
}

float sample_slope_deg(const Heightfield& hf, const std::vector<float>& heights, float wx, float wz) {
    const float eps = std::max(1.0f, hf.cell_size_x());
    const float hL = sample_hf_bilinear(hf, heights, wx - eps, wz);
    const float hR = sample_hf_bilinear(hf, heights, wx + eps, wz);
    const float hD = sample_hf_bilinear(hf, heights, wx, wz - eps);
    const float hU = sample_hf_bilinear(hf, heights, wx, wz + eps);
    const float dx = (hR - hL) / (2.0f * eps);
    const float dz = (hU - hD) / (2.0f * eps);
    const float grad = std::sqrt(dx * dx + dz * dz);
    return std::atan(grad) * (180.0f / kPi);
}

float dist_point_to_segment_2d(float px, float pz,
                               float ax, float az,
                               float bx, float bz,
                               float& out_t) {
    const float vx = bx - ax;
    const float vz = bz - az;
    const float wx = px - ax;
    const float wz = pz - az;
    const float len2 = vx * vx + vz * vz;
    float t = 0.0f;
    if (len2 > 1e-8f) {
        t = std::clamp((wx * vx + wz * vz) / len2, 0.0f, 1.0f);
    }
    out_t = t;
    const float cx = ax + vx * t;
    const float cz = az + vz * t;
    const float dx = px - cx;
    const float dz = pz - cz;
    return std::sqrt(dx * dx + dz * dz);
}

// Largest value of a layer along AB, sampled every 3 m so a narrow river between two road samples is seen.
float max_along_segment(const Heightfield& hf, const std::vector<float>& data, const Vec3f& a, const Vec3f& b) {
    const float len = std::hypot(b.x - a.x, b.z - a.z);
    const int steps = static_cast<int>(std::clamp(std::ceil(len / 3.0f), 1.0f, 1024.0f));
    float best = 0.0f;
    for (int k = 0; k <= steps; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(steps);
        best = std::max(best, sample_hf_bilinear(hf, data, a.x + (b.x - a.x) * t, a.z + (b.z - a.z) * t));
    }
    return best;
}

float quintic_smoothstep(float edge0, float edge1, float x) {
    const float t = std::clamp((x - edge0) / std::max(1e-5f, edge1 - edge0), 0.0f, 1.0f);
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

struct RoadBuilder {
    CurveNetwork net;
    float snap_radius = 18.0f;
    const Heightfield& hf;
    const std::vector<float>& heights;
    // Snap lookup: node ids bucketed by a grid whose cell is slightly larger than snap_radius, so every node within
    // snap_radius of a query lies in the 3x3 neighbourhood. Only point lookups are performed (no iteration over the
    // map), so the result does not depend on the hash table layout.
    std::unordered_map<uint64_t, std::vector<uint32_t>> snap_cells;

    static uint64_t snap_key(int32_t cx, int32_t cz) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(cx)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(cz));
    }

    int32_t snap_coord(float v) const {
        const double cell = static_cast<double>(std::max(1e-3f, snap_radius)) * 1.001 + 1e-3;
        return clamp_index(std::floor(static_cast<double>(v) / cell), -1000000000, 1000000000);
    }

    // Returns the lowest-id existing node within snap_radius (same answer as a linear scan in creation order),
    // otherwise appends a new node. O(1) expected instead of O(nodes).
    uint32_t find_or_add_node(float x, float z) {
        const float r2 = snap_radius * snap_radius;
        const int32_t cx = snap_coord(x);
        const int32_t cz = snap_coord(z);
        uint32_t best = UINT32_MAX;
        for (int32_t oz = -1; oz <= 1; ++oz) {
            for (int32_t ox = -1; ox <= 1; ++ox) {
                const auto it = snap_cells.find(snap_key(cx + ox, cz + oz));
                if (it == snap_cells.end()) continue;
                for (const uint32_t nid : it->second) {
                    const float dx = net.nodes[nid].position.x - x;
                    const float dz = net.nodes[nid].position.z - z;
                    if (dx * dx + dz * dz <= r2 && nid < best) {
                        best = nid;
                    }
                }
            }
        }
        if (best != UINT32_MAX) return best;

        CurveNode node;
        node.id = static_cast<uint32_t>(net.nodes.size());
        node.position = {x, sample_hf_bilinear(hf, heights, x, z), z};
        net.nodes.push_back(node);
        snap_cells[snap_key(cx, cz)].push_back(node.id);
        return node.id;
    }

    // O(degree): add_edge keeps incident_edges in sync while the network is being built.
    bool has_edge_between(uint32_t a, uint32_t b) const {
        if (a >= net.nodes.size() || b >= net.nodes.size()) return false;
        for (const uint32_t eid : net.nodes[a].incident_edges) {
            if (eid >= net.edges.size()) continue;
            const auto& e = net.edges[eid];
            if ((e.start_node == a && e.end_node == b) || (e.start_node == b && e.end_node == a)) {
                return true;
            }
        }
        return false;
    }

    void add_edge(uint32_t a,
                  uint32_t b,
                  RoadClass rclass,
                  const std::vector<Vec3f>& raw_samples,
                  const std::vector<float>* flow_data,
                  float bridge_flow_thresh,
                  const std::vector<float>* water_mask = nullptr) {
        if (a == b || has_edge_between(a, b) || raw_samples.size() < 2) {
            return;
        }
        CurveEdge edge;
        edge.id = static_cast<uint32_t>(net.edges.size());
        edge.start_node = a;
        edge.end_node = b;
        edge.road_class = rclass;
        switch (rclass) {
            case RoadClass::Highway:
                edge.width = 14.0f;
                edge.sidewalk_width = 1.5f;
                edge.lanes = 4;
                edge.speed_limit_kmh = 100.0f;
                break;
            case RoadClass::Avenue:
                edge.width = 10.0f;
                edge.sidewalk_width = 2.5f;
                edge.lanes = 2;
                edge.speed_limit_kmh = 60.0f;
                break;
            case RoadClass::Street:
                edge.width = 7.0f;
                edge.sidewalk_width = 2.0f;
                edge.lanes = 2;
                edge.speed_limit_kmh = 40.0f;
                break;
            default:
                edge.width = 4.5f;
                edge.sidewalk_width = 1.0f;
                edge.lanes = 1;
                edge.speed_limit_kmh = 25.0f;
                break;
        }

        edge.samples = raw_samples;
        edge.samples.front() = net.nodes[a].position;
        edge.samples.back() = net.nodes[b].position;

        // Smooth elevation along the road deck and detect bridges over rivers/lakes/ravines.
        const float y0 = edge.samples.front().y;
        const float y1 = edge.samples.back().y;
        float max_flow = 0.0f;
        float max_dip = 0.0f;
        float max_water = 0.0f;
        for (std::size_t i = 0; i < edge.samples.size(); ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(edge.samples.size() - 1);
            const float linear_y = y0 + (y1 - y0) * t;
            const float ground_y = sample_hf_bilinear(hf, heights, edge.samples[i].x, edge.samples[i].z);
            const float dip = linear_y - ground_y;
            if (dip > max_dip) max_dip = dip;
            if (flow_data) {
                const float fl = sample_hf_bilinear(hf, *flow_data, edge.samples[i].x, edge.samples[i].z);
                if (fl > max_flow) max_flow = fl;
            }
            if (water_mask) {
                max_water = std::max(max_water, max_along_segment(hf, *water_mask, edge.samples[i > 0 ? i - 1 : 0], edge.samples[i]));
            }
            edge.samples[i].y = ground_y * 0.65f + linear_y * 0.35f;
        }

        if (max_water > 0.14f || max_dip > 5.5f || (flow_data && max_flow > bridge_flow_thresh && max_dip > 2.0f)) {
            edge.is_bridge = true;
            // Level bridge deck smoothly with a subtle arch between abutments
            for (std::size_t i = 0; i < edge.samples.size(); ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(edge.samples.size() - 1);
                const float arch = std::sin(t * kPi) * 2.2f;
                edge.samples[i].y = (y0 + (y1 - y0) * t) + arch;
            }
        }

        net.nodes[a].incident_edges.push_back(edge.id);
        net.nodes[b].incident_edges.push_back(edge.id);
        net.edges.push_back(std::move(edge));
    }

    // Iteratively prunes short dangling dead-end street stubs so the road graph forms clean closed urban blocks!
    void prune_dangling_stubs(float min_stub_len) {
        bool changed = true;
        for (int pass = 0; pass < 4 && changed; ++pass) {
            changed = false;
            std::vector<int> deg(net.nodes.size(), 0);
            for (const auto& e : net.edges) {
                if (e.road_class == RoadClass::River) continue;
                if (e.start_node < deg.size()) ++deg[e.start_node];
                if (e.end_node < deg.size()) ++deg[e.end_node];
            }
            std::vector<CurveEdge> kept;
            kept.reserve(net.edges.size());
            for (auto& e : net.edges) {
                if (e.road_class == RoadClass::River || e.road_class == RoadClass::Highway) {
                    kept.push_back(std::move(e));
                    continue;
                }
                const bool d_a = (e.start_node < deg.size() && deg[e.start_node] <= 1);
                const bool d_b = (e.end_node < deg.size() && deg[e.end_node] <= 1);
                const float len = e.compute_length();
                if ((d_a && d_b) || ((d_a || d_b) && e.road_class == RoadClass::Street && len < min_stub_len)) {
                    changed = true;
                    continue;
                }
                kept.push_back(std::move(e));
            }
            net.edges = std::move(kept);
        }
        // Rebuild clean edge IDs & node incident_edges
        for (auto& n : net.nodes) n.incident_edges.clear();
        for (uint32_t i = 0; i < static_cast<uint32_t>(net.edges.size()); ++i) {
            net.edges[i].id = i;
            if (net.edges[i].road_class != RoadClass::River) {
                if (net.edges[i].start_node < net.nodes.size()) net.nodes[net.edges[i].start_node].incident_edges.push_back(i);
                if (net.edges[i].end_node < net.nodes.size()) net.nodes[net.edges[i].end_node].incident_edges.push_back(i);
            }
        }
    }
};

// 2D Symmetric Tensor Field combining:
// 1. Oriented Downtown Grid Tensor
// 2. Arterial Ring-Road (Peripherique) Radial Tensor
// 3. Terrain Contour Tensor (follows contour lines on hillsides!)
// 4. Waterfront Quai Tensor (aligns roads smoothly along riverbanks & lakeshores!)
struct TensorField2D {
    const Heightfield& hf;
    const std::vector<float>& heights;
    const std::vector<float>* water_mask;
    float hub_x = 512.0f;
    float hub_z = 512.0f;
    float city_radius = 420.0f;
    float base_rot = 0.0f;

    // Returns major eigenvector (cos(theta), sin(theta)) of the blended 2x2 symmetric traceless tensor
    void eval_major(float x, float z, float& out_dx, float& out_dz) const {
        const float dx_h = x - hub_x;
        const float dz_h = z - hub_z;
        const float dist = std::sqrt(dx_h * dx_h + dz_h * dz_h);
        const float r_norm = dist / std::max(1.0f, city_radius);

        // Symmetric tensor representation: (c2, s2) = (w * cos(2*theta), w * sin(2*theta))
        // 1. Downtown core grid tensor (strong near center)
        const float w_grid = std::exp(-r_norm * r_norm * 1.45f) * 1.35f;
        float t_c = w_grid * std::cos(2.0f * base_rot);
        float t_s = w_grid * std::sin(2.0f * base_rot);

        // 2. Ring-road / Radial beltway tensor (strong around r = 0.55..0.85 * radius)
        if (dist > 25.0f) {
            const float ring_ang = std::atan2(dz_h, dx_h) + kPi * 0.5f;
            const float ring_band = std::exp(-std::pow((r_norm - 0.68f) / 0.28f, 2.0f));
            const float w_ring = ring_band * 0.85f;
            t_c += w_ring * std::cos(2.0f * ring_ang);
            t_s += w_ring * std::sin(2.0f * ring_ang);
        }

        // 3. Terrain Contour Tensor (tangent to elevation isolines on steeper hills!)
        const float eps = std::max(4.0f, hf.cell_size_x() * 2.0f);
        const float gx = (sample_hf_bilinear(hf, heights, x + eps, z) - sample_hf_bilinear(hf, heights, x - eps, z)) / (2.0f * eps);
        const float gz = (sample_hf_bilinear(hf, heights, x, z + eps) - sample_hf_bilinear(hf, heights, x, z - eps)) / (2.0f * eps);
        const float grad = std::sqrt(gx * gx + gz * gz);
        if (grad > 0.06f) {
            const float contour_ang = std::atan2(gx, -gz); // Orthogonal to steepest ascent
            const float w_contour = std::clamp((grad - 0.06f) * 3.8f, 0.0f, 1.45f);
            t_c += w_contour * std::cos(2.0f * contour_ang);
            t_s += w_contour * std::sin(2.0f * contour_ang);
        }

        // 4. Waterfront Quai Tensor (align roads smoothly parallel to lakeshores & riverbanks!)
        if (water_mask) {
            const float weps = std::max(8.0f, hf.cell_size_x() * 4.0f);
            const float wx = sample_hf_bilinear(hf, *water_mask, x + weps, z) - sample_hf_bilinear(hf, *water_mask, x - weps, z);
            const float wz = sample_hf_bilinear(hf, *water_mask, x, z + weps) - sample_hf_bilinear(hf, *water_mask, x, z - weps);
            const float wgrad = std::sqrt(wx * wx + wz * wz);
            if (wgrad > 0.05f) {
                const float shore_ang = std::atan2(wx, -wz);
                const float w_shore = std::clamp(wgrad * 3.2f, 0.0f, 1.8f);
                t_c += w_shore * std::cos(2.0f * shore_ang);
                t_s += w_shore * std::sin(2.0f * shore_ang);
            }
        }

        const float theta = 0.5f * std::atan2(t_s, t_c);
        out_dx = std::cos(theta);
        out_dz = std::sin(theta);
    }
};

// Replaces one occurrence of `from` in a node's incident edges.
void replace_incident(CurveNode& node, uint32_t from, uint32_t to) {
    for (auto it = node.incident_edges.rbegin(); it != node.incident_edges.rend(); ++it) {
        if (*it == from) {
            *it = to;
            return;
        }
    }
}

// Node of edge `eid` at parameter t of its segment `seg`: one of its ends when it lies within merge_m of it,
// otherwise a new node that cuts the edge in two. The first part keeps the id `eid`.
uint32_t split_edge(CurveNetwork& net, uint32_t eid, std::size_t seg, float t, float merge_m) {
    const CurveEdge source = net.edges[eid];
    const Vec3f p = source.samples[seg] + (source.samples[seg + 1] - source.samples[seg]) * t;
    for (const uint32_t end : {source.start_node, source.end_node}) {
        if (end < net.nodes.size() &&
            std::hypot(net.nodes[end].position.x - p.x, net.nodes[end].position.z - p.z) <= merge_m) return end;
    }
    const uint32_t nid = static_cast<uint32_t>(net.nodes.size());
    const uint32_t tail_id = static_cast<uint32_t>(net.edges.size());
    CurveEdge head = source, tail = source;
    const auto cut = static_cast<std::ptrdiff_t>(seg + 1);
    head.samples.assign(source.samples.begin(), source.samples.begin() + cut);
    if (head.samples.size() > 1 && t < 1.0e-3f) head.samples.pop_back();
    head.samples.push_back(p);
    tail.samples.assign(1, p);
    tail.samples.insert(tail.samples.end(), source.samples.begin() + cut + (t > 0.999f && seg + 2 < source.samples.size() ? 1 : 0),
                        source.samples.end());
    head.end_node = nid;
    tail.id = tail_id;
    tail.start_node = nid;
    if (source.end_node < net.nodes.size()) replace_incident(net.nodes[source.end_node], eid, tail_id);
    CurveNode node;
    node.id = nid;
    node.position = p;
    node.incident_edges = {eid, tail_id};
    net.nodes.push_back(std::move(node));
    net.edges[eid] = std::move(head);
    net.edges.push_back(std::move(tail));
    return nid;
}

struct DrawnRoad {
    RoadClass road_class = RoadClass::Avenue;
    float width = 10.5f;
    float sidewalk = 2.2f;
    uint32_t lanes = 2;
    float speed_limit_kmh = 60.0f;
};

bool parse_drawn_road(const std::string& name, DrawnRoad& out) {
    std::string key;
    for (const char ch : name) key.push_back(ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch - 'A' + 'a') : ch);
    if (key == "avenue") out = {RoadClass::Avenue, 10.5f, 2.2f, 2u, 60.0f};
    else if (key == "highway") out = {RoadClass::Highway, 14.0f, 2.2f, 4u, 100.0f};
    else if (key == "street") out = {RoadClass::Street, 7.0f, 2.0f, 2u, 40.0f};
    else if (key == "alley") out = {RoadClass::Alley, 4.5f, 1.0f, 1u, 25.0f};
    else if (key == "path") out = {RoadClass::Path, 2.4f, 0.0f, 1u, 6.0f};
    else if (key == "rail") out = {RoadClass::Rail, 5.4f, 0.0f, 2u, 160.0f};
    else if (key == "river") out = {RoadClass::River, 10.5f, 0.0f, 2u, 0.0f};
    else return false;
    return true;
}

struct DrawnRoadStats {
    std::size_t edges = 0;
    std::size_t bridges = 0;
    std::size_t junctions = 0;
};

// Adds an at-grade polyline to the network: it shares a node with every compatible road it crosses (or ends on, within
// snap_m), and the stretches over water become bridge edges spanning from bank to bank.
void connect_drawn_road(CurveNetwork& net,
                        const DrawnRoad& road,
                        const std::vector<Vec3f>& line,
                        const Heightfield& hf,
                        const std::vector<float>& heights,
                        const std::vector<float>* water_mask,
                        const std::vector<float>* water_depth,
                        bool connect,
                        float snap_m,
                        DrawnRoadStats& stats) {
    const std::size_t n = line.size();
    std::vector<float> along(n, 0.0f);
    for (std::size_t i = 1; i < n; ++i) along[i] = along[i - 1] + std::hypot(line[i].x - line[i - 1].x, line[i].z - line[i - 1].z);
    const float total = along.back();

    // Water under the line: the mask, plus river curves that have not been carved into the terrain.
    std::vector<uint8_t> wet(n, 0u);
    if (water_mask) {
        for (std::size_t i = 1; i < n; ++i) {
            if (max_along_segment(hf, *water_mask, line[i - 1], line[i]) > 0.05f) wet[i - 1] = wet[i] = 1u;
        }
    }
    for (const CurveEdge& e : net.edges) {
        if (e.road_class != RoadClass::River) continue;
        const float reach = 0.5f * e.width + 3.0f;
        for (std::size_t k = 1; k < e.samples.size(); ++k) {
            const Vec3f& a = e.samples[k - 1];
            const Vec3f& b = e.samples[k];
            for (std::size_t i = 0; i < n; ++i) {
                if (line[i].x < std::min(a.x, b.x) - reach || line[i].x > std::max(a.x, b.x) + reach ||
                    line[i].z < std::min(a.z, b.z) - reach || line[i].z > std::max(a.z, b.z) + reach) continue;
                float t = 0.0f;
                if (dist_point_to_segment_2d(line[i].x, line[i].z, a.x, a.z, b.x, b.z, t) < reach) wet[i] = 1u;
            }
        }
    }
    // Abutments stand on dry ground, a few metres behind the bank.
    constexpr float kAbutment = 7.0f;
    std::vector<uint8_t> deck = wet;
    for (std::size_t i = 0; i < n; ++i) {
        if (wet[i] == 0u) continue;
        for (std::size_t k = i; k-- > 0u && along[i] - along[k] <= kAbutment;) deck[k] = 1u;
        for (std::size_t k = i + 1; k < n && along[k] - along[i] <= kAbutment; ++k) deck[k] = 1u;
    }

    struct Join {
        float at;
        uint32_t node;
    };
    std::vector<Join> joins;
    if (connect) {
        struct Hit {
            uint32_t edge;
            std::size_t seg;
            float t;
            float at;
        };
        std::vector<Hit> hits;
        auto joinable = [&](const CurveEdge& e) {
            if (e.samples.size() < 2 || e.is_tunnel || e.is_elevated || e.road_class == RoadClass::River) return false;
            return (e.road_class == RoadClass::Rail) == (road.road_class == RoadClass::Rail);
        };
        Bounds3f line_box;
        for (const Vec3f& p : line) line_box.expand(p);
        struct Nearest {
            float d = std::numeric_limits<float>::infinity();
            Hit hit{};
        } nearest[2];
        const uint32_t edge_count = static_cast<uint32_t>(net.edges.size());
        for (uint32_t eid = 0; eid < edge_count; ++eid) {
            const CurveEdge& e = net.edges[eid];
            if (!joinable(e)) continue;
            const float reach = snap_m + 0.5f * e.total_width();
            for (std::size_t k = 0; k + 1 < e.samples.size(); ++k) {
                const Vec3f& a = e.samples[k];
                const Vec3f& b = e.samples[k + 1];
                if (std::max(a.x, b.x) + reach < line_box.min_pt.x || std::min(a.x, b.x) - reach > line_box.max_pt.x ||
                    std::max(a.z, b.z) + reach < line_box.min_pt.z || std::min(a.z, b.z) - reach > line_box.max_pt.z) continue;
                for (const int end : {0, 1}) {
                    const Vec3f& p = end == 0 ? line.front() : line.back();
                    float t = 0.0f;
                    const float d = dist_point_to_segment_2d(p.x, p.z, a.x, a.z, b.x, b.z, t);
                    if (snap_m > 0.0f && d <= reach && d < nearest[end].d) nearest[end] = {d, {eid, k, t, end == 0 ? 0.0f : total}};
                }
                const float ex = b.x - a.x, ez = b.z - a.z;
                for (std::size_t i = 0; i + 1 < n; ++i) {
                    const float dx = line[i + 1].x - line[i].x, dz = line[i + 1].z - line[i].z;
                    const float det = dx * ez - dz * ex;
                    if (std::abs(det) < 1.0e-6f) continue;
                    const float ox = a.x - line[i].x, oz = a.z - line[i].z;
                    const float u = (ox * ez - oz * ex) / det;
                    const float t = (ox * dz - oz * dx) / det;
                    if (u < 0.0f || u >= 1.0f || t < 0.0f || t > 1.0f) continue;
                    hits.push_back({eid, k, t, along[i] + u * (along[i + 1] - along[i])});
                }
            }
        }
        // An end that overshoots or stops short of a road is moved onto it.
        for (const int end : {0, 1}) {
            if (!(nearest[end].d < std::numeric_limits<float>::infinity())) continue;
            const bool crossed = std::any_of(hits.begin(), hits.end(), [&](const Hit& h) {
                return std::abs(h.at - (end == 0 ? 0.0f : total)) <= snap_m + 0.5f * net.edges[h.edge].total_width();
            });
            if (!crossed) hits.push_back(nearest[end].hit);
        }
        // Cutting an edge from its far end keeps the positions of the remaining hits valid.
        std::stable_sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
            if (a.edge != b.edge) return a.edge < b.edge;
            if (a.seg != b.seg) return a.seg > b.seg;
            return a.t > b.t;
        });
        for (const Hit& h : hits) {
            const float merge = std::max(6.0f, 0.5f * std::max(road.width, net.edges[h.edge].width));
            joins.push_back({h.at, split_edge(net, h.edge, h.seg, h.t, merge)});
        }
        std::stable_sort(joins.begin(), joins.end(), [](const Join& a, const Join& b) {
            return a.at != b.at ? a.at < b.at : a.node < b.node;
        });
        std::vector<Join> kept;
        for (const Join& j : joins) {
            const bool repeated = !kept.empty() && (kept.back().node == j.node || j.at - kept.back().at < 1.0f);
            if (!repeated) kept.push_back(j);
        }
        joins = std::move(kept);
    }

    struct Point {
        Vec3f p;
        float at;
        bool deck;
        bool wet;
        uint32_t node;
    };
    std::vector<Point> pts;
    float first_at = 0.0f, last_at = total;
    if (!joins.empty() && total > 2.0f * (snap_m + road.width)) {
        // The stub beyond a road that the end merely overshoots is dropped.
        const float overshoot = snap_m + 0.5f * road.width;
        if (joins.front().at <= overshoot) first_at = joins.front().at;
        if (total - joins.back().at <= overshoot && joins.back().at > first_at) last_at = joins.back().at;
    }
    std::size_t next_join = 0;
    auto push_join = [&](std::size_t i) {
        const Join& j = joins[next_join++];
        while (!pts.empty() && pts.back().node == UINT32_MAX && j.at - pts.back().at < 2.0f && pts.back().at > first_at) pts.pop_back();
        const std::size_t prev = i > 0 ? i - 1 : 0;
        pts.push_back({net.nodes[j.node].position, j.at, deck[prev] != 0u && deck[i] != 0u, wet[prev] != 0u && wet[i] != 0u, j.node});
    };
    for (std::size_t i = 0; i < n; ++i) {
        while (next_join < joins.size() && joins[next_join].at <= along[i]) push_join(i);
        if (along[i] < first_at || along[i] > last_at) continue;
        if (!pts.empty() && pts.back().node != UINT32_MAX && along[i] - pts.back().at < 2.0f && i + 1 < n) continue;
        if (!pts.empty() && along[i] - pts.back().at < 1.0e-3f) continue;
        pts.push_back({line[i], along[i], deck[i] != 0u, wet[i] != 0u, UINT32_MAX});
    }
    while (next_join < joins.size()) push_join(n - 1);
    if (pts.size() < 2) return;

    // Cuts: both ends, every shared node, both abutments of every bridge.
    const std::size_t m = pts.size();
    auto bridged = [&](std::size_t i) { return pts[i].deck && pts[i + 1].deck; };
    std::vector<std::size_t> cuts{0};
    for (std::size_t i = 1; i + 1 < m; ++i) {
        if (pts[i].node != UINT32_MAX || bridged(i - 1) != bridged(i)) cuts.push_back(i);
    }
    cuts.push_back(m - 1);

    // The road eases into the height of the nodes it shares.
    std::vector<float> ground(m);
    for (std::size_t i = 0; i < m; ++i) ground[i] = sample_hf_bilinear(hf, heights, pts[i].p.x, pts[i].p.z);
    std::vector<float> level = ground;
    for (std::size_t c = 0; c < m; ++c) {
        if (pts[c].node == UINT32_MAX) continue;
        const float delta = net.nodes[pts[c].node].position.y - ground[c];
        for (std::size_t i = 0; i < m; ++i) {
            const float t = 1.0f - std::abs(pts[i].at - pts[c].at) / 25.0f;
            if (t > 0.0f && (i == c || pts[i].node == UINT32_MAX)) level[i] += delta * t * t * (3.0f - 2.0f * t);
        }
    }
    for (std::size_t i = 0; i < m; ++i) {
        pts[i].p.y = pts[i].node != UINT32_MAX ? net.nodes[pts[i].node].position.y : level[i];
    }

    for (std::size_t c = 0; c + 1 < cuts.size(); ++c) {
        for (const std::size_t i : {cuts[c], cuts[c + 1]}) {
            if (pts[i].node != UINT32_MAX) continue;
            pts[i].node = static_cast<uint32_t>(net.nodes.size());
            net.nodes.push_back({pts[i].node, pts[i].p, {}});
        }
    }
    for (std::size_t c = 0; c + 1 < cuts.size(); ++c) {
        const std::size_t i0 = cuts[c], i1 = cuts[c + 1];
        if (pts[i0].node == pts[i1].node && pts[i1].at - pts[i0].at < 20.0f) continue;
        CurveEdge e;
        e.id = static_cast<uint32_t>(net.edges.size());
        e.start_node = pts[i0].node;
        e.end_node = pts[i1].node;
        e.road_class = road.road_class;
        e.width = road.width;
        e.sidewalk_width = road.sidewalk;
        e.lanes = road.lanes;
        e.speed_limit_kmh = road.speed_limit_kmh;
        e.is_bridge = bridged(i0);
        for (std::size_t i = i0; i <= i1; ++i) e.samples.push_back(pts[i].p);
        if (e.is_bridge) {
            const float len = std::max(0.1f, pts[i1].at - pts[i0].at);
            const float y0 = pts[i0].p.y, y1 = pts[i1].p.y;
            const float arch = std::min(2.2f, 0.04f * len);
            float lift = 0.0f;
            std::vector<float> rise(i1 - i0 + 1);
            for (std::size_t i = i0; i <= i1; ++i) {
                const float t = (pts[i].at - pts[i0].at) / len;
                const float plateau = std::min(1.0f, 5.0f * std::min(t, 1.0f - t));
                rise[i - i0] = plateau * plateau * (3.0f - 2.0f * plateau);
                e.samples[i - i0].y = y0 + (y1 - y0) * t + arch * std::sin(t * kPi);
                if (!pts[i].wet || plateau < 0.5f) continue;
                const float depth = water_depth ? std::max(0.0f, sample_hf_bilinear(hf, *water_depth, pts[i].p.x, pts[i].p.z)) : 0.0f;
                lift = std::max(lift, (ground[i] + depth + 1.5f - e.samples[i - i0].y) / rise[i - i0]);
            }
            float clearance = 0.0f;
            for (std::size_t i = i0; i <= i1; ++i) {
                e.samples[i - i0].y += lift * rise[i - i0];
                clearance = std::max(clearance, e.samples[i - i0].y - ground[i]);
            }
            e.deck_clearance_m = clearance;
            ++stats.bridges;
        }
        net.nodes[e.start_node].incident_edges.push_back(e.id);
        net.nodes[e.end_node].incident_edges.push_back(e.id);
        net.edges.push_back(std::move(e));
        ++stats.edges;
    }
    stats.junctions += joins.size();
}

} // namespace

void register_road_operators(graph::OperatorRegistry& reg) {
    using namespace graph;

    // 1. roads.generate_network
    reg.register_op({
        "roads.generate_network",
        "Roads",
        "Generates a terrain-aware hierarchical road network (avenues, streets, intersections, bridges) as a CurveNetwork.",
        1,
        1,
        {
            {"pattern", "Pattern", "Layout style: organic_city, tensor_city (same as organic_city), grid, or radial", std::string("organic_city")},
            {"seed", "Seed", "Deterministic RNG seed", int64_t{2026}},
            {"block_size", "Block Size (m)", "Nominal spacing between intersections", 95.0},
            {"max_slope_deg", "Max Road Slope (deg)", "Maximum buildable slope angle", 24.0},
            {"city_radius", "City Radius (m)", "Radius of the road network around hub", 420.0},
            {"bridge_flow_threshold", "Bridge Flow Threshold", "Hydraulic flow threshold triggering bridges", 2.2},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "roads.generate_network requires a heightfield on input 0";
                return res;
            }
            const auto& hf = *inputs[0].heightfield;
            auto hcol = required_height(hf, ctx, res);
            if (!hcol) return res;
            if (!(std::isfinite(hf.world_size_x) && std::isfinite(hf.world_size_z) &&
                  hf.world_size_x > 0.0f && hf.world_size_z > 0.0f)) {
                res.error = "roads.generate_network requires a heightfield with a finite, positive world size";
                return res;
            }

            FloatColumnPtr flow_col = optional_layer(hf, "flow", ctx, &res.pcie_download_bytes);
            FloatColumnPtr water_col = optional_layer(hf, "water_mask", ctx, &res.pcie_download_bytes);

            const std::string pattern = param_str(node, "pattern", "organic_city");
            if (pattern != "organic_city" && pattern != "tensor_city" && pattern != "grid" && pattern != "radial") {
                res.error = "roads.generate_network: unknown pattern '" + pattern + "' (expected organic_city, tensor_city, grid or radial)";
                return res;
            }
            const uint32_t seed = param_seed(node, "seed", 2026);
            const float requested_block = param_f32(node, "block_size", 95.0, 30.0, 300.0);
            const float max_slope = param_f32(node, "max_slope_deg", 24.0, 5.0, 60.0);
            // The network must fit inside the smaller world dimension. The lower bound collapses on tiny worlds so
            // that std::clamp never sees lo > hi.
            const double max_radius = std::max(1.0, 0.48 * static_cast<double>(std::min(hf.world_size_x, hf.world_size_z)));
            const double min_radius = std::min(80.0, max_radius);
            const float radius = param_f32(node, "city_radius", 420.0, min_radius, max_radius);
            const float bridge_flow = param_f32(node, "bridge_flow_threshold", 2.2, -1.0e9, 1.0e9);
            // Bound the lattice: when radius / block_size would exceed kMaxHalfCells the blocks are enlarged instead
            // of allocating (and scanning) an unbounded grid.
            const float block_size = std::max(requested_block, radius / static_cast<float>(kMaxHalfCells));

            // Locate lowest-slope, dry, buildable hub near terrain center.
            float hub_x = hf.world_size_x * 0.5f;
            float hub_z = hf.world_size_z * 0.5f;
            float best_score = std::numeric_limits<float>::infinity();
            for (int gy = -4; gy <= 4; ++gy) {
                for (int gx = -4; gx <= 4; ++gx) {
                    const float cx = hf.world_size_x * (0.5f + static_cast<float>(gx) * 0.045f);
                    const float cz = hf.world_size_z * (0.5f + static_cast<float>(gy) * 0.045f);
                    const float sl = sample_slope_deg(hf, *hcol, cx, cz);
                    const float wm = water_col ? sample_hf_bilinear(hf, *water_col, cx, cz) : 0.0f;
                    const float score = sl + wm * 120.0f + std::sqrt(static_cast<float>(gx * gx + gy * gy)) * 1.4f;
                    if (score < best_score) {
                        best_score = score;
                        hub_x = cx;
                        hub_z = cz;
                    }
                }
            }

            RoadBuilder rb{{}, block_size * 0.28f, hf, *hcol, {}};

            auto in_bounds = [&](float x, float z) {
                const float margin = 24.0f;
                return x >= margin && x <= hf.world_size_x - margin &&
                       z >= margin && z <= hf.world_size_z - margin;
            };

            auto trace_segment = [&](uint32_t start_id,
                                     float heading,
                                     float target_len,
                                     RoadClass rclass,
                                     bool terrain_steer) -> uint32_t {
                Vec3f cur = rb.net.nodes[start_id].position;
                const int substeps = 6;
                const float step = target_len / static_cast<float>(substeps);
                std::vector<Vec3f> pts;
                pts.push_back(cur);

                float dir = heading;
                for (int s = 0; s < substeps; ++s) {
                    float best_ang = dir;
                    float best_cost = std::numeric_limits<float>::infinity();
                    const int candidates = terrain_steer ? 5 : 1;
                    for (int c = 0; c < candidates; ++c) {
                        const float off = terrain_steer ? (static_cast<float>(c - 2) * 0.14f) : 0.0f;
                        const float cand_ang = dir + off;
                        const float nx = cur.x + std::cos(cand_ang) * step;
                        const float nz = cur.z + std::sin(cand_ang) * step;
                        if (!in_bounds(nx, nz)) continue;
                        const float sl = sample_slope_deg(hf, *hcol, nx, nz);
                        const float cost = sl + std::abs(off) * 14.0f;
                        if (cost < best_cost) {
                            best_cost = cost;
                            best_ang = cand_ang;
                        }
                    }
                    dir = best_ang;
                    const float nx = cur.x + std::cos(dir) * step;
                    const float nz = cur.z + std::sin(dir) * step;
                    if (!in_bounds(nx, nz)) break;
                    cur = {nx, sample_hf_bilinear(hf, *hcol, nx, nz), nz};
                    pts.push_back(cur);
                }

                if (pts.size() < 2) return start_id;
                const uint32_t end_id = rb.find_or_add_node(pts.back().x, pts.back().z);
                rb.add_edge(start_id, end_id, rclass, pts, flow_col.get(), bridge_flow, water_col.get());
                return end_id;
            };

            const uint32_t hub_id = rb.find_or_add_node(hub_x, hub_z);

            if (pattern == "radial") {
                const int spokes = 6;
                const int rings = std::clamp(static_cast<int>(radius / block_size), 2, kMaxHalfCells);
                // ring_nodes[r][sp] == UINT32_MAX means "spoke sp never reached ring r" (blocked by the world margin).
                std::vector<std::vector<uint32_t>> ring_nodes(
                    static_cast<std::size_t>(rings), std::vector<uint32_t>(static_cast<std::size_t>(spokes), UINT32_MAX));

                for (int sp = 0; sp < spokes; ++sp) {
                    const float base_ang = (static_cast<float>(sp) / static_cast<float>(spokes)) * (2.0f * kPi);
                    uint32_t prev = hub_id;
                    for (int r = 0; r < rings; ++r) {
                        // Unique (spoke, ring) stream index: rings <= kMaxHalfCells < 65536.
                        const uint32_t jitter_idx = static_cast<uint32_t>(sp) * 65536u + static_cast<uint32_t>(r);
                        const float jitter = (hash_unit_f32(seed, jitter_idx, 1u) - 0.5f) * 0.12f;
                        const uint32_t nxt = trace_segment(prev, base_ang + jitter, block_size,
                                                           (sp % 2 == 0) ? RoadClass::Avenue : RoadClass::Street, true);
                        // A blocked spoke (no progress) ends here: its start node must not be reused as the node of
                        // every outer ring, otherwise the ring pass fans long bogus edges into it.
                        if (nxt == prev) break;
                        ring_nodes[static_cast<std::size_t>(r)][static_cast<std::size_t>(sp)] = nxt;
                        prev = nxt;
                    }
                }
                for (int r = 0; r < rings; ++r) {
                    const auto& rn = ring_nodes[static_cast<std::size_t>(r)];
                    for (std::size_t i = 0; i < rn.size(); ++i) {
                        const uint32_t a = rn[i];
                        const uint32_t b = rn[(i + 1) % rn.size()];
                        if (a == UINT32_MAX || b == UINT32_MAX || a == b) continue;
                        const Vec3f pa = rb.net.nodes[a].position;
                        const Vec3f pb = rb.net.nodes[b].position;
                        std::vector<Vec3f> seg;
                        for (int k = 0; k <= 5; ++k) {
                            const float t = static_cast<float>(k) / 5.0f;
                            const float x = pa.x + (pb.x - pa.x) * t;
                            const float z = pa.z + (pb.z - pa.z) * t;
                            seg.push_back({x, sample_hf_bilinear(hf, *hcol, x, z), z});
                        }
                        rb.add_edge(a, b, r == 0 ? RoadClass::Avenue : RoadClass::Street, seg, flow_col.get(), bridge_flow, water_col.get());
                    }
                }
            } else {
                // "organic_city" / "tensor_city" / "grid":
                // Real 2D Tensor-Field advected planar road graph (follows terrain contours, waterfront quais,
                // downtown core grid, arterial ring-road peripherique, and prunes dangling stubs!)
                const bool organic = (pattern != "grid");
                const float base_rot = organic ? (hash_unit_f32(seed, 7u, 1u) * 0.45f - 0.22f) : 0.0f;
                const TensorField2D tensor{hf, *hcol, water_col.get(), hub_x, hub_z, radius, base_rot};

                const int half_cells = std::clamp(static_cast<int>(radius / block_size), 2, kMaxHalfCells);
                const int grid_n = half_cells * 2 + 1;
                std::vector<uint32_t> grid_ids(static_cast<std::size_t>(grid_n) * grid_n, UINT32_MAX);
                auto at_grid = [&](int gx, int gz) -> uint32_t& {
                    return grid_ids[static_cast<std::size_t>(gz + half_cells) * grid_n + static_cast<std::size_t>(gx + half_cells)];
                };

                const float cr = std::cos(base_rot);
                const float sr = std::sin(base_rot);

                // Phase A: Place Tensor-Advected Planar Intersections (avoiding deep lakes & extreme cliffs!)
                for (int gz = -half_cells; gz <= half_cells; ++gz) {
                    for (int gx = -half_cells; gx <= half_cells; ++gx) {
                        const float lx = static_cast<float>(gx) * block_size;
                        const float lz = static_cast<float>(gz) * block_size;
                        const float dist = std::sqrt(lx * lx + lz * lz);
                        if (dist > radius * 1.08f) continue;

                        float rx = lx * cr - lz * sr + hub_x;
                        float rz = lx * sr + lz * cr + hub_z;

                        if (organic && !(gx == 0 && gz == 0)) {
                            // Advect node subtly along the local 2D Tensor Field (terrain contour + waterfront + ring road!)
                            float tx = 0.0f, tz = 0.0f;
                            tensor.eval_major(rx, rz, tx, tz);
                            const uint32_t hidx = static_cast<uint32_t>((gz + 100) * 1000 + (gx + 100));
                            const float along = (hash_unit_f32(seed, hidx, 2u) - 0.5f) * block_size * 0.24f;
                            const float across = (hash_unit_f32(seed, hidx, 3u) - 0.5f) * block_size * 0.16f;
                            rx += tx * along - tz * across;
                            rz += tz * along + tx * across;

                            // Push nodes away from deep lakes so roads become scenic waterfront quais!
                            if (water_col) {
                                const float wm = sample_hf_bilinear(hf, *water_col, rx, rz);
                                if (wm > 0.18f) {
                                    // Step toward hub out of water
                                    const float inv_d = 1.0f / std::max(1.0f, dist);
                                    for (int push = 0; push < 4; ++push) {
                                        rx -= (rx - hub_x) * inv_d * 9.0f;
                                        rz -= (rz - hub_z) * inv_d * 9.0f;
                                        if (sample_hf_bilinear(hf, *water_col, rx, rz) <= 0.10f) break;
                                    }
                                    if (sample_hf_bilinear(hf, *water_col, rx, rz) > 0.25f) continue;
                                }
                            }
                        }

                        if (!in_bounds(rx, rz)) continue;
                        const bool is_backbone = (gx == 0 || gz == 0);
                        const float sl = sample_slope_deg(hf, *hcol, rx, rz);
                        if (!is_backbone && sl > max_slope * 1.25f) continue;

                        at_grid(gx, gz) = rb.find_or_add_node(rx, rz);
                    }
                }

                // Phase B: Trace Tensor-Aligned Curved Edges (RK2 tensor steering between adjacent nodes!)
                auto connect_grid = [&](int x0, int z0, int x1, int z1) {
                    const uint32_t a = at_grid(x0, z0);
                    const uint32_t b = at_grid(x1, z1);
                    if (a == UINT32_MAX || b == UINT32_MAX || a == b) return;

                    const Vec3f pa = rb.net.nodes[a].position;
                    const Vec3f pb = rb.net.nodes[b].position;
                    const bool is_hw = (x0 == 0 && x1 == 0);
                    const bool is_ring = (std::max(std::abs(x0), std::abs(z0)) == 2 && std::max(std::abs(x1), std::abs(z1)) == 2);
                    const bool is_av = (z0 == 0 && z1 == 0) || is_ring;
                    const RoadClass rc = is_hw ? RoadClass::Highway : (is_av ? RoadClass::Avenue : RoadClass::Street);

                    std::vector<Vec3f> pts;
                    const int subs = 8;
                    float mid_slope = 0.0f;
                    const float dx_ab = pb.x - pa.x;
                    const float dz_ab = pb.z - pa.z;
                    const float ab_len = std::max(1.0f, std::sqrt(dx_ab * dx_ab + dz_ab * dz_ab));
                    const float ux = dx_ab / ab_len, uz = dz_ab / ab_len;

                    // Evaluate midpoint tensor deflection for natural contour-hugging curves
                    float mx = (pa.x + pb.x) * 0.5f;
                    float mz = (pa.z + pb.z) * 0.5f;
                    float bend_px = 0.0f, bend_pz = 0.0f;
                    if (organic) {
                        float tx = 0.0f, tz = 0.0f;
                        tensor.eval_major(mx, mz, tx, tz);
                        // Pick tensor axis closest to segment direction (major or minor eigenvector)
                        const float dot_maj = std::abs(tx * ux + tz * uz);
                        const float dot_min = std::abs(-tz * ux + tx * uz);
                        float ax = (dot_maj >= dot_min) ? tx : -tz;
                        float az = (dot_maj >= dot_min) ? tz : tx;
                        if (ax * ux + az * uz < 0.0f) { ax = -ax; az = -az; }
                        // Cross deviation curves the road gently along the tensor field!
                        const float cross_dev = (ax * (-uz) + az * ux);
                        const float amp = std::clamp(cross_dev, -0.35f, 0.35f) * ab_len * 0.22f;
                        bend_px = -uz * amp;
                        bend_pz =  ux * amp;
                    }

                    for (int k = 0; k <= subs; ++k) {
                        const float t = static_cast<float>(k) / static_cast<float>(subs);
                        const float arch = std::sin(t * kPi);
                        const float x = pa.x + dx_ab * t + bend_px * arch;
                        const float z = pa.z + dz_ab * t + bend_pz * arch;
                        if (!in_bounds(x, z)) return;
                        mid_slope = std::max(mid_slope, sample_slope_deg(hf, *hcol, x, z));
                        pts.push_back({x, sample_hf_bilinear(hf, *hcol, x, z), z});
                    }
                    if (!is_hw && !is_av && mid_slope > max_slope * 1.45f) return;
                    rb.add_edge(a, b, rc, pts, flow_col.get(), bridge_flow, water_col.get());
                };

                for (int gz = -half_cells; gz <= half_cells; ++gz) {
                    for (int gx = -half_cells; gx <= half_cells; ++gx) {
                        if (gx + 1 <= half_cells) connect_grid(gx, gz, gx + 1, gz);
                        if (gz + 1 <= half_cells) connect_grid(gx, gz, gx, gz + 1);
                    }
                }

                // Phase C: Diagonal Arterial Ring-Road Corners (connects the ring-road smoothly!)
                if (organic && half_cells >= 2) {
                    const int r_corners[4][4] = {
                        {-2, -1, -1, -2}, {2, -1, 1, -2}, {-2, 1, -1, 2}, {2, 1, 1, 2}
                    };
                    for (const auto& rc_idx : r_corners) {
                        const uint32_t a = at_grid(rc_idx[0], rc_idx[1]);
                        const uint32_t b = at_grid(rc_idx[2], rc_idx[3]);
                        if (a != UINT32_MAX && b != UINT32_MAX && a != b && !rb.has_edge_between(a, b)) {
                            connect_grid(rc_idx[0], rc_idx[1], rc_idx[2], rc_idx[3]);
                        }
                    }
                }

                // Phase D: Clean topological pruning of dangling dead-end street stubs!
                rb.prune_dangling_stubs(block_size * 0.72f);

                // Phase E: Sculpted Arterial Roundabouts at major well-spaced 4+ way arterial hubs + Waterfront Quay tagging!
                std::vector<Vec3f> placed_roundabouts;
                for (auto& cn : rb.net.nodes) {
                    if (cn.incident_edges.size() < 4u) continue;
                    bool has_arterial = false;
                    for (uint32_t eid : cn.incident_edges) {
                        if (eid < rb.net.edges.size() &&
                            (rb.net.edges[eid].road_class == RoadClass::Avenue || rb.net.edges[eid].road_class == RoadClass::Highway)) {
                            has_arterial = true;
                            break;
                        }
                    }
                    if (!has_arterial) continue;
                    if (water_col && sample_hf_bilinear(hf, *water_col, cn.position.x, cn.position.z) > 0.08f) continue;
                    bool too_close = false;
                    for (const auto& rp : placed_roundabouts) {
                        const float dx = cn.position.x - rp.x, dz = cn.position.z - rp.z;
                        if (dx * dx + dz * dz < 115.0f * 115.0f) { too_close = true; break; }
                    }
                    if (too_close) continue;
                    cn.is_roundabout = true;
                    cn.roundabout_radius_m = 13.5f;
                    placed_roundabouts.push_back(cn.position);
                    if (placed_roundabouts.size() >= 4u) break;
                }
                if (water_col) {
                    for (auto& e : rb.net.edges) {
                        if (e.is_bridge || e.samples.size() < 2) continue;
                        const Vec3f& mid = e.samples[e.samples.size() / 2];
                        const Vec3f& p0 = e.samples.front();
                        const Vec3f& p1 = e.samples.back();
                        float dx = p1.x - p0.x, dz = p1.z - p0.z;
                        const float dl = std::max(1e-4f, std::sqrt(dx * dx + dz * dz));
                        const float nx = -dz / dl, nz = dx / dl;
                        const float wl = sample_hf_bilinear(hf, *water_col, mid.x + nx * 16.0f, mid.z + nz * 16.0f);
                        const float wr = sample_hf_bilinear(hf, *water_col, mid.x - nx * 16.0f, mid.z - nz * 16.0f);
                        if (wl > 0.18f || wr > 0.18f) e.is_waterfront_quay = true;
                    }
                }
            }

            // Preserve any existing River curves from upstream water.hydrology_rivers_lakes!
            // The node list is rebuilt from scratch here, so the upstream node ids of a river are meaningless in the
            // new network. Rivers are free curves, not part of the street graph (downstream city / navigation code
            // treats every CurveNode as a street intersection), so they carry the "no node" id UINT32_MAX instead of
            // aliasing node 0 (the hub).
            if (inputs[0].curves) {
                for (const auto& prev_e : inputs[0].curves->edges) {
                    if (prev_e.road_class == RoadClass::River) {
                        CurveEdge re = prev_e;
                        re.id = static_cast<uint32_t>(rb.net.edges.size());
                        re.start_node = UINT32_MAX;
                        re.end_node = UINT32_MAX;
                        rb.net.edges.push_back(std::move(re));
                    }
                }
            }

            res.output = inputs[0];
            res.output.curves = std::make_shared<CurveNetwork>(std::move(rb.net));
            if (block_size > requested_block) {
                // The requested lattice exceeded kMaxHalfCells blocks per side; report the block size actually used.
                res.output.metadata["roads_effective_block_size_m"] = std::to_string(block_size);
            }
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 2. roads.grade_terrain
    reg.register_op({
        "roads.grade_terrain",
        "Roads",
        "Automatically cuts/fills the terrain along non-bridge roads (never filling cells of 'water_mask') and generates 'road_mask' and 'road_dist' layers.",
        1,
        1,
        {
            {"embankment_width", "Embankment Blend (m)", "Smooth cut/fill transition width outside sidewalks", 14.0},
            {"flatten_strength", "Grading Strength", "Blend factor for roadbed leveling (0..1)", 1.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty() ||
                !inputs[0].curves || inputs[0].curves->empty()) {
                res.error = "roads.grade_terrain requires both a Heightfield and a CurveNetwork on input 0";
                return res;
            }

            const auto& in_hf = *inputs[0].heightfield;
            const auto& net = *inputs[0].curves;
            auto hcol = required_height(in_hf, ctx, res);
            if (!hcol) return res;
            const FloatColumnPtr water_col = optional_layer(in_hf, "water_mask", ctx, &res.pcie_download_bytes);

            // Bounded blend width: an unbounded value turns every segment's bounding box into the whole grid.
            const float emb = param_f32(node, "embankment_width", 14.0, 1.0, 250.0);
            const float strength = param_f32(node, "flatten_strength", 1.0, 0.0, 1.0);

            const std::size_t n = static_cast<std::size_t>(in_hf.width) * in_hf.height;
            std::vector<float> graded = *hcol;
            std::vector<float> road_mask(n, 0.0f);
            std::vector<float> road_dist(n, 1e5f);
            std::vector<float> best_weight(n, 0.0f);
            std::vector<float> target_h(n, 0.0f);

            const float cell_x = safe_cell(in_hf.cell_size_x());
            const float cell_z = safe_cell(in_hf.cell_size_z());
            const int32_t last_x = static_cast<int32_t>(in_hf.width) - 1;
            const int32_t last_z = static_cast<int32_t>(in_hf.height) - 1;
            const float extent_x = static_cast<float>(last_x) * cell_x;
            const float extent_z = static_cast<float>(last_z) * cell_z;

            struct GradeSegment {
                const CurveEdge* edge;
                Vec3f a, b;
                float half_road, max_r;
                int32_t gx0, gx1, gz0, gz1;
            };
            std::vector<GradeSegment> segments;
            for (const auto& edge : net.edges) {
                if (edge.samples.size() < 2 || edge.road_class == RoadClass::River || edge.is_tunnel) continue;
                const float total_w = edge.total_width();
                const float half_road = std::isfinite(total_w) ? std::clamp(total_w * 0.5f, 0.0f, 250.0f) : 0.0f;
                const float max_r = half_road + emb;
                for (std::size_t s = 1; s < edge.samples.size(); ++s) {
                    const Vec3f& a = edge.samples[s - 1];
                    const Vec3f& b = edge.samples[s];
                    // Non-finite samples would poison road_dist (max(0, NaN) == 0) and break the index maths.
                    if (!is_finite_point(a) || !is_finite_point(b)) continue;
                    const float min_x = std::min(a.x, b.x) - max_r;
                    const float max_x = std::max(a.x, b.x) + max_r;
                    const float min_z = std::min(a.z, b.z) - max_r;
                    const float max_z = std::max(a.z, b.z) + max_r;
                    if (max_x < 0.0f || max_z < 0.0f || min_x > extent_x || min_z > extent_z) continue;
                    segments.push_back({&edge, a, b, half_road, max_r,
                                        clamp_index(std::floor(static_cast<double>(min_x) / cell_x), 0, last_x),
                                        clamp_index(std::ceil(static_cast<double>(max_x) / cell_x), 0, last_x),
                                        clamp_index(std::floor(static_cast<double>(min_z) / cell_z), 0, last_z),
                                        clamp_index(std::ceil(static_cast<double>(max_z) / cell_z), 0, last_z)});
                }
            }

            // Every band of rows walks the segments in the same order, so ties resolve as in a serial pass.
            const std::size_t width = in_hf.width;
            parallel_for(0, in_hf.height, 64, [&](std::size_t row_begin, std::size_t row_end) {
                for (const GradeSegment& seg : segments) {
                    const CurveEdge& edge = *seg.edge;
                    const Vec3f& a = seg.a;
                    const Vec3f& b = seg.b;
                    const float half_road = seg.half_road, max_r = seg.max_r;
                    const int32_t gz0 = std::max(seg.gz0, static_cast<int32_t>(row_begin));
                    const int32_t gz1 = std::min(seg.gz1, static_cast<int32_t>(row_end) - 1);
                    for (int32_t gz = gz0; gz <= gz1; ++gz) {
                        const float wz = static_cast<float>(gz) * cell_z;
                        for (int32_t gx = seg.gx0; gx <= seg.gx1; ++gx) {
                            const float wx = static_cast<float>(gx) * cell_x;
                            float t = 0.0f;
                            const float d = dist_point_to_segment_2d(wx, wz, a.x, a.z, b.x, b.z, t);
                            const std::size_t idx = static_cast<std::size_t>(gz) * width + static_cast<std::size_t>(gx);

                            // Elevated viaducts keep surface street clearance unobstructed, but prevent buildings under deck
                            if (!edge.is_elevated) {
                                const float edge_dist = std::max(0.0f, d - half_road);
                                if (edge_dist < road_dist[idx]) {
                                    road_dist[idx] = edge_dist;
                                }
                            }
                            if (d <= half_road) {
                                road_mask[idx] = std::max(road_mask[idx], edge.is_elevated ? 0.55f : 1.0f);
                            } else if (d < half_road + 2.0f) {
                                road_mask[idx] = std::max(road_mask[idx], (1.0f - (d - half_road) * 0.5f) * (edge.is_elevated ? 0.55f : 1.0f));
                            }

                            if (!edge.is_bridge && !edge.is_elevated && d <= max_r) {
                                const float w = 1.0f - quintic_smoothstep(half_road, max_r, d);
                                const float deck_y = a.y + (b.y - a.y) * t;
                                if (w > best_weight[idx]) {
                                    best_weight[idx] = w;
                                    target_h[idx] = deck_y;
                                }
                            }
                        }
                    }
                }
                for (std::size_t i = row_begin * width; i < row_end * width; ++i) {
                    float w = best_weight[i] * strength;
                    // Embankments stop at the shore: filling a river bed would dam the river.
                    if (water_col && target_h[i] > graded[i]) w *= 1.0f - std::clamp((*water_col)[i] * 4.0f, 0.0f, 1.0f);
                    if (w > 0.0f) {
                        graded[i] = graded[i] + (target_h[i] - graded[i]) * w;
                    }
                }
            });

            auto hf = std::make_shared<Heightfield>(in_hf);
            hf->set_layer("height", std::move(graded));
            hf->set_layer("road_mask", std::move(road_mask));
            hf->set_layer("road_dist", std::move(road_dist));

            res.output = inputs[0];
            res.output.heightfield = std::move(hf);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 3. roads.generate_intersections
    reg.register_op({
        "roads.generate_intersections",
        "Roads",
        "Computes the surface, right of way, crosswalks and stop lines of every crossing of at least three at-grade roads, "
        "and places traffic lights (major crossings) and stop / yield signs as instances with their own meshes. "
        "roads.to_mesh then builds these surfaces and markings.",
        1,
        1,
        {
            {"traffic_lights", "Traffic Lights", "Lights on crossings of two arterial roads (Highway / Avenue); otherwise signs decide", true},
            {"signs", "Stop / Yield Signs", "Signs on the minor roads of the other crossings and at roundabout entries", true},
            {"crosswalks", "Crosswalks", "Crosswalks on roads that have sidewalks", true},
            {"drive_side", "Drive Side", "right or left: side of the road the signs and lights stand on", std::string("right")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].curves || inputs[0].curves->empty()) {
                res.error = "roads.generate_intersections requires a CurveNetwork on input 0";
                return res;
            }
            const std::string side = param_str(node, "drive_side", "right");
            if (side != "right" && side != "left") {
                res.error = "roads.generate_intersections: unknown drive_side '" + side + "' (expected right or left)";
                return res;
            }
            roads::JunctionOptions options;
            options.traffic_lights = param_bool(node, "traffic_lights", true);
            options.signs = param_bool(node, "signs", true);
            options.crosswalks = param_bool(node, "crosswalks", true);

            auto net = std::make_shared<CurveNetwork>(*inputs[0].curves);
            net->junctions = roads::compute_junctions(*net, options);
            auto instances = inputs[0].instances ? std::make_shared<InstanceSet>(*inputs[0].instances)
                                                 : std::make_shared<InstanceSet>();
            roads::StreetFurnitureStats placed;
            roads::append_junction_furniture(*net, side == "left", *instances, placed);

            res.output = inputs[0];
            res.output.metadata["junctions"] = std::to_string(net->junctions.size());
            res.output.metadata["junction_traffic_lights"] = std::to_string(placed.traffic_lights);
            res.output.metadata["junction_stop_signs"] = std::to_string(placed.stop_signs);
            res.output.metadata["junction_yield_signs"] = std::to_string(placed.yield_signs);
            res.output.curves = std::move(net);
            res.output.instances = std::move(instances);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 4. roads.to_mesh
    reg.register_op({
        "roads.to_mesh",
        "Roads",
        "Builds the road surfaces of a CurveNetwork as an upward-facing PolyMesh with UVs. With intersections on: carriageways, "
        "raised sidewalks, junction surfaces, crosswalks, stop lines and lane markings with vertex colours; off: one flat ribbon per road.",
        1,
        1,
        {
            {"deck_offset_m", "Deck Offset (m)", "Vertical offset above terrain to avoid z-fighting", 0.15},
            {"intersections", "Intersections & Markings", "Real junction surfaces, sidewalks and markings instead of overlapping flat ribbons", true},
            {"drive_side", "Drive Side", "right or left: half of the road that carries the stop lines", std::string("right")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].curves || inputs[0].curves->empty()) {
                res.error = "roads.to_mesh requires a CurveNetwork on input 0";
                return res;
            }
            const std::string side = param_str(node, "drive_side", "right");
            if (side != "right" && side != "left") {
                res.error = "roads.to_mesh: unknown drive_side '" + side + "' (expected right or left)";
                return res;
            }
            roads::RoadMeshOptions options;
            options.deck_offset_m = param_f32(node, "deck_offset_m", 0.15, -1000.0, 1000.0);
            options.intersections = param_bool(node, "intersections", true);
            options.drive_on_left = side == "left";
            roads::RoadMeshStats stats;
            auto mesh = roads::build_road_mesh(*inputs[0].curves, options, stats);

            res.output = inputs[0];
            res.output.mesh = std::move(mesh);
            res.output.metadata["road_mesh_edges"] = std::to_string(stats.edges);
            res.output.metadata["road_mesh_junctions"] = std::to_string(stats.junctions);
            res.output.metadata["road_mesh_crosswalks"] = std::to_string(stats.crosswalks);
            res.output.metadata["road_mesh_stop_lines"] = std::to_string(stats.stop_lines);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 5. roads.generate_highway_and_tunnels (Multi-Level Elevated Viaducts + Interchange Ramps + Rock-Cut Tunnels!)
    reg.register_op({
        "roads.generate_highway_and_tunnels",
        "Roads",
        "Constructs a civil-engineered multi-level elevated expressway viaduct with curved interchange off-ramps and automatic rock-cut mountain tunnels when crossing steep ridges.",
        1,
        1,
        {
            {"clearance_m", "Viaduct Clearance (m)", "Target elevated deck height above valley floor", 11.0},
            {"tunnel_cover_m", "Tunnel Overburden (m)", "Rock depth above grade that triggers a bored mountain tunnel", 6.5},
            {"corridor_z_ratio", "Corridor Z Ratio", "Normalized Z position (0..1) of the expressway alignment", 0.30},
            {"add_interchange_ramps", "Interchange Ramps", "Generate curved descending off-ramps connecting viaduct to surface arterials", true},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "roads.generate_highway_and_tunnels requires a Heightfield on input 0";
                return res;
            }
            const auto& hf = *inputs[0].heightfield;
            auto hcol = required_height(hf, ctx, res);
            if (!hcol) return res;
            if (!(std::isfinite(hf.world_size_x) && std::isfinite(hf.world_size_z) &&
                  hf.world_size_x > 0.0f && hf.world_size_z > 0.0f)) {
                res.error = "roads.generate_highway_and_tunnels requires a heightfield with a finite, positive world size";
                return res;
            }

            CurveNetwork net = inputs[0].curves ? *inputs[0].curves : CurveNetwork{};
            net.junctions.clear();
            const float clearance = param_f32(node, "clearance_m", 11.0, 4.0, 35.0);
            const float tunnel_cover = param_f32(node, "tunnel_cover_m", 6.5, 2.5, 40.0);
            const float z_ratio = param_f32(node, "corridor_z_ratio", 0.30, 0.12, 0.88);
            const bool add_ramps = param_bool(node, "add_interchange_ramps", true);

            const float W = hf.world_size_x;
            const float D = hf.world_size_z;
            const float margin = std::min(28.0f, 0.25f * W);

            // Cubic Bezier expressway sweeping smoothly across the terrain shoulder & elevated over the urban edge
            const Vec3f c0{margin, 0.0f, D * (z_ratio + 0.08f)};
            const Vec3f c1{W * 0.34f, 0.0f, D * (z_ratio - 0.10f)};
            const Vec3f c2{W * 0.66f, 0.0f, D * (z_ratio + 0.12f)};
            const Vec3f c3{W - margin, 0.0f, D * (z_ratio - 0.04f)};

            const int N = 56;
            std::vector<Vec3f> raw_pts(static_cast<std::size_t>(N));
            std::vector<float> ground_y(static_cast<std::size_t>(N));
            for (int i = 0; i < N; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(N - 1);
                const float u = 1.0f - t;
                const float wx = u * u * u * c0.x + 3.0f * u * u * t * c1.x + 3.0f * u * t * t * c2.x + t * t * t * c3.x;
                const float wz = u * u * u * c0.z + 3.0f * u * u * t * c1.z + 3.0f * u * t * t * c2.z + t * t * t * c3.z;
                ground_y[static_cast<std::size_t>(i)] = sample_hf_bilinear(hf, *hcol, wx, wz);
                raw_pts[static_cast<std::size_t>(i)] = {wx, ground_y[static_cast<std::size_t>(i)], wz};
            }

            // Compute low-grade civil highway profile: gently arched bridge/viaduct over valleys, boring straight through mountain ridges!
            float mean_low = 0.0f;
            {
                std::vector<float> sorted_y = ground_y;
                std::sort(sorted_y.begin(), sorted_y.end());
                mean_low = sorted_y[static_cast<std::size_t>(sorted_y.size() * 0.35)];
            }
            const float cruise_y = mean_low + clearance;

            std::vector<float> grade_y(static_cast<std::size_t>(N));
            for (int i = 0; i < N; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(N - 1);
                const float end_ramp = std::min(1.0f, std::min(t, 1.0f - t) * 7.5f);
                const float smooth_ramp = end_ramp * end_ramp * (3.0f - 2.0f * end_ramp);
                const float target = ground_y[static_cast<std::size_t>(i)] * (1.0f - smooth_ramp) + cruise_y * smooth_ramp;
                // Keep grade strictly smooth (prevent climbing steep mountain peaks so tunnel bore triggers cleanly!)
                grade_y[static_cast<std::size_t>(i)] = target;
            }
            // Laplacian vertical curve smoothing (<= 4% highway grade)
            for (int iter = 0; iter < 12; ++iter) {
                std::vector<float> tmp = grade_y;
                for (int i = 1; i + 1 < N; ++i) {
                    tmp[static_cast<std::size_t>(i)] =
                        0.25f * grade_y[static_cast<std::size_t>(i - 1)] +
                        0.50f * grade_y[static_cast<std::size_t>(i)] +
                        0.25f * grade_y[static_cast<std::size_t>(i + 1)];
                }
                grade_y = std::move(tmp);
            }
            for (int i = 0; i < N; ++i) raw_pts[static_cast<std::size_t>(i)].y = grade_y[static_cast<std::size_t>(i)];

            // Classify each sample: 0=surface highway, 1=elevated viaduct, 2=bored mountain tunnel
            std::vector<uint8_t> mode(static_cast<std::size_t>(N), 0u);
            for (int i = 0; i < N; ++i) {
                const float diff = grade_y[static_cast<std::size_t>(i)] - ground_y[static_cast<std::size_t>(i)];
                if (diff <= -tunnel_cover) mode[static_cast<std::size_t>(i)] = 2u;
                else if (diff >= 2.8f) mode[static_cast<std::size_t>(i)] = 1u;
                else mode[static_cast<std::size_t>(i)] = 0u;
            }
            // De-flicker single-sample spikes
            for (int i = 1; i + 1 < N; ++i) {
                if (mode[static_cast<std::size_t>(i - 1)] == mode[static_cast<std::size_t>(i + 1)]) {
                    mode[static_cast<std::size_t>(i)] = mode[static_cast<std::size_t>(i - 1)];
                }
            }

            auto add_hw_node = [&](const Vec3f& p) -> uint32_t {
                const uint32_t id = static_cast<uint32_t>(net.nodes.size());
                net.nodes.push_back({id, p, {}});
                return id;
            };

            uint32_t viaduct_edges = 0;
            uint32_t tunnel_edges = 0;
            uint32_t ramp_edges = 0;

            // Plan the interchange ramps BEFORE emitting the highway, so the highway can be split at every ramp tap
            // and each ramp shares a real node with it. (A ramp that merely touches an interior highway sample is
            // unreachable for anything that walks the graph, e.g. the navigation builder.)
            struct RampPlan {
                int tap_sample = 0;        // Index into raw_pts where the ramp leaves the highway
                uint32_t surface_node = 0; // Street node the ramp lands on
                int dir = 0;               // 0 = forward diamond off-ramp, 1 = sweeping cloverleaf/trumpet loop on-ramp
                float tx = 0.0f;
                float tz = 0.0f;
                float nx = 0.0f;
                float nz = 0.0f;
                float side_sign = 1.0f;
            };
            std::vector<RampPlan> ramp_plans;
            std::vector<uint8_t> split_at(static_cast<std::size_t>(N), 0u);

            const std::size_t orig_nodes = inputs[0].curves ? inputs[0].curves->nodes.size() : 0u;
            if (add_ramps && orig_nodes > 0u) {
                // Only nodes that carry a drivable surface road may receive a ramp: not the orphan lattice nodes left
                // behind by pruning, not rail / river / tunnel / viaduct nodes.
                std::vector<uint8_t> drivable_node(orig_nodes, 0u);
                for (const auto& oe : inputs[0].curves->edges) {
                    if (!is_drivable_surface_edge(oe)) continue;
                    if (oe.start_node < orig_nodes) drivable_node[oe.start_node] = 1u;
                    if (oe.end_node < orig_nodes) drivable_node[oe.end_node] = 1u;
                }

                const int tap_indices[2] = {N / 3, (2 * N) / 3};
                for (int r_i = 0; r_i < 2; ++r_i) {
                    const int idx = tap_indices[r_i];
                    if (mode[static_cast<std::size_t>(idx)] == 2u) continue; // Don't branch a ramp inside solid rock!
                    const Vec3f tap = raw_pts[static_cast<std::size_t>(idx)];
                    const Vec3f tap_next = raw_pts[static_cast<std::size_t>(std::min(N - 1, idx + 1))];
                    float tx = tap_next.x - tap.x, tz = tap_next.z - tap.z;
                    const float tl = std::max(1e-4f, std::sqrt(tx * tx + tz * tz));
                    tx /= tl; tz /= tl;
                    const float nx = -tz, nz = tx;

                    // Pick nearest drivable surface street node 45..165m away from the viaduct tap
                    uint32_t best_surf = UINT32_MAX;
                    float best_d = 1e9f;
                    for (std::size_t ni = 0; ni < orig_nodes; ++ni) {
                        if (drivable_node[ni] == 0u) continue;
                        const Vec3f& np = net.nodes[ni].position;
                        const float dx = np.x - tap.x, dz = np.z - tap.z;
                        const float d = std::sqrt(dx * dx + dz * dz);
                        if (d >= 45.0f && d <= 165.0f && d < best_d) {
                            best_d = d;
                            best_surf = static_cast<uint32_t>(ni);
                        }
                    }
                    if (best_surf == UINT32_MAX) continue;

                    const Vec3f dst = net.nodes[best_surf].position;
                    const float side_sign = ((dst.x - tap.x) * nx + (dst.z - tap.z) * nz >= 0.0f) ? 1.0f : -1.0f;

                    // Twin bidirectional ramps: [0] forward diamond off-ramp + [1] sweeping cloverleaf/trumpet loop on-ramp!
                    for (int dir = 0; dir < 2; ++dir) {
                        const int t_idx = std::clamp(idx + (dir == 0 ? 0 : -2), 1, N - 2);
                        if (mode[static_cast<std::size_t>(t_idx)] == 2u) continue;
                        RampPlan rp;
                        rp.tap_sample = t_idx;
                        rp.surface_node = best_surf;
                        rp.dir = dir;
                        rp.tx = tx;
                        rp.tz = tz;
                        rp.nx = nx;
                        rp.nz = nz;
                        rp.side_sign = side_sign;
                        ramp_plans.push_back(rp);
                        split_at[static_cast<std::size_t>(t_idx)] = 1u;
                    }
                }
            }

            // Emit contiguous highway runs cleanly split at viaduct/tunnel portal transitions and at ramp taps
            std::vector<uint32_t> sample_node(static_cast<std::size_t>(N), UINT32_MAX);
            uint32_t prev_nid = add_hw_node(raw_pts.front());
            sample_node[0] = prev_nid;
            int seg_start = 0;
            for (int i = 1; i < N; ++i) {
                const bool is_last = (i == N - 1);
                const bool mode_change = mode[static_cast<std::size_t>(i)] != mode[static_cast<std::size_t>(seg_start)];
                if (is_last || mode_change || split_at[static_cast<std::size_t>(i)] != 0u) {
                    const int seg_end = i;
                    const uint32_t end_nid = add_hw_node(raw_pts[static_cast<std::size_t>(seg_end)]);
                    sample_node[static_cast<std::size_t>(seg_end)] = end_nid;
                    CurveEdge e;
                    e.id = static_cast<uint32_t>(net.edges.size());
                    e.start_node = prev_nid;
                    e.end_node = end_nid;
                    e.road_class = RoadClass::Highway;
                    e.width = 14.5f;
                    e.sidewalk_width = 1.2f;
                    e.lanes = 4;
                    e.speed_limit_kmh = 110.0f;
                    const uint8_t m = mode[static_cast<std::size_t>(seg_start)];
                    e.is_elevated = (m == 1u);
                    e.is_tunnel = (m == 2u);
                    float max_clear = 0.0f;
                    for (int k = seg_start; k <= seg_end; ++k) {
                        e.samples.push_back(raw_pts[static_cast<std::size_t>(k)]);
                        max_clear = std::max(max_clear, grade_y[static_cast<std::size_t>(k)] - ground_y[static_cast<std::size_t>(k)]);
                    }
                    e.deck_clearance_m = std::max(0.0f, max_clear);
                    if (e.is_elevated) ++viaduct_edges;
                    if (e.is_tunnel) ++tunnel_edges;
                    net.nodes[prev_nid].incident_edges.push_back(e.id);
                    net.nodes[end_nid].incident_edges.push_back(e.id);
                    net.edges.push_back(std::move(e));
                    prev_nid = end_nid;
                    seg_start = i;
                }
            }

            // Build the planned interchange ramps. Each ramp starts on the highway node created at its tap sample.
            // The descending part that still clears the ground is an elevated edge; the touch-down tail that runs
            // at grade is a separate surface edge, so roads.grade_terrain grades it and road_dist accounts for it.
            constexpr int kRampSamples = 19;
            constexpr float kElevatedClearance = 2.8f; // Same threshold that classifies viaduct samples above
            for (const RampPlan& rp : ramp_plans) {
                const uint32_t tap_nid = sample_node[static_cast<std::size_t>(rp.tap_sample)];
                if (tap_nid == UINT32_MAX || rp.surface_node >= net.nodes.size()) continue;
                const uint32_t surf_nid = rp.surface_node;
                // Copies, not references: add_hw_node below may reallocate net.nodes.
                const Vec3f rtap = raw_pts[static_cast<std::size_t>(rp.tap_sample)];
                const Vec3f dst = net.nodes[surf_nid].position;
                const float dsign = (rp.dir == 0) ? 1.0f : -1.0f;
                const float lat1 = (rp.dir == 1 ? 26.0f : 8.0f) * rp.side_sign;
                const float lat2 = (rp.dir == 1 ? 38.0f : 16.0f) * rp.side_sign;

                const Vec3f p1{
                    rtap.x + rp.tx * (36.0f * dsign) + rp.nx * lat1,
                    rtap.y - 1.4f,
                    rtap.z + rp.tz * (36.0f * dsign) + rp.nz * lat1,
                };
                const Vec3f p2{
                    (rtap.x + dst.x) * 0.5f + rp.nx * lat2 - rp.tx * (18.0f * dsign),
                    (rtap.y + dst.y) * 0.5f,
                    (rtap.z + dst.z) * 0.5f + rp.nz * lat2 - rp.tz * (18.0f * dsign),
                };

                std::vector<Vec3f> ramp_pts(static_cast<std::size_t>(kRampSamples));
                std::vector<float> ramp_clear(static_cast<std::size_t>(kRampSamples), 0.0f);
                for (int k = 0; k < kRampSamples; ++k) {
                    const float t = static_cast<float>(k) / static_cast<float>(kRampSamples - 1);
                    const float u = 1.0f - t;
                    const float rx = u * u * u * rtap.x + 3.0f * u * u * t * p1.x + 3.0f * u * t * t * p2.x + t * t * t * dst.x;
                    const float rz = u * u * u * rtap.z + 3.0f * u * u * t * p1.z + 3.0f * u * t * t * p2.z + t * t * t * dst.z;
                    const float g_y = sample_hf_bilinear(hf, *hcol, rx, rz);
                    const float smooth_t = t * t * (3.0f - 2.0f * t);
                    const float ry = std::max(g_y + 0.15f, rtap.y * (1.0f - smooth_t) + dst.y * smooth_t);
                    ramp_pts[static_cast<std::size_t>(k)] = {rx, ry, rz};
                    ramp_clear[static_cast<std::size_t>(k)] = ry - g_y;
                }
                // The end samples coincide exactly with the nodes they connect.
                ramp_pts.front() = rtap;
                ramp_clear.front() = rtap.y - ground_y[static_cast<std::size_t>(rp.tap_sample)];
                ramp_pts.back() = dst;
                ramp_clear.back() = dst.y - sample_hf_bilinear(hf, *hcol, dst.x, dst.z);

                // First sample of the at-grade tail: every sample from 'touch' to the end is below the viaduct clearance.
                int touch = kRampSamples;
                while (touch > 0 && ramp_clear[static_cast<std::size_t>(touch - 1)] < kElevatedClearance) --touch;

                auto emit_ramp = [&](uint32_t a_nid, uint32_t b_nid, int k0, int k1, bool elevated) {
                    CurveEdge ramp;
                    ramp.id = static_cast<uint32_t>(net.edges.size());
                    ramp.start_node = a_nid;
                    ramp.end_node = b_nid;
                    ramp.road_class = RoadClass::Highway;
                    ramp.width = 6.4f;
                    ramp.sidewalk_width = 0.7f;
                    ramp.lanes = 2;
                    ramp.speed_limit_kmh = 65.0f;
                    ramp.is_elevated = elevated;
                    float max_clear = 0.0f;
                    for (int k = k0; k <= k1; ++k) {
                        ramp.samples.push_back(ramp_pts[static_cast<std::size_t>(k)]);
                        max_clear = std::max(max_clear, ramp_clear[static_cast<std::size_t>(k)]);
                    }
                    ramp.deck_clearance_m = elevated ? std::max(2.0f, max_clear) : 0.0f;
                    net.nodes[a_nid].incident_edges.push_back(ramp.id);
                    net.nodes[b_nid].incident_edges.push_back(ramp.id);
                    net.edges.push_back(std::move(ramp));
                    ++ramp_edges;
                };

                if (touch == 0) {
                    // Tap on a surface stretch of the highway: the whole ramp runs at grade.
                    emit_ramp(tap_nid, surf_nid, 0, kRampSamples - 1, false);
                } else if (touch >= kRampSamples - 1) {
                    // No at-grade tail of at least one segment: the ramp stays a single elevated edge.
                    emit_ramp(tap_nid, surf_nid, 0, kRampSamples - 1, true);
                } else {
                    const uint32_t touch_nid = add_hw_node(ramp_pts[static_cast<std::size_t>(touch)]);
                    emit_ramp(tap_nid, touch_nid, 0, touch, true);
                    emit_ramp(touch_nid, surf_nid, touch, kRampSamples - 1, false);
                }
            }

            res.output = inputs[0];
            res.output.curves = std::make_shared<CurveNetwork>(std::move(net));
            res.output.metadata["highway_viaduct_edges"] = std::to_string(viaduct_edges);
            res.output.metadata["highway_tunnel_edges"] = std::to_string(tunnel_edges);
            res.output.metadata["highway_ramp_edges"] = std::to_string(ramp_edges);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 6. roads.generate_rail_and_quays (High-Radius R>=120m Railway/Tramway + Station Hub + Waterfront Stone Quays!)
    reg.register_op({
        "roads.generate_rail_and_quays",
        "Roads",
        "Generates a sweeping high-radius (R >= 120m) regional railway/tramway corridor with steel-truss bridges, rail tunnels, a train station anchor hub, and dressed-stone waterfront quays.",
        1,
        1,
        {
            {"corridor_z_ratio", "Rail Z Ratio", "Normalized Z position (0..1) of the railway alignment", 0.72},
            {"curve_amplitude_m", "Curve Amplitude (m)", "Gentle railway curve sweep maintaining radius >= 120m", 68.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "roads.generate_rail_and_quays requires a Heightfield on input 0";
                return res;
            }
            const auto& hf = *inputs[0].heightfield;
            auto hcol = required_height(hf, ctx, res);
            if (!hcol) return res;
            if (!(std::isfinite(hf.world_size_x) && std::isfinite(hf.world_size_z) &&
                  hf.world_size_x > 0.0f && hf.world_size_z > 0.0f)) {
                res.error = "roads.generate_rail_and_quays requires a heightfield with a finite, positive world size";
                return res;
            }
            FloatColumnPtr water_col = optional_layer(hf, "water_mask", ctx, &res.pcie_download_bytes);

            CurveNetwork net = inputs[0].curves ? *inputs[0].curves : CurveNetwork{};
            const float z_ratio = param_f32(node, "corridor_z_ratio", 0.72, 0.15, 0.88);
            const float requested_amp = param_f32(node, "curve_amplitude_m", 68.0, 10.0, 150.0);
            const float W = hf.world_size_x, D = hf.world_size_z;
            // Margins shrink on tiny worlds so the clamp range below never inverts.
            const float margin = std::min(24.0f, 0.25f * W);
            const float margin_z = std::min(24.0f, 0.25f * D);

            // The alignment is z(x) = z0 + amp * sin(k * x + c) with k = 1.4 * pi / span, whose tightest curve radius
            // is 1 / (amp * k^2). Cap the amplitude so the advertised R >= 120 m also holds on small worlds.
            const float span = std::max(1.0f, W - 2.0f * margin);
            const float wave_k = (1.4f * kPi) / span;
            const float amp = std::min(requested_amp, 1.0f / (120.0f * wave_k * wave_k));

            // Gentle large-radius (R >= 120m) double-track railway alignment sweeping through the southern valley
            const int N = 52;
            std::vector<Vec3f> pts(static_cast<std::size_t>(N));
            std::vector<float> gy(static_cast<std::size_t>(N));
            for (int i = 0; i < N; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(N - 1);
                const float wx = margin + t * (W - 2.0f * margin);
                const float wz = std::clamp(D * z_ratio + std::sin(t * kPi * 1.4f - 0.5f) * amp, margin_z, D - margin_z);
                gy[static_cast<std::size_t>(i)] = sample_hf_bilinear(hf, *hcol, wx, wz);
                pts[static_cast<std::size_t>(i)] = {wx, gy[static_cast<std::size_t>(i)], wz};
            }

            // Ultra-gentle railway vertical profile (<= 2.2% grade!)
            std::vector<float> rail_y = gy;
            for (int it = 0; it < 28; ++it) {
                std::vector<float> tmp = rail_y;
                for (int i = 1; i + 1 < N; ++i) {
                    tmp[static_cast<std::size_t>(i)] =
                        0.25f * rail_y[static_cast<std::size_t>(i - 1)] +
                        0.50f * rail_y[static_cast<std::size_t>(i)] +
                        0.25f * rail_y[static_cast<std::size_t>(i + 1)];
                }
                rail_y = std::move(tmp);
            }
            for (int i = 0; i < N; ++i) pts[static_cast<std::size_t>(i)].y = rail_y[static_cast<std::size_t>(i)];

            // Classify rail segments: 0=ballast track, 1=steel truss rail bridge (water or valley drop), 2=rail tunnel
            std::vector<uint8_t> mode(static_cast<std::size_t>(N), 0u);
            for (int i = 0; i < N; ++i) {
                const float diff = rail_y[static_cast<std::size_t>(i)] - gy[static_cast<std::size_t>(i)];
                const float wm = water_col ? sample_hf_bilinear(hf, *water_col, pts[static_cast<std::size_t>(i)].x, pts[static_cast<std::size_t>(i)].z) : 0.0f;
                if (diff <= -6.0f) mode[static_cast<std::size_t>(i)] = 2u;
                else if (wm > 0.12f || diff >= 3.5f) mode[static_cast<std::size_t>(i)] = 1u;
                else mode[static_cast<std::size_t>(i)] = 0u;
            }

            auto add_node = [&](const Vec3f& p) -> uint32_t {
                const uint32_t id = static_cast<uint32_t>(net.nodes.size());
                net.nodes.push_back({id, p, {}});
                return id;
            };

            uint32_t rail_edges = 0;
            uint32_t prev_nid = add_node(pts.front());
            int seg_start = 0;
            for (int i = 1; i < N; ++i) {
                const bool last = (i == N - 1);
                if (last || mode[static_cast<std::size_t>(i)] != mode[static_cast<std::size_t>(seg_start)]) {
                    const uint32_t end_nid = add_node(pts[static_cast<std::size_t>(i)]);
                    CurveEdge e;
                    e.id = static_cast<uint32_t>(net.edges.size());
                    e.start_node = prev_nid;
                    e.end_node = end_nid;
                    e.road_class = RoadClass::Rail;
                    e.width = 5.4f;
                    e.sidewalk_width = 0.0f;
                    e.lanes = 2;
                    e.speed_limit_kmh = 160.0f;
                    e.is_bridge = (mode[static_cast<std::size_t>(seg_start)] == 1u);
                    e.is_tunnel = (mode[static_cast<std::size_t>(seg_start)] == 2u);
                    for (int k = seg_start; k <= i; ++k) e.samples.push_back(pts[static_cast<std::size_t>(k)]);
                    net.nodes[prev_nid].incident_edges.push_back(e.id);
                    net.nodes[end_nid].incident_edges.push_back(e.id);
                    net.edges.push_back(std::move(e));
                    ++rail_edges;
                    prev_nid = end_nid;
                    seg_start = i;
                }
            }

            // Pick best dry central point along rail corridor for the Grand Railway Terminal!
            // The middle half of the corridor is searched first; if it has no ballast-track sample the whole corridor
            // is searched, then bridge samples, so the terminal only ends up inside a tunnel when nothing else exists.
            int best_st = -1;
            float best_score = 1e9f;
            auto scan_station = [&](int lo, int hi, uint8_t wanted_mode) {
                for (int i = lo; i <= hi; ++i) {
                    if (mode[static_cast<std::size_t>(i)] != wanted_mode) continue;
                    const float dx = pts[static_cast<std::size_t>(i)].x - W * 0.5f;
                    const float sl = sample_slope_deg(hf, *hcol, pts[static_cast<std::size_t>(i)].x, pts[static_cast<std::size_t>(i)].z);
                    const float sc = std::abs(dx) * 0.2f + sl * 6.0f;
                    if (sc < best_score) { best_score = sc; best_st = i; }
                }
            };
            scan_station(N / 4, (3 * N) / 4, 0u);
            if (best_st < 0) scan_station(1, N - 2, 0u);
            if (best_st < 0) scan_station(1, N - 2, 1u);
            if (best_st < 0) best_st = N / 2;
            const uint8_t st_mode = mode[static_cast<std::size_t>(best_st)];
            const Vec3f st_p = pts[static_cast<std::size_t>(best_st)];
            const Vec3f st_n = pts[static_cast<std::size_t>(std::min(N - 1, best_st + 1))];
            const float st_yaw = std::atan2(st_n.x - st_p.x, st_n.z - st_p.z);

            res.output = inputs[0];
            res.output.curves = std::make_shared<CurveNetwork>(std::move(net));
            res.output.metadata["rail_edges"] = std::to_string(rail_edges);
            res.output.metadata["rail_station_x"] = std::to_string(st_p.x);
            res.output.metadata["rail_station_z"] = std::to_string(st_p.z);
            res.output.metadata["rail_station_yaw"] = std::to_string(st_yaw);
            res.output.metadata["rail_station_on"] = (st_mode == 0u) ? "track" : ((st_mode == 1u) ? "bridge" : "tunnel");
            if (amp < requested_amp) {
                res.output.metadata["rail_effective_curve_amplitude_m"] = std::to_string(amp);
            }
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 7. edit.draw_road_spline
    reg.register_op({
        "edit.draw_road_spline",
        "Edit",
        "Adds a smooth Catmull-Rom road, trail or rail track through interactive world-space control points. An at-grade road shares "
        "a node with every road it crosses or ends on, and becomes a bridge over water. An elevated road passes over everything. "
        "A River is stored as a free curve and does not carve the terrain.",
        1,
        1,
        {
            {"points_json", "Control Points JSON", "JSON array of {x, z} world control points", std::string("[]")},
            {"road_class", "Road Class", "Avenue, Highway, Street, Alley, Path, Rail or River", std::string("Avenue")},
            {"elevated", "Elevated Viaduct", "Lift spline above terrain on concrete piers", false},
            {"clearance_m", "Clearance (m)", "Deck height above terrain when elevated", 10.0},
            {"connect", "Connect To Network", "Create junctions with the existing roads (rails only join rails)", true},
            {"snap_m", "End Snap (m)", "An end this close to a road is attached to it (0 = only real crossings)", 12.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "edit.draw_road_spline requires a Heightfield on input 0";
                return res;
            }
            const std::string rc_str = param_str(node, "road_class", "Avenue");
            DrawnRoad road;
            if (!parse_drawn_road(rc_str, road)) {
                res.error = "edit.draw_road_spline: unknown road_class '" + rc_str +
                            "' (expected Avenue, Highway, Street, Alley, Path, Rail or River)";
                return res;
            }
            const auto& hf = *inputs[0].heightfield;
            auto hcol = required_height(hf, ctx, res);
            if (!hcol) return res;

            nlohmann::json jpts;
            try {
                jpts = nlohmann::json::parse(param_str(node, "points_json", "[]"));
            } catch (const std::exception& e) {
                res.error = std::string("Invalid points_json: ") + e.what();
                return res;
            }
            if (!jpts.is_array()) {
                res.error = "points_json must be a JSON array";
                return res;
            }

            // Keep-out border; collapses on tiny (or degenerate) worlds so the clamp range never inverts.
            const float world_x = (std::isfinite(hf.world_size_x) && hf.world_size_x > 0.0f) ? hf.world_size_x : 1.0f;
            const float world_z = (std::isfinite(hf.world_size_z) && hf.world_size_z > 0.0f) ? hf.world_size_z : 1.0f;
            const float lo_x = std::min(8.0f, 0.5f * world_x), hi_x = world_x - lo_x;
            const float lo_z = std::min(8.0f, 0.5f * world_z), hi_z = world_z - lo_z;

            constexpr std::size_t kMaxControlPoints = 4096;
            std::vector<Vec3f> ctrl;
            for (const auto& jp : jpts) {
                if (!jp.is_object()) continue;
                if (ctrl.size() >= kMaxControlPoints) break;
                // json_f32 never throws: a missing or non-numeric coordinate reads as 0 (then clamps to the border).
                const float x = std::clamp(json_f32(jp, "x", 0.0f), lo_x, hi_x);
                const float z = std::clamp(json_f32(jp, "z", 0.0f), lo_z, hi_z);
                ctrl.push_back({x, sample_hf_bilinear(hf, *hcol, x, z), z});
            }

            CurveNetwork net = inputs[0].curves ? *inputs[0].curves : CurveNetwork{};
            DrawnRoadStats stats;
            if (ctrl.size() >= 2) {
                const bool is_elev = param_bool(node, "elevated", false);
                const float clr = param_f32(node, "clearance_m", 10.0, 0.0, 40.0);

                // Catmull-Rom interpolation, one sample at least every 5 m
                std::vector<Vec3f> samples;
                for (std::size_t i = 0; i + 1 < ctrl.size(); ++i) {
                    const Vec3f& p0 = ctrl[i > 0 ? i - 1 : i];
                    const Vec3f& p1 = ctrl[i];
                    const Vec3f& p2 = ctrl[i + 1];
                    const Vec3f& p3 = ctrl[i + 2 < ctrl.size() ? i + 2 : i + 1];
                    const float chord = std::hypot(p2.x - p1.x, p2.z - p1.z);
                    if (chord < 0.01f) continue;
                    const int sub = static_cast<int>(std::clamp(std::ceil(chord / 5.0f), 6.0f, 1024.0f));
                    for (int s = 0; s < sub; ++s) {
                        const float t = static_cast<float>(s) / static_cast<float>(sub);
                        const float t2 = t * t, t3 = t2 * t;
                        auto cr = [&](float a, float b, float c, float d) {
                            return 0.5f * ((2.0f * b) + (-a + c) * t + (2.0f * a - 5.0f * b + 4.0f * c - d) * t2 +
                                           (-a + 3.0f * b - 3.0f * c + d) * t3);
                        };
                        const float sx = std::clamp(cr(p0.x, p1.x, p2.x, p3.x), lo_x, hi_x);
                        const float sz = std::clamp(cr(p0.z, p1.z, p2.z, p3.z), lo_z, hi_z);
                        samples.push_back({sx, sample_hf_bilinear(hf, *hcol, sx, sz), sz});
                    }
                }
                samples.push_back(ctrl.back());

                if (samples.size() < 2) {
                    // Every control point is at the same place: nothing to draw yet.
                } else if (road.road_class == RoadClass::River || is_elev) {
                    CurveEdge e;
                    e.id = static_cast<uint32_t>(net.edges.size());
                    e.road_class = road.road_class;
                    e.width = road.width;
                    e.sidewalk_width = road.sidewalk;
                    e.lanes = road.lanes;
                    e.speed_limit_kmh = road.speed_limit_kmh;
                    if (road.road_class == RoadClass::River) {
                        // Rivers are not part of the street graph.
                        e.start_node = UINT32_MAX;
                        e.end_node = UINT32_MAX;
                    } else {
                        for (Vec3f& p : samples) p.y += clr;
                        e.is_elevated = true;
                        e.deck_clearance_m = clr;
                        e.start_node = static_cast<uint32_t>(net.nodes.size());
                        e.end_node = e.start_node + 1u;
                        net.nodes.push_back({e.start_node, samples.front(), {e.id}});
                        net.nodes.push_back({e.end_node, samples.back(), {e.id}});
                    }
                    e.samples = std::move(samples);
                    net.edges.push_back(std::move(e));
                    ++stats.edges;
                } else {
                    const auto water = optional_layer(hf, "water_mask", ctx, &res.pcie_download_bytes);
                    const auto depth = optional_layer(hf, "water_depth", ctx, &res.pcie_download_bytes);
                    connect_drawn_road(net, road, samples, hf, *hcol, water.get(), depth.get(),
                                       param_bool(node, "connect", true), param_f32(node, "snap_m", 12.0, 0.0, 100.0), stats);
                }
                net.junctions.clear();
            }

            res.output = inputs[0];
            res.output.curves = std::make_shared<CurveNetwork>(std::move(net));
            res.output.metadata["drawn_spline_points"] = std::to_string(ctrl.size());
            res.output.metadata["drawn_spline_edges"] = std::to_string(stats.edges);
            res.output.metadata["drawn_spline_bridges"] = std::to_string(stats.bridges);
            res.output.metadata["drawn_spline_junctions"] = std::to_string(stats.junctions);
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
