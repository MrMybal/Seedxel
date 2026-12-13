#include "sx/ops/world_ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace sx::ops {

namespace {

constexpr float kPi = 3.14159265358979323846f;

float sample_hf_bilinear(const Heightfield& hf, const std::vector<float>& data, float wx, float wz) {
    const float u = std::clamp(wx / std::max(1e-4f, hf.world_size_x), 0.0f, 1.0f);
    const float v = std::clamp(wz / std::max(1e-4f, hf.world_size_z), 0.0f, 1.0f);
    const float fx = u * static_cast<float>(hf.width - 1u);
    const float fy = v * static_cast<float>(hf.height - 1u);
    const uint32_t x0 = static_cast<uint32_t>(fx);
    const uint32_t y0 = static_cast<uint32_t>(fy);
    const uint32_t x1 = std::min(x0 + 1u, hf.width - 1u);
    const uint32_t y1 = std::min(y0 + 1u, hf.height - 1u);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    const float h00 = data[static_cast<std::size_t>(y0) * hf.width + x0];
    const float h10 = data[static_cast<std::size_t>(y0) * hf.width + x1];
    const float h01 = data[static_cast<std::size_t>(y1) * hf.width + x0];
    const float h11 = data[static_cast<std::size_t>(y1) * hf.width + x1];
    const float a = h00 + (h10 - h00) * tx;
    const float b = h01 + (h11 - h01) * tx;
    return a + (b - a) * ty;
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

float quintic_smoothstep(float edge0, float edge1, float x) {
    const float t = std::clamp((x - edge0) / std::max(1e-5f, edge1 - edge0), 0.0f, 1.0f);
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

struct RoadBuilder {
    CurveNetwork net;
    float snap_radius = 18.0f;
    const Heightfield& hf;
    const std::vector<float>& heights;

    uint32_t find_or_add_node(float x, float z) {
        const float r2 = snap_radius * snap_radius;
        for (const auto& n : net.nodes) {
            const float dx = n.position.x - x;
            const float dz = n.position.z - z;
            if (dx * dx + dz * dz <= r2) {
                return n.id;
            }
        }
        CurveNode node;
        node.id = static_cast<uint32_t>(net.nodes.size());
        node.position = {x, sample_hf_bilinear(hf, heights, x, z), z};
        net.nodes.push_back(node);
        return node.id;
    }

    bool has_edge_between(uint32_t a, uint32_t b) const {
        for (const auto& e : net.edges) {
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
                  float bridge_flow_thresh) {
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

        // Smooth elevation along the road deck and detect bridges over deep high-flow ravines.
        const float y0 = edge.samples.front().y;
        const float y1 = edge.samples.back().y;
        float max_flow = 0.0f;
        float max_dip = 0.0f;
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
            edge.samples[i].y = ground_y * 0.65f + linear_y * 0.35f;
        }

        if (max_dip > 5.5f || (flow_data && max_flow > bridge_flow_thresh && max_dip > 2.0f)) {
            edge.is_bridge = true;
            // Level bridge deck smoothly between abutments
            for (std::size_t i = 0; i < edge.samples.size(); ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(edge.samples.size() - 1);
                const float arch = std::sin(t * kPi) * 1.5f;
                edge.samples[i].y = (y0 + (y1 - y0) * t) + arch;
            }
        }

        net.nodes[a].incident_edges.push_back(edge.id);
        net.nodes[b].incident_edges.push_back(edge.id);
        net.edges.push_back(std::move(edge));
    }
};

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
            {"pattern", "Pattern", "Layout style: organic_city, grid, or radial", std::string("organic_city")},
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
            auto hcol = resolve_heightfield_cpu(hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;

            FloatColumnPtr flow_col;
            if (hf.hybrid_layer("flow")) {
                flow_col = resolve_heightfield_cpu(hf, "flow", ctx, &res.pcie_download_bytes);
            }

            const std::string pattern = param_str(node, "pattern", "organic_city");
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 2026));
            const float block_size = static_cast<float>(std::clamp(param_f64(node, "block_size", 95.0), 30.0, 300.0));
            const float max_slope = static_cast<float>(std::clamp(param_f64(node, "max_slope_deg", 24.0), 5.0, 60.0));
            const float radius = static_cast<float>(std::clamp(param_f64(node, "city_radius", 420.0), 80.0, hf.world_size_x * 0.48));
            const float bridge_flow = static_cast<float>(param_f64(node, "bridge_flow_threshold", 2.2));

            // Locate lowest-slope buildable hub near terrain center.
            float hub_x = hf.world_size_x * 0.5f;
            float hub_z = hf.world_size_z * 0.5f;
            float best_slope = std::numeric_limits<float>::infinity();
            for (int gy = -3; gy <= 3; ++gy) {
                for (int gx = -3; gx <= 3; ++gx) {
                    const float cx = hf.world_size_x * (0.5f + static_cast<float>(gx) * 0.06f);
                    const float cz = hf.world_size_z * (0.5f + static_cast<float>(gy) * 0.06f);
                    const float sl = sample_slope_deg(hf, *hcol, cx, cz);
                    if (sl < best_slope) {
                        best_slope = sl;
                        hub_x = cx;
                        hub_z = cz;
                    }
                }
            }

            RoadBuilder rb{{}, block_size * 0.28f, hf, *hcol};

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
                rb.add_edge(start_id, end_id, rclass, pts, flow_col.get(), bridge_flow);
                return end_id;
            };

            const uint32_t hub_id = rb.find_or_add_node(hub_x, hub_z);

            if (pattern == "radial") {
                const int spokes = 6;
                const int rings = std::max(2, static_cast<int>(radius / block_size));
                std::vector<std::vector<uint32_t>> ring_nodes(static_cast<std::size_t>(rings));

                for (int sp = 0; sp < spokes; ++sp) {
                    const float base_ang = (static_cast<float>(sp) / static_cast<float>(spokes)) * (2.0f * kPi);
                    uint32_t prev = hub_id;
                    for (int r = 0; r < rings; ++r) {
                        const float jitter = (hash_unit_f32(seed, static_cast<uint32_t>(sp * 31 + r), 1u) - 0.5f) * 0.12f;
                        const uint32_t nxt = trace_segment(prev, base_ang + jitter, block_size,
                                                           (sp % 2 == 0) ? RoadClass::Avenue : RoadClass::Street, true);
                        ring_nodes[static_cast<std::size_t>(r)].push_back(nxt);
                        prev = nxt;
                    }
                }
                for (int r = 0; r < rings; ++r) {
                    const auto& rn = ring_nodes[static_cast<std::size_t>(r)];
                    for (std::size_t i = 0; i < rn.size(); ++i) {
                        const uint32_t a = rn[i];
                        const uint32_t b = rn[(i + 1) % rn.size()];
                        const Vec3f pa = rb.net.nodes[a].position;
                        const Vec3f pb = rb.net.nodes[b].position;
                        std::vector<Vec3f> seg;
                        for (int k = 0; k <= 5; ++k) {
                            const float t = static_cast<float>(k) / 5.0f;
                            const float x = pa.x + (pb.x - pa.x) * t;
                            const float z = pa.z + (pb.z - pa.z) * t;
                            seg.push_back({x, sample_hf_bilinear(hf, *hcol, x, z), z});
                        }
                        rb.add_edge(a, b, r == 0 ? RoadClass::Avenue : RoadClass::Street, seg, flow_col.get(), bridge_flow);
                    }
                }
            } else {
                // "organic_city" or "grid": terrain-following grid of avenues & local streets!
                const bool organic = (pattern != "grid");
                const int half_cells = std::max(2, static_cast<int>(radius / block_size));
                const int grid_n = half_cells * 2 + 1;
                std::vector<uint32_t> grid_ids(static_cast<std::size_t>(grid_n) * grid_n, UINT32_MAX);
                auto at_grid = [&](int gx, int gz) -> uint32_t& {
                    return grid_ids[static_cast<std::size_t>(gz + half_cells) * grid_n + static_cast<std::size_t>(gx + half_cells)];
                };

                const float base_rot = organic ? (hash_unit_f32(seed, 7u, 1u) * 0.45f - 0.22f) : 0.0f;
                const float cr = std::cos(base_rot);
                const float sr = std::sin(base_rot);

                for (int gz = -half_cells; gz <= half_cells; ++gz) {
                    for (int gx = -half_cells; gx <= half_cells; ++gx) {
                        const float lx = static_cast<float>(gx) * block_size;
                        const float lz = static_cast<float>(gz) * block_size;
                        const float dist = std::sqrt(lx * lx + lz * lz);
                        if (dist > radius * 1.12f) continue;

                        const uint32_t hidx = static_cast<uint32_t>((gz + 100) * 1000 + (gx + 100));
                        const float jx = organic ? (hash_unit_f32(seed, hidx, 2u) - 0.5f) * block_size * 0.28f : 0.0f;
                        const float jz = organic ? (hash_unit_f32(seed, hidx, 3u) - 0.5f) * block_size * 0.28f : 0.0f;

                        const float rx = (lx + jx) * cr - (lz + jz) * sr + hub_x;
                        const float rz = (lx + jx) * sr + (lz + jz) * cr + hub_z;
                        if (!in_bounds(rx, rz)) continue;

                        const bool is_backbone = (gx == 0 || gz == 0);
                        const float sl = sample_slope_deg(hf, *hcol, rx, rz);
                        if (!is_backbone && sl > max_slope * 1.25f) continue;

                        at_grid(gx, gz) = rb.find_or_add_node(rx, rz);
                    }
                }

                auto connect_grid = [&](int x0, int z0, int x1, int z1) {
                    const uint32_t a = at_grid(x0, z0);
                    const uint32_t b = at_grid(x1, z1);
                    if (a == UINT32_MAX || b == UINT32_MAX || a == b) return;

                    const Vec3f pa = rb.net.nodes[a].position;
                    const Vec3f pb = rb.net.nodes[b].position;
                    const bool is_hw = (x0 == 0 && x1 == 0);
                    const bool is_av = (z0 == 0 && z1 == 0) || (std::abs(x0) == 2 && x0 == x1) || (std::abs(z0) == 2 && z0 == z1);
                    const RoadClass rc = is_hw ? RoadClass::Highway : (is_av ? RoadClass::Avenue : RoadClass::Street);

                    std::vector<Vec3f> pts;
                    const int subs = 6;
                    float mid_slope = 0.0f;
                    for (int k = 0; k <= subs; ++k) {
                        const float t = static_cast<float>(k) / static_cast<float>(subs);
                        float x = pa.x + (pb.x - pa.x) * t;
                        float z = pa.z + (pb.z - pa.z) * t;
                        if (organic && k > 0 && k < subs) {
                            // Subtle curve offset orthogonal to segment
                            const float dx = pb.x - pa.x;
                            const float dz = pb.z - pa.z;
                            const float bend = std::sin(t * kPi) * (hash_unit_f32(seed, a * 97u + b, 5u) - 0.5f) * 0.12f;
                            x += -dz * bend;
                            z += dx * bend;
                        }
                        if (!in_bounds(x, z)) return;
                        mid_slope = std::max(mid_slope, sample_slope_deg(hf, *hcol, x, z));
                        pts.push_back({x, sample_hf_bilinear(hf, *hcol, x, z), z});
                    }
                    if (!is_hw && !is_av && mid_slope > max_slope * 1.45f) return;
                    rb.add_edge(a, b, rc, pts, flow_col.get(), bridge_flow);
                };

                for (int gz = -half_cells; gz <= half_cells; ++gz) {
                    for (int gx = -half_cells; gx <= half_cells; ++gx) {
                        if (gx + 1 <= half_cells) connect_grid(gx, gz, gx + 1, gz);
                        if (gz + 1 <= half_cells) connect_grid(gx, gz, gx, gz + 1);
                    }
                }
            }

            res.output = inputs[0];
            res.output.curves = std::make_shared<CurveNetwork>(std::move(rb.net));
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 2. roads.grade_terrain
    reg.register_op({
        "roads.grade_terrain",
        "Roads",
        "Automatically cuts/fills the terrain along non-bridge roads and generates 'road_mask' and 'road_dist' layers.",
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
            auto hcol = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;

            const float emb = static_cast<float>(std::max(1.0, param_f64(node, "embankment_width", 14.0)));
            const float strength = static_cast<float>(std::clamp(param_f64(node, "flatten_strength", 1.0), 0.0, 1.0));

            const std::size_t n = static_cast<std::size_t>(in_hf.width) * in_hf.height;
            std::vector<float> graded = *hcol;
            std::vector<float> road_mask(n, 0.0f);
            std::vector<float> road_dist(n, 1e5f);
            std::vector<float> best_weight(n, 0.0f);
            std::vector<float> target_h(n, 0.0f);

            const float cell_x = in_hf.cell_size_x();
            const float cell_z = in_hf.cell_size_z();

            for (const auto& edge : net.edges) {
                if (edge.samples.size() < 2) continue;
                const float half_road = edge.total_width() * 0.5f;
                const float max_r = half_road + emb;

                for (std::size_t s = 1; s < edge.samples.size(); ++s) {
                    const Vec3f& a = edge.samples[s - 1];
                    const Vec3f& b = edge.samples[s];

                    const float min_x = std::min(a.x, b.x) - max_r;
                    const float max_x = std::max(a.x, b.x) + max_r;
                    const float min_z = std::min(a.z, b.z) - max_r;
                    const float max_z = std::max(a.z, b.z) + max_r;

                    const int32_t gx0 = std::max(0, static_cast<int32_t>(std::floor(min_x / cell_x)));
                    const int32_t gx1 = std::min(static_cast<int32_t>(in_hf.width) - 1, static_cast<int32_t>(std::ceil(max_x / cell_x)));
                    const int32_t gz0 = std::max(0, static_cast<int32_t>(std::floor(min_z / cell_z)));
                    const int32_t gz1 = std::min(static_cast<int32_t>(in_hf.height) - 1, static_cast<int32_t>(std::ceil(max_z / cell_z)));

                    for (int32_t gz = gz0; gz <= gz1; ++gz) {
                        const float wz = static_cast<float>(gz) * cell_z;
                        for (int32_t gx = gx0; gx <= gx1; ++gx) {
                            const float wx = static_cast<float>(gx) * cell_x;
                            float t = 0.0f;
                            const float d = dist_point_to_segment_2d(wx, wz, a.x, a.z, b.x, b.z, t);
                            const std::size_t idx = static_cast<std::size_t>(gz) * in_hf.width + static_cast<std::size_t>(gx);

                            const float edge_dist = std::max(0.0f, d - half_road);
                            if (edge_dist < road_dist[idx]) {
                                road_dist[idx] = edge_dist;
                            }
                            if (d <= half_road) {
                                road_mask[idx] = 1.0f;
                            } else if (d < half_road + 2.0f) {
                                road_mask[idx] = std::max(road_mask[idx], 1.0f - (d - half_road) * 0.5f);
                            }

                            if (!edge.is_bridge && d <= max_r) {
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
            }

            for (std::size_t i = 0; i < n; ++i) {
                const float w = best_weight[i] * strength;
                if (w > 0.0f) {
                    graded[i] = graded[i] + (target_h[i] - graded[i]) * w;
                }
            }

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

    // 3. roads.to_mesh
    reg.register_op({
        "roads.to_mesh",
        "Roads",
        "Extrudes ribbon road geometry (carriageway + sidewalks + UVs) from CurveNetwork into PolyMesh for MeshShade/Unreal.",
        1,
        1,
        {
            {"deck_offset_m", "Deck Offset (m)", "Vertical offset above terrain to avoid z-fighting", 0.15},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].curves || inputs[0].curves->empty()) {
                res.error = "roads.to_mesh requires a CurveNetwork on input 0";
                return res;
            }

            const float y_off = static_cast<float>(param_f64(node, "deck_offset_m", 0.15));
            auto positions = std::make_shared<std::vector<Vec3f>>();
            auto normals = std::make_shared<std::vector<Vec3f>>();
            auto uvs = std::make_shared<std::vector<Vec2f>>();
            auto indices = std::make_shared<std::vector<uint32_t>>();

            for (const auto& edge : inputs[0].curves->edges) {
                if (edge.samples.size() < 2) continue;
                const float half_w = edge.total_width() * 0.5f;
                const uint32_t base_v = static_cast<uint32_t>(positions->size());
                float accum_v = 0.0f;

                for (std::size_t i = 0; i < edge.samples.size(); ++i) {
                    const Vec3f& cur = edge.samples[i];
                    Vec3f tangent{};
                    if (i == 0) tangent = edge.samples[1] - cur;
                    else if (i + 1 == edge.samples.size()) tangent = cur - edge.samples[i - 1];
                    else tangent = edge.samples[i + 1] - edge.samples[i - 1];

                    if (i > 0) {
                        const Vec3f d = cur - edge.samples[i - 1];
                        accum_v += std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
                    }

                    const float len2d = std::sqrt(tangent.x * tangent.x + tangent.z * tangent.z);
                    const float rx = (len2d > 1e-5f) ? (-tangent.z / len2d) : 1.0f;
                    const float rz = (len2d > 1e-5f) ? (tangent.x / len2d) : 0.0f;

                    const Vec3f pL{cur.x - rx * half_w, cur.y + y_off, cur.z - rz * half_w};
                    const Vec3f pR{cur.x + rx * half_w, cur.y + y_off, cur.z + rz * half_w};
                    positions->push_back(pL);
                    positions->push_back(pR);
                    normals->push_back({0.0f, 1.0f, 0.0f});
                    normals->push_back({0.0f, 1.0f, 0.0f});
                    uvs->push_back({0.0f, accum_v / std::max(1.0f, edge.total_width())});
                    uvs->push_back({1.0f, accum_v / std::max(1.0f, edge.total_width())});

                    if (i > 0) {
                        const uint32_t r0 = base_v + static_cast<uint32_t>((i - 1) * 2);
                        const uint32_t r1 = base_v + static_cast<uint32_t>(i * 2);
                        indices->push_back(r0);
                        indices->push_back(r1);
                        indices->push_back(r0 + 1);
                        indices->push_back(r0 + 1);
                        indices->push_back(r1);
                        indices->push_back(r1 + 1);
                    }
                }
            }

            auto mesh = std::make_shared<PolyMesh>();
            mesh->positions = positions;
            mesh->normals = normals;
            mesh->uvs = uvs;
            mesh->indices = indices;
            mesh->material_name = "SeedxelRoads";
            mesh->residency = BufferResidency::CpuOnly;

            res.output = inputs[0];
            res.output.mesh = std::move(mesh);
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
