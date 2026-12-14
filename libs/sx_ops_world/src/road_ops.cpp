#include "sx/ops/world_ops.hpp"

#include <nlohmann/json.hpp>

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
                const float wm = sample_hf_bilinear(hf, *water_mask, edge.samples[i].x, edge.samples[i].z);
                if (wm > max_water) max_water = wm;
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
            FloatColumnPtr water_col = hf.layer("water_mask");

            const std::string pattern = param_str(node, "pattern", "organic_city");
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 2026));
            const float block_size = static_cast<float>(std::clamp(param_f64(node, "block_size", 95.0), 30.0, 300.0));
            const float max_slope = static_cast<float>(std::clamp(param_f64(node, "max_slope_deg", 24.0), 5.0, 60.0));
            const float radius = static_cast<float>(std::clamp(param_f64(node, "city_radius", 420.0), 80.0, hf.world_size_x * 0.48));
            const float bridge_flow = static_cast<float>(param_f64(node, "bridge_flow_threshold", 2.2));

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
                // "organic_city" / "tensor_city" / "grid":
                // Real 2D Tensor-Field advected planar road graph (follows terrain contours, waterfront quais,
                // downtown core grid, arterial ring-road peripherique, and prunes dangling stubs!)
                const bool organic = (pattern != "grid");
                const float base_rot = organic ? (hash_unit_f32(seed, 7u, 1u) * 0.45f - 0.22f) : 0.0f;
                const TensorField2D tensor{hf, *hcol, water_col.get(), hub_x, hub_z, radius, base_rot};

                const int half_cells = std::max(2, static_cast<int>(radius / block_size));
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
            if (inputs[0].curves) {
                for (const auto& prev_e : inputs[0].curves->edges) {
                    if (prev_e.road_class == RoadClass::River) {
                        CurveEdge re = prev_e;
                        re.id = static_cast<uint32_t>(rb.net.edges.size());
                        rb.net.edges.push_back(std::move(re));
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
                if (edge.samples.size() < 2 || edge.road_class == RoadClass::River || edge.is_tunnel) continue;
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

    // 4. roads.generate_highway_and_tunnels (Multi-Level Elevated Viaducts + Interchange Ramps + Rock-Cut Tunnels!)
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
            auto hcol = resolve_heightfield_cpu(hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;

            CurveNetwork net = inputs[0].curves ? *inputs[0].curves : CurveNetwork{};
            const float clearance = static_cast<float>(std::clamp(param_f64(node, "clearance_m", 11.0), 4.0, 35.0));
            const float tunnel_cover = static_cast<float>(std::clamp(param_f64(node, "tunnel_cover_m", 6.5), 2.5, 40.0));
            const float z_ratio = static_cast<float>(std::clamp(param_f64(node, "corridor_z_ratio", 0.30), 0.12, 0.88));
            const bool add_ramps = param_bool(node, "add_interchange_ramps", true);

            const float W = hf.world_size_x;
            const float D = hf.world_size_z;
            const float margin = 28.0f;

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

            // Emit contiguous highway runs cleanly split at viaduct/tunnel portal transitions
            uint32_t prev_nid = add_hw_node(raw_pts.front());
            int seg_start = 0;
            for (int i = 1; i < N; ++i) {
                const bool is_last = (i == N - 1);
                if (is_last || mode[static_cast<std::size_t>(i)] != mode[static_cast<std::size_t>(seg_start)]) {
                    const int seg_end = is_last ? i : i;
                    const uint32_t end_nid = add_hw_node(raw_pts[static_cast<std::size_t>(seg_end)]);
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

            // Build full bidirectional multi-level interchange ramps (outer diamond off-ramp + curved cloverleaf/trumpet loop on-ramp!)
            if (add_ramps && !net.nodes.empty()) {
                const int tap_indices[2] = {N / 3, (2 * N) / 3};
                for (int r_i = 0; r_i < 2; ++r_i) {
                    const int idx = tap_indices[r_i];
                    if (mode[static_cast<std::size_t>(idx)] == 2u) continue; // Don't branch a ramp inside solid rock!
                    const Vec3f& tap = raw_pts[static_cast<std::size_t>(idx)];
                    const Vec3f& tap_next = raw_pts[static_cast<std::size_t>(std::min(N - 1, idx + 1))];
                    float tx = tap_next.x - tap.x, tz = tap_next.z - tap.z;
                    const float tl = std::max(1e-4f, std::sqrt(tx * tx + tz * tz));
                    tx /= tl; tz /= tl;
                    const float nx = -tz, nz = tx;

                    // Pick nearest surface street node 45..165m away from the viaduct tap
                    uint32_t best_surf = UINT32_MAX;
                    float best_d = 1e9f;
                    const std::size_t orig_nodes = inputs[0].curves ? inputs[0].curves->nodes.size() : 0u;
                    for (std::size_t ni = 0; ni < orig_nodes; ++ni) {
                        const Vec3f& np = net.nodes[ni].position;
                        const float dx = np.x - tap.x, dz = np.z - tap.z;
                        const float d = std::sqrt(dx * dx + dz * dz);
                        if (d >= 45.0f && d <= 165.0f && d < best_d) {
                            best_d = d;
                            best_surf = static_cast<uint32_t>(ni);
                        }
                    }
                    if (best_surf == UINT32_MAX) continue;

                    const Vec3f& dst = net.nodes[best_surf].position;
                    const float side_sign = ((dst.x - tap.x) * nx + (dst.z - tap.z) * nz >= 0.0f) ? 1.0f : -1.0f;

                    // Emit twin bidirectional ramps: [0] forward diamond off-ramp + [1] sweeping cloverleaf/trumpet loop on-ramp!
                    for (int dir = 0; dir < 2; ++dir) {
                        const float dsign = (dir == 0) ? 1.0f : -1.0f;
                        const int t_idx = std::clamp(idx + (dir == 0 ? 0 : -2), 1, N - 2);
                        const Vec3f& rtap = raw_pts[static_cast<std::size_t>(t_idx)];
                        const uint32_t tap_nid = add_hw_node(rtap);

                        const Vec3f p1{
                            rtap.x + tx * (36.0f * dsign) + nx * (dir == 1 ? 26.0f * side_sign : 8.0f * side_sign),
                            rtap.y - 1.4f,
                            rtap.z + tz * (36.0f * dsign) + nz * (dir == 1 ? 26.0f * side_sign : 8.0f * side_sign),
                        };
                        const Vec3f p2{
                            (rtap.x + dst.x) * 0.5f + nx * ((dir == 1 ? 38.0f : 16.0f) * side_sign) - tx * (18.0f * dsign),
                            (rtap.y + dst.y) * 0.5f,
                            (rtap.z + dst.z) * 0.5f + nz * ((dir == 1 ? 38.0f : 16.0f) * side_sign) - tz * (18.0f * dsign),
                        };

                        CurveEdge ramp;
                        ramp.id = static_cast<uint32_t>(net.edges.size());
                        ramp.start_node = tap_nid;
                        ramp.end_node = best_surf;
                        ramp.road_class = RoadClass::Highway;
                        ramp.width = 6.4f;
                        ramp.sidewalk_width = 0.7f;
                        ramp.lanes = 2;
                        ramp.speed_limit_kmh = 65.0f;
                        ramp.is_elevated = true;
                        ramp.deck_clearance_m = std::max(2.0f, rtap.y - ground_y[static_cast<std::size_t>(t_idx)]);
                        for (int k = 0; k <= 18; ++k) {
                            const float t = static_cast<float>(k) / 18.0f;
                            const float u = 1.0f - t;
                            const float rx = u * u * u * rtap.x + 3.0f * u * u * t * p1.x + 3.0f * u * t * t * p2.x + t * t * t * dst.x;
                            const float rz = u * u * u * rtap.z + 3.0f * u * u * t * p1.z + 3.0f * u * t * t * p2.z + t * t * t * dst.z;
                            const float g_y = sample_hf_bilinear(hf, *hcol, rx, rz);
                            const float smooth_t = t * t * (3.0f - 2.0f * t);
                            const float ry = std::max(g_y + 0.15f, rtap.y * (1.0f - smooth_t) + dst.y * smooth_t);
                            ramp.samples.push_back({rx, ry, rz});
                        }
                        net.nodes[tap_nid].incident_edges.push_back(ramp.id);
                        net.nodes[best_surf].incident_edges.push_back(ramp.id);
                        net.edges.push_back(std::move(ramp));
                        ++ramp_edges;
                    }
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

    // 5. roads.generate_rail_and_quays (High-Radius R>=120m Railway/Tramway + Station Hub + Waterfront Stone Quays!)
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
            auto hcol = resolve_heightfield_cpu(hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;
            FloatColumnPtr water_col = hf.layer("water_mask");

            CurveNetwork net = inputs[0].curves ? *inputs[0].curves : CurveNetwork{};
            const float z_ratio = static_cast<float>(std::clamp(param_f64(node, "corridor_z_ratio", 0.72), 0.15, 0.88));
            const float amp = static_cast<float>(std::clamp(param_f64(node, "curve_amplitude_m", 68.0), 10.0, 150.0));
            const float W = hf.world_size_x, D = hf.world_size_z;
            const float margin = 24.0f;

            // Gentle large-radius (R >= 120m) double-track railway alignment sweeping through the southern valley
            const int N = 52;
            std::vector<Vec3f> pts(static_cast<std::size_t>(N));
            std::vector<float> gy(static_cast<std::size_t>(N));
            for (int i = 0; i < N; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(N - 1);
                const float wx = margin + t * (W - 2.0f * margin);
                const float wz = std::clamp(D * z_ratio + std::sin(t * kPi * 1.4f - 0.5f) * amp, margin, D - margin);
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
            int best_st = N / 2;
            float best_score = 1e9f;
            for (int i = N / 4; i <= (3 * N) / 4; ++i) {
                if (mode[static_cast<std::size_t>(i)] != 0u) continue;
                const float dx = pts[static_cast<std::size_t>(i)].x - W * 0.5f;
                const float sl = sample_slope_deg(hf, *hcol, pts[static_cast<std::size_t>(i)].x, pts[static_cast<std::size_t>(i)].z);
                const float sc = std::abs(dx) * 0.2f + sl * 6.0f;
                if (sc < best_score) { best_score = sc; best_st = i; }
            }
            const Vec3f st_p = pts[static_cast<std::size_t>(best_st)];
            const Vec3f st_n = pts[static_cast<std::size_t>(std::min(N - 1, best_st + 1))];
            const float st_yaw = std::atan2(st_n.x - st_p.x, st_n.z - st_p.z);

            res.output = inputs[0];
            res.output.curves = std::make_shared<CurveNetwork>(std::move(net));
            res.output.metadata["rail_edges"] = std::to_string(rail_edges);
            res.output.metadata["rail_station_x"] = std::to_string(st_p.x);
            res.output.metadata["rail_station_z"] = std::to_string(st_p.z);
            res.output.metadata["rail_station_yaw"] = std::to_string(st_yaw);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 6. edit.draw_road_spline (Interactive Studio / MCP Catmull-Rom Road, Rail or River Spline Tool!)
    reg.register_op({
        "edit.draw_road_spline",
        "Edit",
        "Appends a smooth Catmull-Rom road, highway, rail, or river spline from interactive world-space JSON control points into the CurveNetwork.",
        1,
        1,
        {
            {"points_json", "Control Points JSON", "JSON array of {x, z} world control points", std::string("[]")},
            {"road_class", "Road Class", "Avenue, Highway, Street, Rail, or River", std::string("Avenue")},
            {"elevated", "Elevated Viaduct", "Lift spline above terrain on concrete piers", false},
            {"clearance_m", "Clearance (m)", "Deck height above terrain when elevated", 10.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "edit.draw_road_spline requires a Heightfield on input 0";
                return res;
            }
            const auto& hf = *inputs[0].heightfield;
            auto hcol = resolve_heightfield_cpu(hf, "height", ctx, &res.pcie_download_bytes, &res.error);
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

            std::vector<Vec3f> ctrl;
            for (const auto& jp : jpts) {
                if (!jp.is_object()) continue;
                const float x = std::clamp(jp.value("x", 0.0f), 8.0f, hf.world_size_x - 8.0f);
                const float z = std::clamp(jp.value("z", 0.0f), 8.0f, hf.world_size_z - 8.0f);
                ctrl.push_back({x, sample_hf_bilinear(hf, *hcol, x, z), z});
            }

            CurveNetwork net = inputs[0].curves ? *inputs[0].curves : CurveNetwork{};
            if (ctrl.size() >= 2) {
                const std::string rc_str = param_str(node, "road_class", "Avenue");
                const bool is_elev = param_bool(node, "elevated", false);
                const float clr = static_cast<float>(std::clamp(param_f64(node, "clearance_m", 10.0), 0.0, 40.0));

                RoadClass rc = RoadClass::Avenue;
                if (rc_str == "Highway") rc = RoadClass::Highway;
                else if (rc_str == "Street") rc = RoadClass::Street;
                else if (rc_str == "Rail") rc = RoadClass::Rail;
                else if (rc_str == "River") rc = RoadClass::River;

                // Subdivide with smooth Catmull-Rom interpolation
                std::vector<Vec3f> samples;
                const int sub = 6;
                for (std::size_t i = 0; i + 1 < ctrl.size(); ++i) {
                    const Vec3f& p0 = ctrl[i > 0 ? i - 1 : i];
                    const Vec3f& p1 = ctrl[i];
                    const Vec3f& p2 = ctrl[i + 1];
                    const Vec3f& p3 = ctrl[i + 2 < ctrl.size() ? i + 2 : i + 1];
                    for (int s = 0; s < sub; ++s) {
                        const float t = static_cast<float>(s) / static_cast<float>(sub);
                        const float t2 = t * t, t3 = t2 * t;
                        auto cr = [&](float a, float b, float c, float d) {
                            return 0.5f * ((2.0f * b) + (-a + c) * t + (2.0f * a - 5.0f * b + 4.0f * c - d) * t2 +
                                           (-a + 3.0f * b - 3.0f * c + d) * t3);
                        };
                        const float sx = std::clamp(cr(p0.x, p1.x, p2.x, p3.x), 8.0f, hf.world_size_x - 8.0f);
                        const float sz = std::clamp(cr(p0.z, p1.z, p2.z, p3.z), 8.0f, hf.world_size_z - 8.0f);
                        const float sy = sample_hf_bilinear(hf, *hcol, sx, sz) + (is_elev ? clr : 0.0f);
                        samples.push_back({sx, sy, sz});
                    }
                }
                Vec3f last = ctrl.back();
                if (is_elev) last.y += clr;
                samples.push_back(last);

                const uint32_t n0 = static_cast<uint32_t>(net.nodes.size());
                net.nodes.push_back({n0, samples.front(), {}});
                const uint32_t n1 = static_cast<uint32_t>(net.nodes.size());
                net.nodes.push_back({n1, samples.back(), {}});

                CurveEdge e;
                e.id = static_cast<uint32_t>(net.edges.size());
                e.start_node = n0;
                e.end_node = n1;
                e.road_class = rc;
                e.width = (rc == RoadClass::Highway) ? 14.0f : ((rc == RoadClass::Rail) ? 5.4f : 10.5f);
                e.sidewalk_width = (rc == RoadClass::Rail || rc == RoadClass::River) ? 0.0f : 2.2f;
                e.lanes = (rc == RoadClass::Highway) ? 4u : 2u;
                e.is_elevated = is_elev;
                e.deck_clearance_m = is_elev ? clr : 0.0f;
                e.samples = std::move(samples);
                net.nodes[n0].incident_edges.push_back(e.id);
                net.nodes[n1].incident_edges.push_back(e.id);
                net.edges.push_back(std::move(e));
            }

            res.output = inputs[0];
            res.output.curves = std::make_shared<CurveNetwork>(std::move(net));
            res.output.metadata["drawn_spline_points"] = std::to_string(ctrl.size());
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
