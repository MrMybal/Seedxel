#include "city_layout.hpp"

#include "sx/core/hash.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <utility>

namespace sx::ops {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kMinBlockAreaM2 = 750.0f;

// Separating axis among the edge normals of a (exact for convex polygons).
bool has_separating_axis_xz(const std::vector<Vec3f>& a, const std::vector<Vec3f>& b, float margin) {
    const std::size_t n = a.size();
    for (std::size_t i = 0; i < n; ++i) {
        const float ex = a[(i + 1) % n].x - a[i].x, ez = a[(i + 1) % n].z - a[i].z;
        const float el = std::sqrt(ex * ex + ez * ez);
        if (el < 1e-5f) continue;
        const float nx = ez / el, nz = -ex / el;
        float min_a = std::numeric_limits<float>::max(), max_a = std::numeric_limits<float>::lowest();
        float min_b = min_a, max_b = max_a;
        for (const auto& p : a) {
            const float d = p.x * nx + p.z * nz;
            min_a = std::min(min_a, d);
            max_a = std::max(max_a, d);
        }
        for (const auto& p : b) {
            const float d = p.x * nx + p.z * nz;
            min_b = std::min(min_b, d);
            max_b = std::max(max_b, d);
        }
        if (max_a + margin < min_b || max_b + margin < min_a) return true;
    }
    return false;
}

bool cut_block(const BlockPlan& in, float half_width, BlockPlan& left, BlockPlan& right, Vec3f& cut_a, Vec3f& cut_b) {
    const auto& poly = in.block.polygon;
    const std::size_t n = poly.size();
    // Long axis of the smallest rectangle around the block that is aligned with one of its edges
    float ux = 1.0f, uz = 0.0f, best = std::numeric_limits<float>::max();
    for (std::size_t i = 0; i < n; ++i) {
        const float ex = poly[(i + 1) % n].x - poly[i].x, ez = poly[(i + 1) % n].z - poly[i].z;
        const float el = std::sqrt(ex * ex + ez * ez);
        if (el < 5.0f) continue;
        float lo_u = 1e9f, hi_u = -1e9f, lo_v = 1e9f, hi_v = -1e9f;
        for (const auto& p : poly) {
            const float u = (p.x * ex + p.z * ez) / el, v = (-p.x * ez + p.z * ex) / el;
            lo_u = std::min(lo_u, u); hi_u = std::max(hi_u, u);
            lo_v = std::min(lo_v, v); hi_v = std::max(hi_v, v);
        }
        if ((hi_u - lo_u) * (hi_v - lo_v) < best) {
            best = (hi_u - lo_u) * (hi_v - lo_v);
            const bool along = hi_u - lo_u >= hi_v - lo_v;
            ux = along ? ex / el : -ez / el;
            uz = along ? ez / el : ex / el;
        }
    }
    for (int axis = 0; axis < 2; ++axis) {
        if (axis == 1) { const float t = ux; ux = -uz; uz = t; }
        float lo = 1e9f, hi = -1e9f;
        for (const auto& p : poly) {
            lo = std::min(lo, p.x * ux + p.z * uz);
            hi = std::max(hi, p.x * ux + p.z * uz);
        }
        for (const float f : {0.5f, 0.45f, 0.55f, 0.4f, 0.6f, 0.35f, 0.65f, 0.3f, 0.7f}) {
            const float at = lo + (hi - lo) * f;
            bool near_corner = false;
            int crossings = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const float d0 = poly[i].x * ux + poly[i].z * uz - at;
                const float d1 = poly[(i + 1) % n].x * ux + poly[(i + 1) % n].z * uz - at;
                near_corner = near_corner || std::abs(d0) < 6.0f;
                if ((d0 < 0.0f) != (d1 < 0.0f)) ++crossings;
            }
            if (near_corner || crossings != 2) continue;
            BlockPlan side[2];
            Vec3f ends[2];
            int found = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const Vec3f& p = poly[i];
                const Vec3f& q = poly[(i + 1) % n];
                const float d0 = p.x * ux + p.z * uz - at, d1 = q.x * ux + q.z * uz - at;
                const int s = d0 < 0.0f ? 0 : 1;
                side[s].block.polygon.push_back(p);
                side[s].clearance.push_back(in.clearance[i]);
                side[s].is_alley.push_back(in.is_alley[i]);
                if ((d0 < 0.0f) == (d1 < 0.0f)) continue;
                const Vec3f x = p + (q - p) * (d0 / (d0 - d1));
                ends[found++ & 1] = x;
                // The polygon leaves side s along the cut and comes back on the other side at the same point.
                side[s].block.polygon.push_back(x);
                side[s].clearance.push_back(half_width);
                side[s].is_alley.push_back(1u);
                side[1 - s].block.polygon.push_back(x);
                side[1 - s].clearance.push_back(in.clearance[i]);
                side[1 - s].is_alley.push_back(in.is_alley[i]);
            }
            bool good = true;
            for (auto& s : side) {
                s.block.area_m2 = signed_area_xz(s.block.polygon);
                good = good && s.block.area_m2 > 3000.0f;
            }
            if (!good) continue;
            left = std::move(side[0]);
            right = std::move(side[1]);
            cut_a = ends[0];
            cut_b = ends[1];
            return true;
        }
    }
    return false;
}

} // namespace

std::vector<BlockPlan> extract_city_blocks(const CurveNetwork& net, float max_area_m2, float alley_width_m, std::vector<CityAlley>& alleys) {
    struct HalfEdge {
        uint32_t from = 0;
        uint32_t to = 0;
        float angle = 0.0f;
        bool visited = false;
        uint32_t twin = UINT32_MAX;
    };
    struct RoadRef {
        float half_w = 5.5f;
        std::size_t edge_index = 0;
    };
    std::vector<HalfEdge> hes;
    std::vector<std::vector<uint32_t>> out_edges(net.nodes.size());
    std::map<std::pair<uint32_t, uint32_t>, RoadRef> road_refs;

    for (std::size_t edge_i = 0; edge_i < net.edges.size(); ++edge_i) {
        const auto& e = net.edges[edge_i];
        if (e.road_class == RoadClass::River || e.road_class == RoadClass::Rail || e.is_elevated || e.is_tunnel ||
            e.start_node >= net.nodes.size() || e.end_node >= net.nodes.size() || e.start_node == e.end_node) continue;
        const std::pair<uint32_t, uint32_t> key{std::min(e.start_node, e.end_node), std::max(e.start_node, e.end_node)};
        const float hw = e.total_width() * 0.5f;
        const auto it = road_refs.find(key);
        if (it != road_refs.end()) { // Parallel streets between the same nodes enclose no usable block
            if (hw > it->second.half_w) it->second = RoadRef{hw, edge_i};
            continue;
        }
        road_refs.emplace(key, RoadRef{hw, edge_i});
        const Vec3f& pa = net.nodes[e.start_node].position;
        const Vec3f& pb = net.nodes[e.end_node].position;
        const uint32_t id0 = static_cast<uint32_t>(hes.size());
        hes.push_back({e.start_node, e.end_node, std::atan2(pb.z - pa.z, pb.x - pa.x), false, id0 + 1u});
        hes.push_back({e.end_node, e.start_node, std::atan2(pa.z - pb.z, pa.x - pb.x), false, id0});
        out_edges[e.start_node].push_back(id0);
        out_edges[e.end_node].push_back(id0 + 1u);
    }
    for (auto& list : out_edges) {
        std::sort(list.begin(), list.end(), [&](uint32_t a, uint32_t b) {
            return hes[a].angle != hes[b].angle ? hes[a].angle < hes[b].angle : a < b;
        });
    }

    std::vector<BlockPlan> faces;
    auto add_face = [&](const std::vector<uint32_t>& ring) {
        const std::size_t n = ring.size();
        if (n < 3) return;
        BlockPlan plan;
        for (const uint32_t id : ring) plan.block.polygon.push_back(net.nodes[id].position);
        plan.block.area_m2 = signed_area_xz(plan.block.polygon);
        if (!(plan.block.area_m2 > kMinBlockAreaM2)) return; // Too small, or the unbounded outer face (negative)
        for (std::size_t i = 0; i < n; ++i) {
            const uint32_t na = ring[i], nb = ring[(i + 1) % n];
            const RoadRef& ref = road_refs.at({std::min(na, nb), std::max(na, nb)});
            const Vec3f& pa = net.nodes[na].position;
            const Vec3f& pb = net.nodes[nb].position;
            const float ex = pb.x - pa.x, ez = pb.z - pa.z;
            const float el = std::sqrt(ex * ex + ez * ez);
            float bow_in = 0.0f;
            if (el > 1e-3f) {
                for (const auto& sp : net.edges[ref.edge_index].samples) {
                    const float dev = ((sp.x - pa.x) * -ez + (sp.z - pa.z) * ex) / el;
                    if (std::isfinite(dev)) bow_in = std::max(bow_in, dev);
                }
            }
            plan.clearance.push_back(ref.half_w + bow_in);
            plan.is_alley.push_back(0u);
        }
        faces.push_back(std::move(plan));
    };

    std::vector<int32_t> place_in_ring(net.nodes.size(), -1);
    for (uint32_t start = 0; start < static_cast<uint32_t>(hes.size()); ++start) {
        if (hes[start].visited) continue;
        std::vector<uint32_t> ring;
        uint32_t cur = start;
        do {
            hes[cur].visited = true;
            const uint32_t from = hes[cur].from;
            // Coming back to a node closes a simple ring: a block when it has an area, a dead-end street otherwise.
            if (place_in_ring[from] >= 0) {
                const std::size_t first = static_cast<std::size_t>(place_in_ring[from]);
                add_face(std::vector<uint32_t>(ring.begin() + static_cast<std::ptrdiff_t>(first), ring.end()));
                for (std::size_t k = first; k < ring.size(); ++k) place_in_ring[ring[k]] = -1;
                ring.resize(first);
            }
            place_in_ring[from] = static_cast<int32_t>(ring.size());
            ring.push_back(from);
            const auto& adj = out_edges[hes[cur].to];
            const std::size_t pos = static_cast<std::size_t>(std::find(adj.begin(), adj.end(), hes[cur].twin) - adj.begin());
            cur = adj[(pos + adj.size() - 1u) % adj.size()]; // Next edge clockwise: the smallest face
        } while (cur != start);
        for (const uint32_t id : ring) place_in_ring[id] = -1;
        add_face(ring);
    }

    std::vector<BlockPlan> blocks;
    for (auto& face : faces) {
        std::vector<BlockPlan> todo;
        todo.push_back(std::move(face));
        while (!todo.empty()) {
            BlockPlan plan = std::move(todo.back());
            todo.pop_back();
            BlockPlan a, b;
            CityAlley alley;
            Vec3f p, q;
            if (plan.block.area_m2 > max_area_m2 && cut_block(plan, alley_width_m * 0.5f + 0.4f, a, b, p, q)) {
                alley.id = static_cast<uint32_t>(alleys.size()) + 1u;
                alley.block_id = static_cast<uint32_t>(blocks.size()) + 1u;
                alley.width_m = alley_width_m;
                const float dx = q.x - p.x, dz = q.z - p.z;
                const int steps = std::max(1, static_cast<int>(std::ceil(std::sqrt(dx * dx + dz * dz) / 8.0f)));
                for (int i = 0; i <= steps; ++i) alley.samples.push_back(p + (q - p) * (static_cast<float>(i) / static_cast<float>(steps)));
                alleys.push_back(std::move(alley));
                todo.push_back(std::move(b));
                todo.push_back(std::move(a));
                continue;
            }
            plan.block.id = static_cast<uint32_t>(blocks.size()) + 1u;
            Vec3f sum{0.0f, 0.0f, 0.0f};
            for (const auto& v : plan.block.polygon) sum = sum + v;
            plan.block.centroid = sum * (1.0f / static_cast<float>(plan.block.polygon.size()));
            plan.block.target_elevation = plan.block.centroid.y;
            blocks.push_back(std::move(plan));
        }
    }
    return blocks;
}

std::vector<UrbanDistrict> build_urban_districts(const Vec3f& hub, float radius, uint32_t seed) {
    const float rot = hash_unit_f32(seed, 91u, 1u) * 2.0f * kPi;
    auto at = [&](float ang, float dist) -> Vec3f {
        return {hub.x + std::cos(rot + ang) * dist, hub.y, hub.z + std::sin(rot + ang) * dist};
    };
    std::vector<UrbanDistrict> d = {
        {1, BuildingZone::Downtown, hub, radius * 0.36f, "Downtown CBD", 1.10f, 0.75f, 1885},
        {2, BuildingZone::Historic, at(0.35f, radius * 0.44f), radius * 0.34f, "Old Quarter Haussmann", 1.00f, 0.65f, 1740},
        {3, BuildingZone::Commercial, at(2.15f, radius * 0.48f), radius * 0.36f, "Midtown Commercial", 1.00f, 0.55f, 1890},
        {4, BuildingZone::Park, at(3.65f, radius * 0.38f), radius * 0.24f, "Central Urban Park", 1.00f, 0.60f, 1860},
        {5, BuildingZone::Industrial, at(4.95f, radius * 0.68f), radius * 0.38f, "Industrial Logistics", 1.00f, 0.30f, 1905},
        {6, BuildingZone::Residential, at(1.25f, radius * 0.80f), radius * 0.45f, "Hillside Residential", 0.95f, 0.75f, 1900},
        {7, BuildingZone::Residential, at(3.10f, radius * 0.82f), radius * 0.45f, "Valley Suburbs", 1.00f, 0.40f, 1935},
    };
    for (auto& x : d) x.wealth = std::clamp(x.wealth + (hash_unit_f32(seed, x.id, 92u) - 0.5f) * 0.2f, 0.0f, 1.0f);
    return d;
}

const UrbanDistrict& classify_district(const std::vector<UrbanDistrict>& districts, float wx, float wz) {
    const UrbanDistrict* best = &districts.front();
    float best_score = std::numeric_limits<float>::max();
    for (const auto& d : districts) {
        const float dx = wx - d.center.x, dz = wz - d.center.z;
        const float score = std::sqrt(dx * dx + dz * dz) / std::max(10.0f, d.radius_m);
        if (score < best_score) {
            best_score = score;
            best = &d;
        }
    }
    return *best;
}

float distance_to_polygon_edge_xz(float px, float pz, const std::vector<Vec3f>& poly, std::size_t* nearest_edge) {
    float best = std::numeric_limits<float>::max();
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f& a = poly[i];
        const Vec3f& b = poly[(i + 1) % n];
        const float ex = b.x - a.x, ez = b.z - a.z;
        const float el2 = ex * ex + ez * ez;
        const float t = el2 > 1e-8f ? std::clamp(((px - a.x) * ex + (pz - a.z) * ez) / el2, 0.0f, 1.0f) : 0.0f;
        const float dx = px - (a.x + ex * t), dz = pz - (a.z + ez * t);
        const float d2 = dx * dx + dz * dz;
        if (d2 < best) {
            best = d2;
            if (nearest_edge) *nearest_edge = i;
        }
    }
    return std::sqrt(best);
}

Footprint make_footprint(std::vector<Vec3f> ring, uint32_t group) {
    Footprint fp;
    fp.ring = std::move(ring);
    fp.group = group;
    for (const auto& p : fp.ring) {
        fp.cx += p.x;
        fp.cz += p.z;
    }
    const float inv = 1.0f / static_cast<float>(std::max<std::size_t>(1, fp.ring.size()));
    fp.cx *= inv;
    fp.cz *= inv;
    for (const auto& p : fp.ring) {
        const float dx = p.x - fp.cx, dz = p.z - fp.cz;
        fp.radius = std::max(fp.radius, std::sqrt(dx * dx + dz * dz));
    }
    return fp;
}

template <typename Fn> void FootprintGrid::for_cells(const Footprint& fp, float pad, Fn&& fn) {
    const float r = fp.radius + pad;
    const int32_t x0 = static_cast<int32_t>(std::floor((fp.cx - r) / kCellM)), x1 = static_cast<int32_t>(std::floor((fp.cx + r) / kCellM));
    const int32_t z0 = static_cast<int32_t>(std::floor((fp.cz - r) / kCellM)), z1 = static_cast<int32_t>(std::floor((fp.cz + r) / kCellM));
    for (int32_t z = z0; z <= z1; ++z) {
        for (int32_t x = x0; x <= x1; ++x) {
            fn((static_cast<uint64_t>(static_cast<uint32_t>(z)) << 32) | static_cast<uint32_t>(x));
        }
    }
}

std::size_t FootprintGrid::add(Footprint fp) {
    const uint32_t index = static_cast<uint32_t>(items_.size());
    for_cells(fp, 0.0f, [&](uint64_t key) { cells_[key].push_back(index); });
    items_.push_back(std::move(fp));
    return index;
}

void FootprintGrid::replace(std::size_t index, Footprint fp) {
    const uint32_t id = static_cast<uint32_t>(index);
    for_cells(items_[index], 0.0f, [&](uint64_t key) {
        auto& list = cells_[key];
        list.erase(std::remove(list.begin(), list.end(), id), list.end());
    });
    for_cells(fp, 0.0f, [&](uint64_t key) { cells_[key].push_back(id); });
    items_[index] = std::move(fp);
}

bool FootprintGrid::overlaps(const Footprint& fp, std::size_t ignore) const {
    bool hit = false;
    for_cells(fp, kGapM, [&](uint64_t key) {
        if (hit) return;
        const auto it = cells_.find(key);
        if (it == cells_.end()) return;
        for (const uint32_t k : it->second) {
            const Footprint& other = items_[k];
            if (k == ignore || (fp.group != 0u && fp.group == other.group)) continue;
            const float dx = fp.cx - other.cx, dz = fp.cz - other.cz, reach = fp.radius + other.radius + kGapM;
            if (dx * dx + dz * dz > reach * reach) continue;
            if (!has_separating_axis_xz(fp.ring, other.ring, kGapM) && !has_separating_axis_xz(other.ring, fp.ring, kGapM)) {
                hit = true;
                return;
            }
        }
    });
    return hit;
}

} // namespace sx::ops
