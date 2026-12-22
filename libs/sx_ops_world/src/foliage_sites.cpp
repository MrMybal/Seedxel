#include "foliage_sites.hpp"

#include "sx/core/parallel.hpp"
#include "sx/core/tree_mesh.hpp"
#include "sx/ops/world_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <mutex>
#include <tuple>

namespace sx::ops::foliage {

namespace {

constexpr float kTwoPi = 6.28318530718f;
constexpr float kWet = 0.05f;

float segment_distance(float px, float pz, const Vec3f& a, const Vec3f& b) {
    const float vx = b.x - a.x, vz = b.z - a.z;
    const float len2 = vx * vx + vz * vz;
    const float t = len2 > 1.0e-10f ? std::clamp(((px - a.x) * vx + (pz - a.z) * vz) / len2, 0.0f, 1.0f) : 0.0f;
    return std::hypot(px - a.x - vx * t, pz - a.z - vz * t);
}

float polygon_distance(float px, float pz, const std::vector<Vec3f>& poly) {
    bool inside = false;
    float best = 1.0e30f;
    for (std::size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const Vec3f& a = poly[i];
        const Vec3f& b = poly[j];
        if ((a.z > pz) != (b.z > pz) && px < (b.x - a.x) * (pz - a.z) / (b.z - a.z) + a.x) inside = !inside;
        best = std::min(best, segment_distance(px, pz, a, b));
    }
    return inside ? 0.0f : best;
}

} // namespace

StratumGrid::StratumGrid(float world_x, float world_z, float typical_radius) {
    constexpr float kMaxCells = 2.0e6f;
    const float area = std::max(1.0f, world_x * world_z);
    const float cell = std::max({0.5f, 2.0f * typical_radius, std::sqrt(area / kMaxCells)});
    inv_cell_ = 1.0f / cell;
    nx_ = std::max(1, static_cast<int32_t>(std::min(1.0e6f, world_x * inv_cell_)) + 1);
    nz_ = std::max(1, static_cast<int32_t>(std::min(1.0e6f, world_z * inv_cell_)) + 1);
    heads_.assign(static_cast<std::size_t>(nx_) * static_cast<std::size_t>(nz_), kNone);
}

int32_t StratumGrid::coord(float v, int32_t count) const {
    const float c = v * inv_cell_;
    return c > 0.0f ? static_cast<int32_t>(std::min(c, static_cast<float>(count - 1))) : 0;
}

void StratumGrid::insert(float x, float z, float radius) {
    uint32_t& head = heads_[static_cast<std::size_t>(coord(z, nz_)) * static_cast<std::size_t>(nx_) + static_cast<std::size_t>(coord(x, nx_))];
    entries_.push_back({x, z, radius, head});
    head = static_cast<uint32_t>(entries_.size() - 1u);
    max_radius_ = std::max(max_radius_, radius);
}

bool StratumGrid::has_conflict(float x, float z, float radius, float other_factor) const {
    return visit(x, z, radius + max_radius_ * other_factor, [&](uint32_t i, float d2) {
        const float reach = radius + entries_[i].radius * other_factor;
        return d2 < reach * reach;
    });
}

bool StratumGrid::any_within(float x, float z, float distance) const {
    return visit(x, z, distance, [&](uint32_t, float d2) { return d2 <= distance * distance; });
}

bool SiteMap::init(const GeometryContainer& in, const CurveNetwork* curves, const char* op_name, const graph::EvalContext& ctx,
                   graph::OpResult& res, const Clearance& largest) {
    if (!in.heightfield || in.heightfield->empty()) {
        res.error = std::string(op_name) + " requires a heightfield on input 0";
        return false;
    }
    hf_ = in.heightfield;
    heights_ = world_detail::required_height(*hf_, ctx, res);
    if (!heights_) return false;
    world_x_ = hf_->world_size_x;
    world_z_ = hf_->world_size_z;
    if (!(std::isfinite(world_x_) && std::isfinite(world_z_) && world_x_ > 0.0f && world_z_ > 0.0f)) {
        res.error = std::string(op_name) + " requires a heightfield with a finite, positive world size";
        return false;
    }
    const auto layer = [&](const char* name) { return world_detail::optional_layer(*hf_, name, ctx, &res.pcie_download_bytes); };
    slope = layer("slope");
    flow = layer("flow");
    road_mask = layer("road_mask");
    road_dist = layer("road_dist");
    building_mask = layer("building_mask");
    water_mask = layer("water_mask");
    water_depth = layer("water_depth");
    urban_mask = layer("urban_mask");
    park_mask = layer("park_mask");
    talus_mask = layer("talus_mask");
    moisture = layer("moisture");
    temperature = layer("temperature");
    crop_mask = layer("crop_mask");

    std::vector<Bounds3f> boxes;
    const float reach = std::max({largest.road_m, largest.trail_m, largest.building_m, largest.water_m}) + 0.01f;
    if (curves) {
        for (const CurveEdge& e : curves->edges) {
            if (e.is_tunnel) continue;
            for (std::size_t i = 1; i < e.samples.size(); ++i) {
                Obstacle o;
                o.a = e.samples[i - 1];
                o.b = e.samples[i];
                o.is_water = e.road_class == RoadClass::River;
                o.is_trail = e.road_class == RoadClass::Path;
                o.half_width = 0.5f * (o.is_water ? e.width : e.total_width());
                if (!(std::isfinite(o.a.x + o.a.z + o.b.x + o.b.z + o.half_width))) continue;
                Bounds3f box;
                box.expand(o.a);
                box.expand(o.b);
                const float grow = o.half_width + reach;
                box.min_pt = box.min_pt - Vec3f{grow, 0.0f, grow};
                box.max_pt = box.max_pt + Vec3f{grow, 0.0f, grow};
                obstacles_.push_back(o);
                boxes.push_back(box);
                has_road_curves_ = has_road_curves_ || !(o.is_water || o.is_trail);
            }
        }
    }
    if (in.city) {
        for (const BuildingSpec& b : in.city->buildings) {
            std::vector<Vec3f> poly = b.footprint_polygon;
            if (b.shape != BuildingFootprintShape::Polygonal || poly.size() < 3) {
                float x0 = 0.0f, x1 = 0.0f, z0 = 0.0f, z1 = 0.0f;
                b.local_footprint_bounds(x0, x1, z0, z1);
                poly = {b.local_to_world({x0, 0.0f, z0}), b.local_to_world({x1, 0.0f, z0}), b.local_to_world({x1, 0.0f, z1}), b.local_to_world({x0, 0.0f, z1})};
            }
            Bounds3f box;
            bool finite = true;
            for (const Vec3f& p : poly) {
                finite = finite && std::isfinite(p.x + p.z);
                box.expand(p);
            }
            if (!finite) continue;
            box.min_pt = box.min_pt - Vec3f{reach, 0.0f, reach};
            box.max_pt = box.max_pt + Vec3f{reach, 0.0f, reach};
            Obstacle o;
            o.building = static_cast<int32_t>(footprints_.size());
            footprints_.push_back(std::move(poly));
            obstacles_.push_back(o);
            boxes.push_back(box);
        }
    }

    // Buckets hold every obstacle whose grown box touches them, so a query reads a single bucket.
    bucket_m_ = std::max(32.0f, std::max(world_x_, world_z_) / 1024.0f);
    bx_ = static_cast<int32_t>(world_x_ / bucket_m_) + 1;
    bz_ = static_cast<int32_t>(world_z_ / bucket_m_) + 1;
    const std::size_t buckets = static_cast<std::size_t>(bx_) * static_cast<std::size_t>(bz_);
    bucket_start_.assign(buckets + 1u, 0u);
    const auto for_each_bucket = [&](const Bounds3f& box, auto&& fn) {
        if (box.max_pt.x < 0.0f || box.max_pt.z < 0.0f || box.min_pt.x > world_x_ || box.min_pt.z > world_z_) return;
        const int32_t x0 = world_detail::clamp_index(box.min_pt.x / bucket_m_, 0, bx_ - 1), x1 = world_detail::clamp_index(box.max_pt.x / bucket_m_, 0, bx_ - 1);
        const int32_t z0 = world_detail::clamp_index(box.min_pt.z / bucket_m_, 0, bz_ - 1), z1 = world_detail::clamp_index(box.max_pt.z / bucket_m_, 0, bz_ - 1);
        for (int32_t z = z0; z <= z1; ++z) {
            for (int32_t x = x0; x <= x1; ++x) fn(static_cast<std::size_t>(z) * static_cast<std::size_t>(bx_) + static_cast<std::size_t>(x));
        }
    };
    for (const Bounds3f& box : boxes) for_each_bucket(box, [&](std::size_t b) { ++bucket_start_[b + 1u]; });
    for (std::size_t b = 0; b < buckets; ++b) bucket_start_[b + 1u] += bucket_start_[b];
    bucket_items_.resize(bucket_start_.back());
    std::vector<uint32_t> cursor(bucket_start_.begin(), bucket_start_.end() - 1);
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        for_each_bucket(boxes[i], [&](std::size_t b) { bucket_items_[cursor[b]++] = static_cast<uint32_t>(i); });
    }
    return true;
}

std::size_t SiteMap::cell(float x, float z) const {
    const float u = std::clamp(x / world_x_, 0.0f, 1.0f), v = std::clamp(z / world_z_, 0.0f, 1.0f);
    const uint32_t gx = std::min(hf_->width - 1u, static_cast<uint32_t>(u * static_cast<float>(hf_->width - 1u)));
    const uint32_t gy = std::min(hf_->height - 1u, static_cast<uint32_t>(v * static_cast<float>(hf_->height - 1u)));
    return static_cast<std::size_t>(gy) * hf_->width + gx;
}

float SiteMap::height(float x, float z) const {
    return world_detail::bilinear_grid(*heights_, hf_->width, hf_->height, x / world_x_ * static_cast<float>(hf_->width - 1u),
                                       z / world_z_ * static_cast<float>(hf_->height - 1u));
}

Vec3f SiteMap::normal(float x, float z, float& out_slope) const {
    const std::size_t idx = cell(x, z);
    const std::size_t w = hf_->width, h = hf_->height;
    const std::size_t gx = idx % w, gy = idx / w;
    const std::size_t xm = gx > 0 ? gx - 1 : gx, xp = gx + 1 < w ? gx + 1 : gx;
    const std::size_t ym = gy > 0 ? gy - 1 : gy, yp = gy + 1 < h ? gy + 1 : gy;
    const std::vector<float>& hs = *heights_;
    const float dx = xp > xm ? (hs[gy * w + xp] - hs[gy * w + xm]) / (static_cast<float>(xp - xm) * world_detail::safe_cell(hf_->cell_size_x())) : 0.0f;
    const float dz = yp > ym ? (hs[yp * w + gx] - hs[ym * w + gx]) / (static_cast<float>(yp - ym) * world_detail::safe_cell(hf_->cell_size_z())) : 0.0f;
    const Vec3f n = normalize({-dx, 1.0f, -dz});
    out_slope = slope ? (*slope)[idx] : std::acos(std::clamp(n.y, 0.0f, 1.0f)) / 1.5707963f;
    return n;
}

bool SiteMap::is_wet(float x, float z) const {
    const float fx = x / world_x_ * static_cast<float>(hf_->width - 1u), fz = z / world_z_ * static_cast<float>(hf_->height - 1u);
    if (water_mask && world_detail::bilinear_grid(*water_mask, hf_->width, hf_->height, fx, fz) > kWet) return true;
    return water_depth && world_detail::bilinear_grid(*water_depth, hf_->width, hf_->height, fx, fz) > kWet;
}

bool SiteMap::is_free(float x, float z, const Clearance& c) const {
    const std::size_t idx = cell(x, z);
    if (road_mask && (*road_mask)[idx] > 0.05f) return false;
    if (building_mask && (*building_mask)[idx] > 0.1f) return false;
    if (water_mask && (*water_mask)[idx] > kWet) return false;
    // Without curves the rasterised distance is the only description of the roads.
    if (road_dist && !has_road_curves_ && (*road_dist)[idx] < c.road_m) return false;

    const std::size_t bucket = static_cast<std::size_t>(world_detail::clamp_index(z / bucket_m_, 0, bz_ - 1)) * static_cast<std::size_t>(bx_) +
                               static_cast<std::size_t>(world_detail::clamp_index(x / bucket_m_, 0, bx_ - 1));
    for (uint32_t k = bucket_start_[bucket]; k < bucket_start_[bucket + 1u]; ++k) {
        const Obstacle& o = obstacles_[bucket_items_[k]];
        if (o.building >= 0) {
            if (polygon_distance(x, z, footprints_[static_cast<std::size_t>(o.building)]) <= c.building_m) return false;
        } else if (segment_distance(x, z, o.a, o.b) <= o.half_width + (o.is_water ? c.water_m : (o.is_trail ? c.trail_m : c.road_m))) {
            return false;
        }
    }
    if (water_mask || water_depth) {
        if (is_wet(x, z)) return false;
        if (c.water_m > 0.0f) {
            constexpr float kDiag = 0.70710678f;
            const float dirs[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {kDiag, kDiag}, {kDiag, -kDiag}, {-kDiag, kDiag}, {-kDiag, -kDiag}};
            for (const auto& d : dirs) {
                if (is_wet(x + d[0] * c.water_m, z + d[1] * c.water_m)) return false;
            }
        }
    }
    return true;
}

void append_non_foliage(const InstanceSet& upstream, InstanceSet& out) {
    std::map<uint32_t, uint32_t> remap;
    const auto proto_of = [&](uint32_t pid) -> const InstancePrototype* {
        if (pid < upstream.prototypes.size() && upstream.prototypes[pid].id == pid) return &upstream.prototypes[pid];
        for (const InstancePrototype& p : upstream.prototypes) {
            if (p.id == pid) return &p;
        }
        return nullptr;
    };
    const std::size_t n = std::min(upstream.positions.size(), upstream.prototype_ids.size());
    const bool has_scales3 = !upstream.scales3.empty() || !out.scales3.empty();
    const bool has_tilts = !upstream.tilts_rad.empty() || !out.tilts_rad.empty();
    const bool has_ages = !upstream.ages_years.empty() || !out.ages_years.empty();
    for (std::size_t i = 0; i < n; ++i) {
        const InstancePrototype* proto = proto_of(upstream.prototype_ids[i]);
        if (!proto || proto->stratum < 3u) continue;
        const auto [it, inserted] = remap.try_emplace(proto->id, static_cast<uint32_t>(out.prototypes.size()));
        if (inserted) {
            out.prototypes.push_back(*proto);
            out.prototypes.back().id = it->second;
        }
        const std::size_t at = out.count();
        out.positions.push_back(upstream.positions[i]);
        out.normals.push_back(i < upstream.normals.size() ? upstream.normals[i] : Vec3f{0.0f, 1.0f, 0.0f});
        out.yaw_radians.push_back(i < upstream.yaw_radians.size() ? upstream.yaw_radians[i] : 0.0f);
        out.scales.push_back(i < upstream.scales.size() ? upstream.scales[i] : 1.0f);
        out.prototype_ids.push_back(it->second);
        out.health.push_back(i < upstream.health.size() ? upstream.health[i] : 1.0f);
        if (has_scales3) {
            out.scales3.resize(at, {1.0f, 1.0f, 1.0f});
            out.scales3.push_back(i < upstream.scales3.size() ? upstream.scales3[i] : Vec3f{1.0f, 1.0f, 1.0f});
        }
        if (has_tilts) {
            out.tilts_rad.resize(at, Vec3f{});
            out.tilts_rad.push_back(upstream.tilt_at(i));
        }
        if (has_ages) {
            out.ages_years.resize(at, 0.0f);
            out.ages_years.push_back(i < upstream.ages_years.size() ? upstream.ages_years[i] : 0.0f);
        }
    }
}

std::shared_ptr<PointCloud> mirror_points(const InstanceSet& set) {
    auto pc = std::make_shared<PointCloud>();
    pc->positions = std::make_shared<std::vector<Vec3f>>(set.positions);
    pc->normals = std::make_shared<std::vector<Vec3f>>(set.normals);
    pc->pscale = std::make_shared<std::vector<float>>(set.scales);
    auto ids = std::make_shared<std::vector<uint32_t>>(set.count());
    for (std::size_t i = 0; i < ids->size(); ++i) (*ids)[i] = static_cast<uint32_t>(i);
    pc->ids = std::move(ids);
    pc->residency = BufferResidency::CpuOnly;
    return pc;
}

std::vector<std::shared_ptr<const PolyMesh>> tree_meshes(const std::vector<TreeMeshKey>& keys) {
    using Key = std::tuple<std::string, float, float, uint32_t, bool, bool>;
    static std::mutex mutex;
    static std::map<Key, std::shared_ptr<const PolyMesh>> cache;
    const auto key_of = [](const TreeMeshKey& k) { return Key{k.species, k.height_m, k.crown_radius_m, k.seed, k.dead, k.stump}; };

    std::vector<std::shared_ptr<const PolyMesh>> out(keys.size());
    {
        const std::lock_guard lock(mutex);
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const auto it = cache.find(key_of(keys[i]));
            if (it != cache.end()) out[i] = it->second;
        }
    }
    parallel_for(0, keys.size(), 1, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) {
            if (out[i]) continue;
            TreeMeshParams p;
            p.species = keys[i].species;
            p.height_m = keys[i].height_m;
            p.crown_radius_m = keys[i].crown_radius_m;
            p.seed = keys[i].seed;
            p.lod = 1;
            p.dead = keys[i].dead;
            p.stump = keys[i].stump;
            out[i] = build_tree_mesh(p);
        }
    });
    const std::lock_guard lock(mutex);
    if (cache.size() > 512u) cache.clear();
    for (std::size_t i = 0; i < keys.size(); ++i) cache.emplace(key_of(keys[i]), out[i]);
    return out;
}

namespace {

std::shared_ptr<const PolyMesh> flat_mesh(const std::vector<Vec3f>& corners, const std::vector<Vec3f>& corner_colors, const char* material) {
    auto pos = std::make_shared<std::vector<Vec3f>>(corners);
    auto nrm = std::make_shared<std::vector<Vec3f>>(corners.size());
    auto uvs = std::make_shared<std::vector<Vec2f>>(corners.size());
    auto col = std::make_shared<std::vector<Vec3f>>(corner_colors);
    auto idx = std::make_shared<std::vector<uint32_t>>(corners.size());
    for (std::size_t i = 0; i < corners.size(); i += 3) {
        const Vec3f u = corners[i + 1] - corners[i], v = corners[i + 2] - corners[i];
        const Vec3f n = normalize({u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x});
        for (std::size_t k = i; k < i + 3; ++k) {
            (*nrm)[k] = n;
            (*uvs)[k] = {corners[k].x + corners[k].z, corners[k].y};
            (*idx)[k] = static_cast<uint32_t>(k);
        }
    }
    auto mesh = std::make_shared<PolyMesh>();
    mesh->positions = pos;
    mesh->normals = nrm;
    mesh->uvs = uvs;
    mesh->colors = col;
    mesh->indices = idx;
    mesh->material_name = material;
    return mesh;
}

} // namespace

std::shared_ptr<const PolyMesh> rock_mesh() {
    static const std::shared_ptr<const PolyMesh> mesh = [] {
        constexpr int kSides = 7;
        const float ring_y[3] = {-0.15f, 0.38f, 0.78f}, ring_r[3] = {0.95f, 1.0f, 0.55f};
        Vec3f ring[3][kSides];
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < kSides; ++k) {
                const uint32_t id = static_cast<uint32_t>(r * kSides + k);
                const float a = (static_cast<float>(k) + 0.35f * static_cast<float>(r)) * kTwoPi / kSides;
                const float rad = ring_r[r] * (0.78f + 0.36f * hash_unit_f32(91u, id, 1u));
                ring[r][k] = {std::cos(a) * rad, ring_y[r] + 0.16f * (hash_unit_f32(91u, id, 2u) - 0.5f), std::sin(a) * rad * 0.8f};
            }
        }
        std::vector<Vec3f> v, c;
        const auto tri = [&](const Vec3f& p, const Vec3f& q, const Vec3f& s) {
            const float shade = 0.16f + 0.05f * hash_unit_f32(92u, static_cast<uint32_t>(v.size()), 1u);
            for (const Vec3f& x : {p, q, s}) {
                v.push_back(x);
                c.push_back({shade, shade * 0.97f, shade * 0.91f});
            }
        };
        for (int k = 0; k < kSides; ++k) {
            const int n = (k + 1) % kSides;
            for (int r = 0; r < 2; ++r) {
                tri(ring[r][k], ring[r + 1][k], ring[r + 1][n]);
                tri(ring[r][k], ring[r + 1][n], ring[r][n]);
            }
            tri(ring[2][k], {0.05f, 0.92f, -0.04f}, ring[2][n]);
        }
        return flat_mesh(v, c, "SeedxelRock");
    }();
    return mesh;
}

std::shared_ptr<const PolyMesh> grass_mesh() {
    static const std::shared_ptr<const PolyMesh> mesh = [] {
        std::vector<Vec3f> v, c;
        for (uint32_t k = 0; k < 7u; ++k) {
            const float a = static_cast<float>(k) * 2.399963f, r = 0.10f * std::sqrt(static_cast<float>(k));
            const Vec3f base{std::cos(a) * r, 0.0f, std::sin(a) * r}, side{-std::sin(a) * 0.035f, 0.0f, std::cos(a) * 0.035f};
            const float h = 0.45f + 0.3f * hash_unit_f32(93u, k, 1u);
            const Vec3f tip{base.x + std::cos(a) * 0.22f, h, base.z + std::sin(a) * 0.22f};
            // Both faces, so a blade is visible from either side.
            for (const Vec3f& p : {base - side, tip, base + side, base + side, tip, base - side}) {
                v.push_back(p);
                c.push_back(p.y > 0.1f ? Vec3f{0.20f, 0.30f, 0.07f} : Vec3f{0.06f, 0.12f, 0.03f});
            }
        }
        return flat_mesh(v, c, "SeedxelGrass");
    }();
    return mesh;
}

std::size_t scaled_candidates(std::size_t reference, const SiteMap& site, bool scale_with_area, float density, std::size_t cap) {
    double n = static_cast<double>(reference) * static_cast<double>(density);
    if (scale_with_area) {
        n *= std::max(1.0, static_cast<double>(site.world_x()) * static_cast<double>(site.world_z()) / (1024.0 * 1024.0));
    }
    return static_cast<std::size_t>(std::clamp(n, 0.0, static_cast<double>(std::max(cap, reference))));
}

void scatter_undergrowth(const SiteMap& site, const StratumGrid& canopy, const ScatterSettings& s, InstanceSet& out) {
    struct Candidate {
        Vec3f p{};
        Vec3f n{};
        float scale = 0.0f;
        float radius = 0.0f;
        float health = 0.0f;
        uint32_t proto = 0xFFFFFFFFu;
    };
    const auto scale_of = [&](uint32_t proto, uint32_t id) {
        const InstancePrototype& p = out.prototypes[proto];
        return p.min_scale + (p.max_scale - p.min_scale) * hash_unit_f32(s.seed, id, 71u);
    };
    const auto scaled = [&](float road, float building, float water) {
        return Clearance{s.clearance.road_m * road, s.clearance.trail_m * 0.4f, s.clearance.building_m * building, s.clearance.water_m * water};
    };
    // Plants of lower strata grow under the outer part of a crown, not inside the trunk.
    constexpr float kUnderCrown = 0.40f;

    const auto run = [&](std::size_t count, uint32_t first_id, float typical_radius, auto&& evaluate, const StratumGrid* above) {
        std::vector<Candidate> found(count);
        parallel_for(0, count, 2048, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) {
                Candidate c;
                evaluate(first_id + static_cast<uint32_t>(i), c);
                if (c.proto == 0xFFFFFFFFu) continue;
                if (canopy.has_conflict(c.p.x, c.p.z, c.radius, kUnderCrown)) continue;
                if (above && above->has_conflict(c.p.x, c.p.z, c.radius, kUnderCrown)) continue;
                found[i] = c;
            }
        });
        StratumGrid own(site.world_x(), site.world_z(), typical_radius);
        for (std::size_t i = 0; i < count; ++i) {
            const Candidate& c = found[i];
            if (c.proto == 0xFFFFFFFFu || own.has_conflict(c.p.x, c.p.z, c.radius, 1.0f)) continue;
            own.insert(c.p.x, c.p.z, c.radius);
            out.positions.push_back(c.p);
            out.normals.push_back(c.n);
            out.yaw_radians.push_back(hash_unit_f32(s.seed, first_id + static_cast<uint32_t>(i), 73u) * kTwoPi);
            out.scales.push_back(c.scale);
            out.prototype_ids.push_back(c.proto);
            out.health.push_back(c.health);
        }
        return own;
    };

    const StratumGrid shrubs = run(s.shrub_candidates, 1000000u, out.prototypes[2].footprint_radius, [&](uint32_t id, Candidate& c) {
        const float x = hash_unit_f32(s.seed, id, 21u) * site.world_x(), z = hash_unit_f32(s.seed, id, 23u) * site.world_z();
        const float roll = hash_unit_f32(s.seed, id, 29u);
        if (roll > 0.72f) return;
        const bool under_edge = canopy.any_within(x, z, s.tree_radius * 2.2f);
        if (roll > (under_edge ? 0.72f : 0.18f)) return;
        const float h = site.height(x, z);
        if (!std::isfinite(h) || h > s.shrub_max_height) return;
        float slope = 0.0f;
        const Vec3f n = site.normal(x, z, slope);
        if (!(slope <= s.max_tree_slope * 1.2f)) return;
        if (s.avoid_crops && site.mask(site.crop_mask, x, z, 0.0f) > 0.0f) return;
        if (!site.is_free(x, z, scaled(0.6f, 0.4f, 0.5f))) return;
        const float scale = scale_of(2u, id);
        c = {{x, h, z}, n, scale, out.prototypes[2].footprint_radius * scale, under_edge ? 0.85f : 0.55f, 2u};
    }, nullptr);

    // Steep slopes and cliff talus aprons get boulders; gentle slopes get grass.
    run(s.ground_candidates, 2000000u, out.prototypes[3].footprint_radius, [&](uint32_t id, Candidate& c) {
        const float x = hash_unit_f32(s.seed, id, 31u) * site.world_x(), z = hash_unit_f32(s.seed, id, 37u) * site.world_z();
        const float h = site.height(x, z);
        if (!std::isfinite(h)) return;
        float slope = 0.0f;
        const Vec3f n = site.normal(x, z, slope);
        if (!std::isfinite(slope)) return;
        const bool on_talus = site.mask(site.talus_mask, x, z, 0.0f) > 0.30f;
        const bool is_rock = on_talus || slope > s.max_tree_slope * 0.85f;
        const float prob = is_rock ? std::min(0.92f, slope * 1.4f + (on_talus ? 0.45f : 0.0f)) : 0.45f;
        if (hash_unit_f32(s.seed, id, 41u) > prob) return;
        if (!site.is_free(x, z, scaled(0.25f, 0.1f, 0.2f))) return;
        const uint32_t proto = is_rock ? 4u : 3u;
        const float scale = scale_of(proto, id);
        c = {{x, h, z}, n, scale, out.prototypes[proto].footprint_radius * scale, 0.7f, proto};
    }, &shrubs);
}

} // namespace sx::ops::foliage
