#include "sx/ops/physics_ops.hpp"

#include "destruction_sim.hpp"
#include "rigid_world.hpp"

#include "sx/core/file.hpp"
#include "sx/core/hash.hpp"
#include "sx/core/image_io.hpp"
#include "sx/core/parallel.hpp"
#include "sx/core/paths.hpp"
#include "sx/ops/smoke_volume.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace sx::ops {

using namespace detail;

namespace {

struct DustSources {
    std::vector<SmokeEmitter> dust, smoke;
    std::size_t impacts = 0;
};

// Share of the energy of a shock that ends up as dust in the air.
float dustiness(const std::string& material) {
    if (material == "glass" || material == "steel" || material == "rebar" || material == "metal") return 0.0f;
    return material == "wood" ? 0.15f : 1.0f;
}

// Dust rises where the recorded motion shows a piece hitting something: its velocity changes much more than gravity
// explains. Shocks close in space and time make one cloud.
DustSources find_dust_sources(const DestructionScene& s, float min_shock_mps) {
    DustSources out;
    const std::size_t n = s.pieces.size(), frames = n ? s.frame_transforms.size() / n : 0;
    struct Cloud { Vec3f at{0, 0, 0}, vel{0, 0, 0}; double energy = 0.0; };
    std::map<std::tuple<int, int, int, int>, Cloud> clouds;
    constexpr float kCell = 3.0f, kSpan = 0.12f;
    const auto pos = [&](std::size_t f, std::size_t i) { return s.frame_transforms[f * n + i].pos; };
    for (std::size_t i = 0; i < n; ++i) {
        const FracturePiece& p = s.pieces[i];
        const float k = dustiness(p.material);
        if (p.is_static_anchor || k <= 0.0f) continue;
        for (std::size_t f = 1; f + 1 < frames; ++f) {
            const Vec3f before = (pos(f, i) - pos(f - 1, i)) * (1.0f / s.dt), after = (pos(f + 1, i) - pos(f, i)) * (1.0f / s.dt);
            const Vec3f dv{after.x - before.x, after.y - before.y + 9.81f * s.dt, after.z - before.z};
            const float shock = len3(dv);
            if (shock < min_shock_mps || shock > 120.0f) continue; // Above: a piece that was moved, not hit
            ++out.impacts;
            const Vec3f at = pos(f, i);
            const double e = 0.5 * k * p.mass_kg * shock * shock;
            auto& c = clouds[{static_cast<int>(std::floor(at.x / kCell)), static_cast<int>(std::floor(at.y / kCell)),
                              static_cast<int>(std::floor(at.z / kCell)), static_cast<int>(static_cast<float>(f) * s.dt / kSpan)}];
            c.at = c.at + at * static_cast<float>(e);
            c.vel = c.vel + after * static_cast<float>(e);
            c.energy += e;
        }
    }
    std::vector<std::pair<float, Cloud>> ranked; // Start time, cloud
    for (const auto& [key, c] : clouds) ranked.emplace_back(static_cast<float>(std::get<3>(key)) * kSpan, c);
    // The strongest ones carry nearly all the dust.
    std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.second.energy > b.second.energy; });
    if (ranked.size() > 384u) ranked.resize(384u);
    for (const auto& [time, c] : ranked) {
        const float inv = 1.0f / static_cast<float>(c.energy);
        // 50 kJ, one tonne falling from 5 m, fills a sphere of about 1.5 m.
        const float radius = std::clamp(0.041f * static_cast<float>(std::cbrt(c.energy)), 0.35f, 6.0f);
        out.dust.push_back({c.at * inv, time, kSpan, radius, std::clamp(0.35f * radius, 0.15f, 0.8f), c.vel * (0.25f * inv)});
    }
    const float clip = static_cast<float>(frames) * s.dt;
    for (const DestructionEvent& e : s.events) {
        const float time = static_cast<float>(e.start_frame) * s.dt;
        if (e.kind == "blast") out.dust.push_back({e.position, time, 0.15f, std::clamp(0.35f * e.radius_m, 0.5f, 12.0f), 1.0f, {0, 0, 0}});
        else if (e.kind == "fire") out.smoke.push_back({e.position, time, std::max(0.5f, clip - time), std::clamp(0.4f * e.radius_m, 0.5f, 8.0f), 1.0f, {0, 1.5f, 0}});
    }
    return out;
}

// One PNG per frame, the Z slices side by side from left to right then top to bottom: the layout Unreal expects for a
// volume texture. Slices are nx wide and ny high, with +Y up.
bool write_smoke_atlas(const std::string& prefix, const SmokeVolume& v, std::vector<std::string>& written, std::string& error) {
    const auto columns = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(v.nz) * v.ny / v.nx)));
    const uint32_t rows = (v.nz + columns - 1u) / columns, w = columns * v.nx, h = rows * v.ny;
    nlohmann::json files = nlohmann::json::array();
    std::vector<uint8_t> px(static_cast<std::size_t>(w) * h * 4u);
    for (std::size_t f = 0; f < v.frames.size(); ++f) {
        std::fill(px.begin(), px.end(), uint8_t{0});
        for (uint32_t z = 0; z < v.nz; ++z)
            for (uint32_t y = 0; y < v.ny; ++y)
                for (uint32_t x = 0; x < v.nx; ++x) {
                    const float d = std::clamp(v.frames[f][(static_cast<std::size_t>(z) * v.ny + y) * v.nx + x], 0.0f, 1.0f);
                    const std::size_t o = (static_cast<std::size_t>((z / columns) * v.ny + (v.ny - 1u - y)) * w + (z % columns) * v.nx + x) * 4u;
                    px[o] = px[o + 1u] = px[o + 2u] = px[o + 3u] = static_cast<uint8_t>(d * 255.0f + 0.5f);
                }
        std::string number = std::to_string(f);
        number.insert(0, number.size() < 4u ? 4u - number.size() : 0u, '0');
        const std::string path = prefix + "_" + number + ".png";
        if (!write_png_rgba8(path, w, h, px.data(), &error)) return false;
        written.push_back(path);
        files.push_back(path_to_utf8(path_from_utf8(path).filename()));
    }
    const nlohmann::json meta{{"grid", {v.nx, v.ny, v.nz}}, {"origin_m", {v.origin.x, v.origin.y, v.origin.z}}, {"voxel_size_m", v.voxel_size_m},
                              {"fps", v.fps}, {"tiles", {columns, rows}}, {"up_axis", "Y"}, {"frames", files}};
    const std::string path = prefix + ".json";
    if (!write_file(path, meta.dump(2) + "\n", &error)) return false;
    written.push_back(path);
    return true;
}

} // namespace

void register_aftermath_operators(graph::OperatorRegistry& registry) {
    using namespace graph;

    registry.register_op({
        "physics.topple_trees",
        "Physics",
        "Lays down the trees that a storm or a blast overturns. Tall, old and unhealthy trees fall first; each one pivots at its base in the direction of the push and comes to rest on the terrain. Instances of strata other than 0 (canopy) are left alone.",
        1,
        1,
        {
            {"seed", "Seed", "Random strength of each tree", int64_t{4242}},
            {"cause", "Cause", "storm = wind over the whole map; blast = away from the DestructionScene events, or from center_x/z", std::string("storm")},
            {"wind_speed_mps", "Wind Speed (m/s)", "Storm: 20 breaks few trees, 40 most of them", 32.0},
            {"wind_direction_deg", "Wind Direction (deg)", "Storm: where the wind blows to, 0 = +X, 90 = +Z", 30.0},
            {"center_x", "Blast X", "Blast without DestructionScene: position in metres", 0.0},
            {"center_z", "Blast Z", "Blast without DestructionScene: position in metres", 0.0},
            {"radius_m", "Blast Radius (m)", "Trees are pushed up to this distance", 60.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].instances || inputs[0].instances->empty()) {
                res.error = "physics.topple_trees requires an InstanceSet on input 0";
                return res;
            }
            const std::string cause = param_str(node, "cause", "storm");
            if (cause != "storm" && cause != "blast") {
                res.error = "physics.topple_trees: unknown cause '" + cause + "' (expected storm or blast)";
                return res;
            }
            Ground ground;
            if (!resolve_ground(&inputs[0], ctx, 0.0f, ground, &res.pcie_download_bytes, &res.error)) {
                res.error = "physics.topple_trees " + res.error;
                return res;
            }
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 4242));
            const float wind = static_cast<float>(std::clamp(param_f64(node, "wind_speed_mps", 32.0), 0.0, 120.0));
            const float dir = static_cast<float>(param_f64(node, "wind_direction_deg", 30.0)) * kPi / 180.0f;
            const float radius = static_cast<float>(std::clamp(param_f64(node, "radius_m", 60.0), 0.1, 10000.0));
            std::vector<Vec3f> centers;
            if (cause == "blast") {
                if (inputs[0].destruction) for (const auto& e : inputs[0].destruction->events) if (e.kind == "blast") centers.push_back(e.position);
                if (centers.empty()) centers.push_back({static_cast<float>(param_f64(node, "center_x", 0.0)), 0.0f, static_cast<float>(param_f64(node, "center_z", 0.0))});
            }

            auto out = std::make_shared<InstanceSet>(*inputs[0].instances);
            const std::size_t n = out->count();
            out->tilts_rad.resize(n);
            out->yaw_radians.resize(n, 0.0f);
            std::vector<uint8_t> fallen(n, 0u);
            std::vector<float> height_of(out->prototypes.size(), 11.0f);
            std::vector<uint8_t> is_tree(out->prototypes.size(), 0u);
            for (std::size_t p = 0; p < out->prototypes.size(); ++p) {
                const auto& proto = out->prototypes[p];
                is_tree[p] = proto.stratum == 0u ? 1u : 0u;
                if (proto.mesh) height_of[p] = proto.mesh->compute_bounds().max_pt.y;
            }
            parallel_for(0, n, 4096, [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) {
                    const uint32_t proto = i < out->prototype_ids.size() ? out->prototype_ids[i] : 0u;
                    if (proto >= is_tree.size() || !is_tree[proto]) continue;
                    const Vec3f p = out->positions[i];
                    Vec3f push{std::cos(dir), 0.0f, std::sin(dir)};
                    float speed = wind;
                    if (cause == "blast") {
                        speed = 0.0f;
                        for (const auto& c : centers) {
                            const Vec3f d{p.x - c.x, 0.0f, p.z - c.z};
                            const float dist = std::max(0.1f, len3(d)), v = 75.0f * (1.0f - dist / radius);
                            if (v > speed) { speed = v; push = d * (1.0f / dist); }
                        }
                    }
                    const float height = height_of[proto] * out->scale3_at(i).y;
                    const float health = i < out->health.size() ? std::clamp(out->health[i], 0.0f, 1.0f) : 0.8f;
                    const float resist = (46.0f - 0.75f * std::clamp(height, 2.0f, 35.0f)) * (0.55f + 0.5f * health) * (0.7f + 0.6f * hash_unit_f32(seed, static_cast<uint32_t>(i), 3u));
                    if (speed <= resist) continue;
                    const float jitter = (hash_unit_f32(seed, static_cast<uint32_t>(i), 5u) - 0.5f) * 0.6f;
                    const float cj = std::cos(jitter), sj = std::sin(jitter);
                    push = {push.x * cj - push.z * sj, 0.0f, push.x * sj + push.z * cj};
                    // Slope from the base to where the crown lands. Local +X points along the fall after the yaw, and a
                    // negative rotation about local Z leans +Y towards +X.
                    const float reach = std::max(1.0f, 0.8f * height);
                    const float slope = std::atan2(ground.sample(p.x + push.x * reach, p.z + push.z * reach) - ground.sample(p.x, p.z), reach);
                    out->yaw_radians[i] = std::atan2(push.z, push.x);
                    out->tilts_rad[i] = {0.0f, 0.0f, -std::clamp(0.5f * kPi - 0.05f - slope, 0.2f, 2.6f)};
                    fallen[i] = 1u;
                }
            });
            std::size_t count = 0, trees = 0;
            for (std::size_t i = 0; i < n; ++i) {
                count += fallen[i];
                const uint32_t proto = i < out->prototype_ids.size() ? out->prototype_ids[i] : 0u;
                trees += proto < is_tree.size() ? is_tree[proto] : 0u;
                if (fallen[i] && i < out->health.size()) out->health[i] *= 0.6f;
            }
            res.output = inputs[0];
            res.output.instances = std::move(out);
            res.output.metadata["toppled_trees"] = std::to_string(count);
            res.output.metadata["standing_trees"] = std::to_string(trees - count);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    registry.register_op({
        "physics.destruction_dust",
        "Physics",
        "Raises dust where the pieces of a DestructionScene hit something and where charges go off, and smoke above fires. The clouds are baked as density volumes at 24 FPS, exported as volume-texture atlases (output_prefix). The renderers draw meshes only: preview_time_s adds the outline of one instant to the mesh.",
        1,
        1,
        {
            {"seed", "Seed", "Shape of the clouds", int64_t{7}},
            {"min_shock_mps", "Min Shock (m/s)", "Change of speed from which a piece raises dust", 2.5},
            {"amount", "Amount", "Multiplier on the density", 1.0},
            {"linger_s", "Linger (s)", "Time the clouds keep moving after the last frame of the destruction", 2.0},
            {"wind_speed_mps", "Wind Speed (m/s)", "Carries the clouds away", 1.0},
            {"wind_direction_deg", "Wind Direction (deg)", "Where the wind blows to, 0 = +X, 90 = +Z", 30.0},
            {"resolution", "Resolution", "Voxels along the longest side (16..192)", int64_t{96}},
            {"preview_time_s", "Preview Time (s)", "Instant added to the mesh as an opaque surface, which exports then include; negative = none", -1.0},
            {"output_prefix", "Output File Prefix", "Writes <prefix>_dust_0000.png... and <prefix>_dust.json, the same with _smoke; empty = no files", std::string{}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].destruction || inputs[0].destruction->empty()) {
                res.error = "physics.destruction_dust requires a DestructionScene on input 0";
                return res;
            }
            const DestructionScene& scene = *inputs[0].destruction;
            Ground ground;
            if (!resolve_ground(&inputs[0], ctx, 0.0f, ground, &res.pcie_download_bytes, &res.error)) {
                res.error = "physics.destruction_dust " + res.error;
                return res;
            }
            auto sources = find_dust_sources(scene, static_cast<float>(std::clamp(param_f64(node, "min_shock_mps", 2.5), 0.5, 100.0)));
            const float amount = static_cast<float>(std::clamp(param_f64(node, "amount", 1.0), 0.0, 10.0));
            for (auto* list : {&sources.dust, &sources.smoke}) for (auto& e : *list) e.amount *= amount;

            SmokeVolumeParams params;
            const double clip_s = static_cast<double>(scene.sim_frames) * scene.dt + std::clamp(param_f64(node, "linger_s", 2.0), 0.0, 30.0);
            params.frame_count = static_cast<uint32_t>(std::ceil(clip_s * params.fps - 1e-3)) + 1u;
            params.max_resolution = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "resolution", 96), 16, 192));
            params.seed = static_cast<uint32_t>(param_i64(node, "seed", 7));
            const float wind = static_cast<float>(std::clamp(param_f64(node, "wind_speed_mps", 1.0), 0.0, 60.0));
            const float dir = static_cast<float>(param_f64(node, "wind_direction_deg", 30.0)) * kPi / 180.0f;
            params.wind_ms = {wind * std::cos(dir), 0.0f, wind * std::sin(dir)};

            res.output = inputs[0];
            const std::string prefix = param_str(node, "output_prefix", "");
            const double preview = param_f64(node, "preview_time_s", -1.0);
            const auto bake = [&](const std::vector<SmokeEmitter>& emitters, const std::string& name, float buoyancy, const Vec3f& color) {
                res.output.metadata[name + "_sources"] = std::to_string(emitters.size());
                if (emitters.empty()) return true;
                float floor_y = emitters.front().position.y;
                for (const auto& e : emitters) floor_y = std::min(floor_y, ground.sample(e.position.x, e.position.z));
                params.ground_y = floor_y;
                params.buoyancy_ms2 = buoyancy;
                const SmokeVolume v = bake_smoke_volume(emitters, params);
                if (v.empty()) return true;
                res.output.metadata[name + "_frames"] = std::to_string(v.frames.size());
                res.output.metadata[name + "_grid"] = std::to_string(v.nx) + "x" + std::to_string(v.ny) + "x" + std::to_string(v.nz);
                if (preview >= 0.0) {
                    const auto frame = std::min(v.frames.size() - 1u, static_cast<std::size_t>(preview * v.fps + 0.5));
                    const auto mesh = smoke_volume_mesh(v, frame, 0.12f, color);
                    if (mesh && mesh->triangle_count() > 0) res.output.mesh = merge_meshes(res.output.mesh, mesh);
                }
                return prefix.empty() || write_smoke_atlas(prefix + "_" + name, v, res.written_files, res.error);
            };
            if (!bake(sources.dust, "dust", -0.4f, {0.52f, 0.48f, 0.43f}) || !bake(sources.smoke, "smoke", 2.5f, {0.10f, 0.10f, 0.11f})) {
                res.error = "physics.destruction_dust: " + res.error;
                return res;
            }
            res.output.metadata["dust_impacts"] = std::to_string(sources.impacts);
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
