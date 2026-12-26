#include "test_support.hpp"

#include "../apps/seedxel_studio/src/background_worker.hpp"
#include "../apps/seedxel_studio/src/studio_document.hpp"
#include "../libs/sx_viewport/src/viewport_internal.hpp"
#include "sx/io/exchange.hpp"
#include "sx/core/city.hpp"
#include "sx/core/image_io.hpp"
#include "sx/core/paths.hpp"
#include "sx/mcp/session.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dxgi1_4.h>
#pragma comment(lib, "dxgi.lib")
#endif

namespace {

using namespace sx;
using namespace sx::viewport;
using sx::test::require;

mcp::Session& session() {
    static mcp::Session s;
    static const bool ready = [] {
        std::string error;
        require(s.init_gpu({}, false, &error), "init_gpu: " + error);
        return true;
    }();
    (void)ready;
    return s;
}

struct Image {
    uint32_t w = 0, h = 0;
    std::vector<uint8_t> px;
    Render3DStats stats;
    const uint8_t* at(uint32_t x, uint32_t y) const { return px.data() + (static_cast<std::size_t>(y) * w + x) * 4u; }
};

// SEEDXEL_TEST_DUMP=<folder> keeps every image for visual inspection.
Image render(const GeometryContainer& geo, const Render3DOptions& opts, const std::string& name = {}) {
    Image image;
    image.w = opts.width;
    image.h = opts.height;
    image.stats = Vulkan3DRenderer::render_scene_rgba8(geo, session().eval_context(), opts, image.px);
    require(image.stats.ok, name + " render: " + image.stats.error);
    require(image.px.size() == static_cast<std::size_t>(image.w) * image.h * 4u, name + ": wrong pixel count");
    char* dump = nullptr;
#ifdef _WIN32
    std::size_t length = 0;
    _dupenv_s(&dump, &length, "SEEDXEL_TEST_DUMP");
#else
    if (const char* value = std::getenv("SEEDXEL_TEST_DUMP")) dump = strdup(value);
#endif
    if (dump && !name.empty()) (void)write_png_rgba8(std::string(dump) + "/" + name + ".png", image.w, image.h, image.px.data());
    std::free(dump);
    return image;
}

Render3DOptions view(RenderBackend backend, Vec3f target, float distance, float yaw, float pitch, uint32_t w = 320, uint32_t h = 240) {
    Render3DOptions o;
    o.backend = backend;
    o.width = w;
    o.height = h;
    o.auto_frame = false;
    o.camera.target = target;
    o.camera.distance = distance;
    o.camera.yaw_rad = yaw;
    o.camera.pitch_rad = pitch;
    return o;
}

std::size_t changed_pixels(const Image& a, const Image& b, int threshold = 8) {
    require(a.px.size() == b.px.size(), "images of different sizes");
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.px.size(); i += 4) {
        int d = 0;
        for (std::size_t k = 0; k < 3; ++k) d = std::max(d, std::abs(int(a.px[i + k]) - int(b.px[i + k])));
        n += d > threshold;
    }
    return n;
}

struct Blob {
    std::size_t count = 0;
    double x = 0.0, y = 0.0;
};

template <typename Match>
Blob find_pixels(const Image& image, Match&& match) {
    Blob b;
    for (uint32_t y = 0; y < image.h; ++y) {
        for (uint32_t x = 0; x < image.w; ++x) {
            const uint8_t* p = image.at(x, y);
            if (!match(int(p[0]), int(p[1]), int(p[2]))) continue;
            ++b.count;
            b.x += x;
            b.y += y;
        }
    }
    if (b.count > 0) {
        b.x /= static_cast<double>(b.count);
        b.y /= static_cast<double>(b.count);
    }
    return b;
}

bool is_red(int r, int g, int b) { return r > g + 45 && r > b + 45; }
bool is_blue(int r, int g, int b) { return b > r + 45 && b > g + 80; }

struct MeshBuilder {
    std::vector<Vec3f> pos, nrm, col;
    std::vector<uint32_t> ind;

    MeshBuilder& box(Vec3f c, Vec3f half, Vec3f color) {
        for (int axis = 0; axis < 3; ++axis) {
            for (float side : {-1.0f, 1.0f}) {
                const auto corner = [&](float a, float b) {
                    std::array<float, 3> v{};
                    v[axis] = side;
                    v[(axis + 1) % 3] = a * side;
                    v[(axis + 2) % 3] = b;
                    return Vec3f{c.x + v[0] * half.x, c.y + v[1] * half.y, c.z + v[2] * half.z};
                };
                const auto first = static_cast<uint32_t>(pos.size());
                for (auto [a, b] : {std::pair{-1.0f, -1.0f}, {1.0f, -1.0f}, {1.0f, 1.0f}, {-1.0f, 1.0f}}) {
                    pos.push_back(corner(a, b));
                    nrm.push_back({axis == 0 ? side : 0.0f, axis == 1 ? side : 0.0f, axis == 2 ? side : 0.0f});
                    col.push_back(color);
                }
                for (uint32_t k : {0u, 1u, 2u, 0u, 2u, 3u}) ind.push_back(first + k);
            }
        }
        return *this;
    }

    std::shared_ptr<PolyMesh> build() const {
        auto mesh = std::make_shared<PolyMesh>();
        mesh->positions = std::make_shared<std::vector<Vec3f>>(pos);
        mesh->normals = std::make_shared<std::vector<Vec3f>>(nrm);
        mesh->colors = std::make_shared<std::vector<Vec3f>>(col);
        mesh->indices = std::make_shared<std::vector<uint32_t>>(ind);
        mesh->material_name = "TestBoxes";
        return mesh;
    }
};

std::shared_ptr<Heightfield> flat_ground(float size = 200.0f, uint32_t cells = 33) {
    auto hf = std::make_shared<Heightfield>();
    hf->width = hf->height = cells;
    hf->world_size_x = hf->world_size_z = size;
    hf->set_layer("height", std::vector<float>(static_cast<std::size_t>(cells) * cells, 10.0f));
    return hf;
}

BuildingSpec building(uint32_t id, Vec3f center, uint32_t floors, BuildingZone zone) {
    BuildingSpec b;
    b.id = id;
    b.zone = zone;
    b.center = center;
    b.floors = floors;
    b.width_m = 18.0f;
    b.depth_m = 14.0f;
    return b;
}

const std::array<RenderBackend, 2>& backends() {
    static const std::array<RenderBackend, 2> list{RenderBackend::NativeVulkan, RenderBackend::Cyveyl};
    return list;
}

const char* label(RenderBackend b) { return b == RenderBackend::Cyveyl ? "cyveyl" : "native"; }

bool available(RenderBackend b) { return b != RenderBackend::Cyveyl || Vulkan3DRenderer::is_cyveyl_available(); }

// Reads the exported scene back with its node transforms, as an importer does.
PolyMesh glb_scene(const GeometryContainer& geo, std::size_t* bytes = nullptr) {
    const auto dir = std::filesystem::temp_directory_path() / "seedxel_viewport_tests";
    std::filesystem::create_directories(dir);
    const auto path = dir / "scene.glb";
    std::size_t vertices = 0, triangles = 0;
    std::string error;
    require(Vulkan3DRenderer::export_scene_glb(geo, session().eval_context(), path_to_utf8(path), 1, &vertices, &triangles, &error),
            "export_scene_glb: " + error);
    PolyMesh mesh;
    require(io::read_mesh_universal(path_to_utf8(path), mesh, &error), "reading the exported scene: " + error);
    require(mesh.triangle_count() == triangles, "the GLB holds another triangle count than announced");
    if (bytes) *bytes = static_cast<std::size_t>(std::filesystem::file_size(path));
    return mesh;
}

std::size_t glb_triangles(const GeometryContainer& geo, std::vector<float>* bounds = nullptr) {
    const PolyMesh mesh = glb_scene(geo);
    if (bounds) {
        Bounds3f b;
        for (const Vec3f& p : *mesh.positions) b.expand(p);
        *bounds = {b.min_pt.x, b.min_pt.y, b.min_pt.z, b.max_pt.x, b.max_pt.y, b.max_pt.z};
    }
    return mesh.triangle_count();
}

// ---------------------------------------------------------------------------------------------------------------

void double_init_keeps_the_device() {
    mcp::Session& s = session();
    const auto device = s.gpu().shared_device();
    GeometryContainer geo;
    geo.heightfield = flat_ground();
    const auto opts = view(RenderBackend::NativeVulkan, {100, 10, 100}, 150, 0.6f, 0.6f, 128, 96);
    const Image before = render(geo, opts);
    for (int i = 0; i < 3; ++i) require(s.init_gpu(), "repeated init_gpu failed");
    require(s.gpu().shared_device() == device, "a second init_gpu replaced the device");
    require(changed_pixels(before, render(geo, opts), 0) == 0, "the image changed after a second init_gpu");

    mcp::Session other;
    require(other.init_gpu() && other.init_gpu(), "init_gpu twice on a second session");
    const auto node = other.graph().add_node("terrain.generate_gpu", other.registry());
    other.graph().set_output_node(node);
    require(other.cook().ok, "cook after a double init");
}

void both_backends_show_the_same_side() {
    GeometryContainer geo;
    geo.mesh = MeshBuilder{}.box({-20, 5, 0}, {5, 5, 5}, {0.9f, 0.03f, 0.03f}).box({20, 5, 0}, {5, 5, 5}, {0.03f, 0.05f, 0.9f})
                   .box({0, -1, 0}, {40, 1, 40}, {0.4f, 0.4f, 0.4f}).build();
    std::array<Blob, 2> red, blue;
    for (std::size_t i = 0; i < 2; ++i) {
        if (!available(backends()[i])) return;
        const Image im = render(geo, view(backends()[i], {0, 2, 0}, 90, 0.35f, 0.5f), std::string("sides_") + label(backends()[i]));
        red[i] = find_pixels(im, is_red);
        blue[i] = find_pixels(im, is_blue);
        require(red[i].count > 100 && blue[i].count > 100, std::string(label(backends()[i])) + " does not show both boxes");
    }
    require(std::abs(red[0].x - blue[0].x) > 40.0, "the test view does not separate the boxes");
    require(std::abs(red[0].x - red[1].x) < 8.0 && std::abs(red[0].y - red[1].y) < 8.0, "red box: the backends disagree");
    require(std::abs(blue[0].x - blue[1].x) < 8.0 && std::abs(blue[0].y - blue[1].y) < 8.0, "blue box: the backends disagree");
}

// A driver reset takes the device away from every program: the next image must come from a new one.
void a_lost_device_is_replaced() {
    if (!available(RenderBackend::Cyveyl)) return;
    GeometryContainer geo;
    geo.mesh = MeshBuilder{}.box({-20, 5, 0}, {5, 5, 5}, {0.9f, 0.03f, 0.03f}).box({0, -1, 0}, {40, 1, 40}, {0.4f, 0.4f, 0.4f}).build();
    const auto opts = view(RenderBackend::Cyveyl, {0, 2, 0}, 90, 0.35f, 0.5f);
    const Image before = render(geo, opts, "before_the_loss");
    detail::lose_cyveyl_device_for_testing();
    const auto other = view(RenderBackend::Cyveyl, {0, 2, 0}, 90, 0.36f, 0.5f);
    require(find_pixels(render(geo, other, "after_the_loss"), is_red).count > 100, "the image after the loss is empty");
    const Image after = render(geo, opts);
    require(changed_pixels(before, after) < before.px.size() / 4u / 100u, "the new device draws another image");
}

void any_vertex_change_refreshes_the_view() {
    MeshBuilder mb;
    mb.box({0, -1, 0}, {40, 1, 40}, {0.4f, 0.4f, 0.4f});
    for (int i = 0; i < 400; ++i) mb.box({float(i % 20) * 3.0f - 30.0f, 1, float(i / 20) * 3.0f - 30.0f}, {1, 1, 1}, {0.4f, 0.4f, 0.4f});
    GeometryContainer a;
    a.mesh = mb.build();
    for (std::size_t v = 24u + 24u * 210u; v < 24u + 24u * 211u; ++v) mb.pos[v].y += 9.0f; // one box out of 400
    GeometryContainer b;
    b.mesh = mb.build();
    for (RenderBackend backend : backends()) {
        if (!available(backend)) continue;
        const auto opts = view(backend, {0, 2, 0}, 90, 0.7f, 0.5f);
        const Image first = render(a, opts), again = render(a, opts), moved = render(b, opts);
        require(again.stats.cache_hit && again.stats.scene_cache_hit, "an unchanged scene must be reused");
        require(!moved.stats.cache_hit, "a changed scene must not be reused");
        require(changed_pixels(first, again) == 0, "a cached frame differs");
        require(changed_pixels(first, moved) > 60, std::string(label(backend)) + " shows the previous scene");
    }
}

void tiny_images_are_not_sheared() {
    GeometryContainer geo;
    geo.mesh = MeshBuilder{}.box({0, 8, 0}, {3, 8, 3}, {0.9f, 0.03f, 0.03f}).box({0, -1, 0}, {40, 1, 40}, {0.4f, 0.4f, 0.4f}).build();
    for (RenderBackend backend : backends()) {
        if (!available(backend)) continue;
        const Image big = render(geo, view(backend, {0, 6, 0}, 60, 0.0f, 0.3f, 200, 150));
        const Image tiny = render(geo, view(backend, {0, 6, 0}, 60, 0.0f, 0.3f, 40, 30));
        double error = 0.0;
        for (uint32_t y = 0; y < 30; ++y) {
            for (uint32_t x = 0; x < 40; ++x) {
                for (int k = 0; k < 3; ++k) {
                    int sum = 0;
                    for (uint32_t j = 0; j < 25; ++j) sum += big.at(x * 5 + j % 5, y * 5 + j / 5)[k];
                    error += std::abs(sum / 25 - int(tiny.at(x, y)[k]));
                }
            }
        }
        error /= 40.0 * 30.0 * 3.0;
        double top = 0.0, bottom = 0.0, top_count = 0.0, bottom_count = 0.0;
        for (uint32_t y = 0; y < 30; ++y) {
            for (uint32_t x = 0; x < 40; ++x) {
                const uint8_t* p = tiny.at(x, y);
                if (!is_red(p[0], p[1], p[2])) continue;
                (y < 15 ? top : bottom) += x;
                (y < 15 ? top_count : bottom_count) += 1.0;
            }
        }
        require(top_count > 4.0 && bottom_count > 4.0 && std::abs(top / top_count - bottom / bottom_count) < 1.5,
                std::string(label(backend)) + ": the vertical post leans");
        require(error < 10.0, std::string(label(backend)) + " 40x30 differs from a reduced 200x150 by " + std::to_string(error));
    }
}

void destroyed_buildings_vanish_everywhere() {
    const auto city_of = [](std::vector<BuildingSpec> list) {
        auto city = std::make_shared<CityLayout>();
        city->buildings = std::move(list);
        GeometryContainer geo;
        geo.heightfield = flat_ground();
        geo.city = city;
        return geo;
    };
    for (BuildingZone zone : {BuildingZone::Downtown, BuildingZone::Residential, BuildingZone::Historic, BuildingZone::Industrial}) {
        std::vector<BuildingSpec> pair{building(0, {70, 10, 100}, 4, zone), building(1, {130, 10, 100}, 9, zone)};
        const GeometryContainer whole = city_of(pair), alone = city_of({pair[0]});
        pair[1].is_destroyed = true;
        const GeometryContainer ruined = city_of(pair);
        const std::string id = std::to_string(int(zone));
        for (RenderBackend backend : backends()) {
            if (!available(backend) || (backend == RenderBackend::Cyveyl && zone != BuildingZone::Downtown)) continue;
            for (float section : {0.0f, 7.0f}) {
                auto opts = view(backend, {100, 14, 100}, 130, 0.8f, 0.5f);
                opts.section_height_m = section;
                const std::string name = std::string(label(backend)) + "_" + id + (section > 0.0f ? "_section" : "");
                const Image full = render(whole, opts, "intact_" + name), gone = render(ruined, opts, "destroyed_" + name);
                require(changed_pixels(full, gone) > 500, name + ": the building is not visible before its destruction");
                require(changed_pixels(gone, render(alone, opts), backend == RenderBackend::Cyveyl ? 8 : 0) == 0,
                        name + ": something of the destroyed building or of its shadow is left");
            }
        }
        const auto hash = [](const GeometryContainer& geo) {
            return detail::acquire_scene_mesh(geo, session().eval_context(), {})->content_hash;
        };
        require(hash(ruined) == hash(alone) && hash(ruined) != hash(whole), "the scene keeps geometry of the destroyed building");
        require(glb_triangles(ruined) == glb_triangles(alone), "the GLB export keeps the destroyed building");
    }
}

InstanceSet prototype_row(std::vector<std::string> categories) {
    InstanceSet set;
    for (uint32_t i = 0; i < categories.size(); ++i) {
        InstancePrototype p;
        p.id = 10u + i;
        p.name = categories[i] + "_test";
        p.category = categories[i];
        p.mesh = MeshBuilder{}.box({0, 4, 0}, {0.6f, 4, 0.6f}, {0.9f, 0.03f, 0.03f}).build();
        set.prototypes.push_back(p);
        set.positions.push_back({float(i) * 12.0f - 24.0f, 0, 0});
        set.normals.push_back({0, 1, 0});
        set.yaw_radians.push_back(0.0f);
        set.scales.push_back(1.0f);
        set.prototype_ids.push_back(p.id);
        set.health.push_back(1.0f);
    }
    return set;
}

void prototype_meshes_are_drawn_and_exported() {
    const std::vector<std::string> categories{"dead_tree", "stump", "fallen_log", "traffic_light", "road_sign"};
    const auto with = [](InstanceSet set) {
        GeometryContainer geo;
        geo.mesh = MeshBuilder{}.box({0, -1, 0}, {50, 1, 50}, {0.4f, 0.4f, 0.4f}).build();
        geo.instances = std::make_shared<InstanceSet>(std::move(set));
        return geo;
    };
    const std::size_t ground = 12u;
    for (std::size_t i = 0; i < categories.size(); ++i) {
        const GeometryContainer geo = with(prototype_row({categories[i]}));
        for (RenderBackend backend : backends()) {
            if (!available(backend)) continue;
            const Image im = render(geo, view(backend, {-24, 4, 0}, 40, 0.3f, 0.3f));
            require(find_pixels(im, is_red).count > 200, categories[i] + " is not drawn by " + label(backend));
        }
        std::vector<float> bounds;
        require(glb_triangles(geo, &bounds) == ground + 12u, categories[i] + " is not exported");
        require(std::abs(bounds[4] - 8.0f) < 0.01f, categories[i] + " has the wrong height in the GLB");
    }

    // A quarter turn about local Z lays the 8 m post down, stretched twice along its own axis.
    InstanceSet lying = prototype_row({"fallen_log"});
    lying.scales3 = {{1.0f, 2.0f, 1.0f}};
    lying.tilts_rad = {{0.0f, 0.0f, 1.5707963f}};
    const GeometryContainer geo = with(lying);
    std::vector<float> bounds;
    glb_triangles(geo, &bounds);
    require(bounds[4] < 0.7f, "the tilted instance still stands in the GLB");

    // Every rotation at once, against the documented order: scale, lean about X, lean about Z, yaw.
    InstanceSet posed = prototype_row({"fallen_log"});
    const Vec3f scale{1.5f, 0.8f, 2.0f}, tilt{0.4f, 0.0f, -0.7f};
    const float yaw = 0.9f;
    posed.scales3 = {scale};
    posed.tilts_rad = {tilt};
    posed.yaw_radians = {yaw};
    const Vec3f at = posed.positions[0];
    const PolyMesh written = glb_scene(with(posed));
    for (const Vec3f& local : {Vec3f{0.6f, 8.0f, 0.6f}, Vec3f{-0.6f, 8.0f, 0.6f}, Vec3f{0.6f, 0.0f, -0.6f}}) {
        Vec3f p{local.x * scale.x, local.y * scale.y, local.z * scale.z};
        p = {p.x, p.y * std::cos(tilt.x) - p.z * std::sin(tilt.x), p.y * std::sin(tilt.x) + p.z * std::cos(tilt.x)};
        p = {p.x * std::cos(tilt.z) - p.y * std::sin(tilt.z), p.x * std::sin(tilt.z) + p.y * std::cos(tilt.z), p.z};
        p = Vec3f{p.x * std::cos(yaw) - p.z * std::sin(yaw), p.y, p.x * std::sin(yaw) + p.z * std::cos(yaw)} + at;
        float nearest = 1e9f;
        for (const Vec3f& q : *written.positions) nearest = std::min(nearest, std::hypot(q.x - p.x, q.y - p.y, q.z - p.z));
        require(nearest < 0.01f, "the pose of an instance differs in the GLB by " + std::to_string(nearest) + " m");
    }

    // A forest stores its plants once.
    InstanceSet row = prototype_row({"tree"}), forest = row;
    for (int i = 1; i < 2000; ++i) {
        forest.positions.push_back({static_cast<float>(i % 50) * 3.0f, 0.0f, static_cast<float>(i / 50) * 3.0f});
        forest.prototype_ids.push_back(row.prototype_ids[0]);
        forest.scales.push_back(1.0f);
        forest.yaw_radians.push_back(static_cast<float>(i) * 0.1f);
    }
    std::size_t one = 0, many = 0;
    const std::size_t single = glb_scene(with(row), &one).triangle_count();
    require(glb_scene(with(forest), &many).triangle_count() == ground + (single - ground) * 2000u, "plants are missing in the exported forest");
    require(many < one + 2000u * 200u, "2000 plants take " + std::to_string(many) + " bytes in the GLB");
    std::array<Blob, 2> blobs;
    for (std::size_t i = 0; i < 2; ++i) {
        if (!available(backends()[i])) continue;
        const Image im = render(geo, view(backends()[i], {-24, 1, 0}, 60, 1.5707963f, 0.9f), std::string("tilt_") + label(backends()[i]));
        uint32_t x0 = im.w, x1 = 0, y0 = im.h, y1 = 0;
        for (uint32_t y = 0; y < im.h; ++y) {
            for (uint32_t x = 0; x < im.w; ++x) {
                const uint8_t* p = im.at(x, y);
                if (!is_red(p[0], p[1], p[2])) continue;
                x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = std::max(y1, y);
            }
        }
        require(x1 > x0 && std::max(x1 - x0, y1 - y0) > 5u * std::min(x1 - x0, y1 - y0),
                std::string(label(backends()[i])) + " does not lay the stretched log down");
        blobs[i] = find_pixels(im, is_red);
    }
    if (available(RenderBackend::Cyveyl)) {
        require(std::abs(blobs[0].x - blobs[1].x) < 6.0 && std::abs(blobs[0].y - blobs[1].y) < 6.0, "the log falls to different sides");
    }
}

void trees_outside_the_view_cast_shadows() {
    GeometryContainer geo;
    geo.mesh = MeshBuilder{}.box({0, -1, 0}, {80, 1, 80}, {0.5f, 0.5f, 0.5f}).build();
    const auto opts = view(RenderBackend::NativeVulkan, {0, 0, 0}, 14, 0.0f, 1.5f);
    const Image bare = render(geo, opts);
    InstanceSet set = prototype_row({"road_sign"});
    set.positions[0] = {0.54f / 0.74f * 40.0f, 0.0f, 0.40f / 0.74f * 40.0f}; // towards the sun, out of the picture
    set.scales3 = {{4.0f, 7.0f, 4.0f}};
    geo.instances = std::make_shared<InstanceSet>(set);
    const Image shaded = render(geo, opts, "offscreen_shadow");
    require(find_pixels(shaded, is_red).count == 0, "the post must stay outside the view");
    require(shaded.stats.instances_visible == 0 && shaded.stats.instances_in_shadow_views > 0, "culling statistics");
    require(changed_pixels(bare, shaded, 20) > 1000, "a post outside the view casts no shadow");
}

void wind_moves_plants_only() {
    GeometryContainer geo;
    geo.mesh = MeshBuilder{}.box({0, -1, 0}, {50, 1, 50}, {0.4f, 0.4f, 0.4f}).build();
    const auto moved = [&](const char* category, float strength) {
        geo.instances = std::make_shared<InstanceSet>(prototype_row({category}));
        auto opts = view(RenderBackend::NativeVulkan, {-24, 5, 0}, 20, 1.57f, 0.2f);
        opts.wind_strength = strength;
        opts.wind_time_s = 0.0f;
        const Image a = render(geo, opts);
        opts.wind_time_s = 1.3f;
        return changed_pixels(a, render(geo, opts));
    };
    require(moved("canopy_tree", 0.0f) == 0, "a tree moves without wind");
    require(moved("canopy_tree", 1.0f) > 50, "a tree does not move in the wind");
    require(moved("road_sign", 1.0f) == 0, "a road sign moves in the wind");
}

void distant_instances_use_simpler_meshes() {
    MeshBuilder fine;
    for (int i = 0; i < 400; ++i) fine.box({float(i % 7) * 0.4f, float(i) * 0.02f, float(i % 5) * 0.4f}, {0.3f, 0.3f, 0.3f}, {0.2f, 0.4f, 0.1f});
    InstanceSet set = prototype_row({"canopy_tree"});
    set.prototypes[0].mesh = fine.build();
    set.positions[0] = {0, 0, 0};
    GeometryContainer geo;
    geo.instances = std::make_shared<InstanceSet>(set);
    const Image near_view = render(geo, view(RenderBackend::NativeVulkan, {0, 4, 0}, 14, 0.4f, 0.4f));
    const Image far_view = render(geo, view(RenderBackend::NativeVulkan, {0, 4, 0}, 700, 0.4f, 0.4f));
    require(near_view.stats.instances_visible == 1 && far_view.stats.instances_visible == 1, "the tree is visible in both views");
    require(far_view.stats.triangles * 2u < near_view.stats.triangles, "the far tree keeps its full detail: " +
            std::to_string(far_view.stats.triangles) + " / " + std::to_string(near_view.stats.triangles));
}

void cyveyl_facades_and_roads_have_their_markings() {
    if (!available(RenderBackend::Cyveyl)) return;
    auto city = std::make_shared<CityLayout>();
    city->buildings = {building(0, {100, 10, 60}, 6, BuildingZone::Commercial)};
    auto roads = std::make_shared<CurveNetwork>();
    roads->nodes.resize(2);
    roads->nodes[0].position = {20, 10, 100};
    roads->nodes[1].position = {180, 10, 100};
    CurveEdge edge;
    edge.start_node = 0;
    edge.end_node = 1;
    for (int i = 0; i <= 16; ++i) edge.samples.push_back({20.0f + 10.0f * float(i), 10, 100});
    roads->edges = {edge};
    GeometryContainer geo;
    geo.heightfield = flat_ground();
    geo.city = city;
    geo.curves = roads;
    for (RenderBackend backend : backends()) {
        auto opts = view(backend, {100, 10, 100}, 40, 1.5707963f, 1.1f, 480, 360);
        const Image road = render(geo, opts, std::string("road_") + label(backend));
        const Blob yellow = find_pixels(road, [](int r, int g, int b) { return r > b + 40 && g > b + 20 && r > 110; });
        require(yellow.count > 60, std::string(label(backend)) + ": no yellow centre line (" + std::to_string(yellow.count) + ")");

        opts = view(backend, {100, 20, 67}, 38, 1.5707963f, 0.05f, 480, 360);
        render(geo, opts, std::string("facade_day_") + label(backend));
        opts.time_of_day = 2;
        const Image night = render(geo, opts, std::string("facade_night_") + label(backend));
        const Blob lit = find_pixels(night, [](int r, int g, int b) { return r > 150 && g > 90 && r > b + 25; });
        require(lit.count > 400 && lit.count < 60000, std::string(label(backend)) + ": no lit windows at night (" + std::to_string(lit.count) + ")");
    }
}

void section_opens_the_storeys() {
    BuildingSpec b = building(0, {100, 10, 100}, 5, BuildingZone::Residential);
    for (uint32_t f = 0; f < b.floors; ++f) {
        FloorPlan plan;
        plan.floor_index = f;
        plan.elevation_y = b.center.y + static_cast<float>(f) * b.floor_height_m;
        RoomSpec room;
        room.floor_index = f;
        room.min_x = -8.5f; room.max_x = 8.5f; room.min_z = -6.5f; room.max_z = 6.5f;
        for (int i = 0; i < 4; ++i) {
            room.furniture.push_back({i % 2 ? "bed" : "table", {float(i) * 4.0f - 6.0f, 0.0f, 1.0f}, 0.0f, {1.8f, 0.7f, 1.8f}});
        }
        room.furniture.push_back({"lamp", {0.0f, 0.0f, -3.0f}, 0.0f, {0.4f, 1.6f, 0.4f}});
        plan.rooms.push_back(room);
        b.floorplans.push_back(plan);
    }
    const auto scene_of = [](const BuildingSpec& spec, float section) {
        auto city = std::make_shared<CityLayout>();
        city->buildings = {spec};
        GeometryContainer geo;
        geo.heightfield = flat_ground();
        geo.city = city;
        detail::SceneBuildOptions options;
        options.section_height_m = section;
        return detail::acquire_scene_mesh(geo, session().eval_context(), options);
    };
    const auto whole = scene_of(b, 0.0f), cut = scene_of(b, 5.5f);
    require(whole->bounds.max_pt.y > 25.0f, "the whole building keeps its height");
    for (const auto& v : cut->verts) require(v.py <= 15.5f + 1e-3f, "geometry above the section plane");
    BuildingSpec empty = b;
    for (auto& plan : empty.floorplans) for (auto& room : plan.rooms) room.furniture.clear();
    const auto cut_walls = std::count_if(cut->verts.begin(), cut->verts.end(), [](const auto& v) {
        return std::abs(v.py - 15.5f) < 1e-3f && std::max(std::abs(v.px - 100.0f), std::abs(v.pz - 100.0f)) > 6.0f;
    });
    require(cut_walls >= 16, "the walls of the open storey are missing");
    require(scene_of(empty, 5.5f)->inds.size() < cut->inds.size(), "furniture is missing from the section");
    require(scene_of(empty, 0.0f)->content_hash == whole->content_hash, "interiors must stay out of the closed building");

    auto city = std::make_shared<CityLayout>();
    city->buildings = {b};
    GeometryContainer geo;
    geo.heightfield = flat_ground();
    geo.city = city;
    for (RenderBackend backend : backends()) {
        if (!available(backend)) continue;
        auto opts = view(backend, {100, 12, 100}, 32, 0.9f, 1.0f, 480, 360);
        opts.section_height_m = 5.5f;
        render(geo, opts, std::string("section_day_") + label(backend));
        opts.time_of_day = 2;
        const Image night = render(geo, opts, std::string("section_night_") + label(backend));
        const auto warm = find_pixels(night, [](int r, int g, int bl) { return r > 90 && r > bl + 20 && r >= g; });
        require(warm.count > 2000, std::string(label(backend)) + ": the lamps do not light the rooms (" + std::to_string(warm.count) + ")");
    }
}

void generated_city_opens_at_a_height() {
    mcp::Session s;
    require(s.init_gpu(), "init_gpu");
    s.create_city_demo_graph();
    const auto cooked = s.cook();
    require(cooked.ok && cooked.output.city, "city demo cook");
    const BuildingSpec* tallest = nullptr;
    for (const auto& b : cooked.output.city->buildings) {
        if (b.civic_kind == CivicLandmarkKind::None && !b.floorplans.empty() && (!tallest || b.floors > tallest->floors)) tallest = &b;
    }
    require(tallest != nullptr, "the city has floor plans");
    GeometryContainer geo = cooked.output;
    auto single = std::make_shared<CityLayout>(*geo.city);
    single->buildings = {*tallest};
    geo.city = single;
    geo.instances = nullptr;
    geo.mesh = nullptr;
    for (RenderBackend backend : backends()) {
        if (!available(backend)) continue;
        const Vec3f& c = tallest->center;
        auto opts = view(backend, {c.x, c.y + 5.0f, c.z}, 1.6f * std::max(tallest->width_m, tallest->depth_m), 0.9f, 1.0f, 640, 480);
        const Image closed = render(geo, opts, std::string("city_closed_") + label(backend));
        opts.section_height_m = 5.0f;
        const Image open = render(geo, opts, std::string("city_section_") + label(backend));
        require(changed_pixels(closed, open) > 20000, std::string(label(backend)) + ": the section shows nothing new");
        opts.time_of_day = 2;
        render(geo, opts, std::string("city_section_night_") + label(backend));
    }
}

void rebuilds_release_video_memory() {
#ifdef _WIN32
    if (!available(RenderBackend::Cyveyl)) return;
    IDXGIFactory1* factory = nullptr;
    require(SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))), "DXGI factory");
    const auto used = [&] {
        uint64_t total = 0;
        IDXGIAdapter1* adapter = nullptr;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; ++i) {
            IDXGIAdapter3* adapter3 = nullptr;
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter3)))) {
                if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) total += info.CurrentUsage;
                adapter3->Release();
            }
            adapter->Release();
        }
        return total;
    };
    GeometryContainer geo;
    const auto rebuild = [&](int i) {
        auto hf = flat_ground();
        std::vector<float> h(33u * 33u, 10.0f);
        h[500] += static_cast<float>(i);
        hf->set_layer("height", h);
        geo.heightfield = hf;
        const Image im = render(geo, view(RenderBackend::Cyveyl, {100, 10, 100}, 150, 0.6f, 0.6f, 64, 64));
        require(!im.stats.cache_hit, "every terrain is a new scene");
    };
    for (int i = 1; i <= 4; ++i) rebuild(i);
    const uint64_t before = used();
    for (int i = 5; i <= 20; ++i) rebuild(i);
    const uint64_t after = used();
    factory->Release();
    require(after < before + 12'000'000u, "16 rebuilds keep " + std::to_string((after - std::min(before, after)) / 1000000u) + " MB");
#endif
}

void device_image_matches_the_downloaded_one() {
    GeometryContainer geo;
    geo.mesh = MeshBuilder{}.box({0, 8, 0}, {3, 8, 3}, {0.9f, 0.03f, 0.03f}).build();
    const auto opts = view(RenderBackend::NativeVulkan, {0, 6, 0}, 60, 0.4f, 0.3f, 96, 64);
    const Image host = render(geo, opts);
    const auto device = session().gpu().shared_device();
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ci.extent = {96, 64, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation memory = nullptr;
    require(vmaCreateImage(device->allocator, &ci, &ai, &image, &memory, nullptr) == VK_SUCCESS, "test image");
    const Render3DStats stats = Vulkan3DRenderer::render_scene_to_image(geo, session().eval_context(), opts, image);

    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = 96u * 64u * 4u;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation host_memory = nullptr;
    VmaAllocationInfo mapped{};
    require(vmaCreateBuffer(device->allocator, &bi, &ai, &buffer, &host_memory, &mapped) == VK_SUCCESS, "test buffer");
    std::string error;
    const bool copied = device->run_commands([&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        device->vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {96, 64, 1};
        device->vk.vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &region);
    }, nullptr, &error);
    vmaInvalidateAllocation(device->allocator, host_memory, 0, VK_WHOLE_SIZE);
    const bool same = copied && std::memcmp(mapped.pMappedData, host.px.data(), host.px.size()) == 0;
    vmaDestroyBuffer(device->allocator, buffer, host_memory);
    vmaDestroyImage(device->allocator, image, memory);
    require(stats.ok, "render_scene_to_image: " + stats.error);
    require(copied, "copy: " + error);
    require(same, "the image written on the device differs from the downloaded one");
}

GeometryContainer city_of(std::vector<BuildingSpec> buildings) {
    auto city = std::make_shared<CityLayout>();
    city->buildings = std::move(buildings);
    GeometryContainer geo;
    geo.city = city;
    return geo;
}

std::shared_ptr<const detail::SceneMesh> scene_mesh(const GeometryContainer& geo, float section = 0.0f) {
    detail::SceneBuildOptions options;
    options.section_height_m = section;
    return detail::acquire_scene_mesh(geo, session().eval_context(), options);
}

void buildings_follow_their_tiers() {
    // An L on two storeys carries a narrower tower: nothing stands in the notch, and the top is as wide as its own tier.
    BuildingSpec b = building(3, {200, 10, 200}, 6, BuildingZone::Commercial);
    b.yaw_rad = 0.4f;
    b.roof_style = RoofStyle::FlatParapet;
    BuildingTier low, high;
    low.first_floor = 0;
    low.floor_count = 2;
    low.outline = {{-10, 0, -10}, {0, 0, -10}, {0, 0, 0}, {10, 0, 0}, {10, 0, 10}, {-10, 0, 10}};
    low.parts = {{-10, 10, 0, 10}, {-10, 0, -10, 0}};
    high.first_floor = 2;
    high.floor_count = 4;
    high.outline = {{-9, 0, 1}, {3, 0, 1}, {3, 0, 9}, {-9, 0, 9}};
    high.parts = {{-9, 3, 1, 9}};
    b.tiers = {low, high};
    const auto check = [&](const detail::SceneMesh& scene, const std::string& what) {
        const float c = std::cos(b.yaw_rad), s = std::sin(b.yaw_rad);
        const float terrace = 2.0f * b.floor_height_m + 1.5f; // above the parapet of the lower tier
        std::size_t upper = 0;
        for (const auto& v : scene.verts) {
            const float dx = v.px - b.center.x, dz = v.pz - b.center.z, y = v.py - b.center.y;
            const float x = dx * c + dz * s, z = -dx * s + dz * c;
            require(!(x > 0.6f && z < -0.6f), what + ": something stands in the notch of the L");
            if (y <= terrace) continue;
            ++upper;
            require(x > -9.6f && x < 3.6f && z > 0.4f && z < 9.6f, what + ": the upper storeys are wider than their tier");
        }
        require(upper > 20, what + ": the upper tier is missing");
    };
    const auto geo = city_of({b});
    check(*scene_mesh(geo), "closed");
    check(*scene_mesh(geo, 5.0f * b.floor_height_m + 1.0f), "section");

    auto opts = view(RenderBackend::NativeVulkan, {200, 18, 200}, 55, 0.9f, 0.7f, 480, 360);
    render(geo, opts, "tiers_native");
    if (available(RenderBackend::Cyveyl)) {
        opts.backend = RenderBackend::Cyveyl;
        render(geo, opts, "tiers_cyveyl");
    }
}

void a_meshed_city_is_drawn_once() {
    auto geo = city_of({building(0, {100, 0, 100}, 5, BuildingZone::Residential)});
    auto mesh = std::make_shared<PolyMesh>();
    mesh->positions = std::make_shared<std::vector<Vec3f>>(std::vector<Vec3f>{{95, 0, 95}, {105, 0, 95}, {100, 12, 100}});
    mesh->indices = std::make_shared<std::vector<uint32_t>>(std::vector<uint32_t>{0, 1, 2});
    const auto triangles = [&](const std::string& name) {
        auto named = std::make_shared<PolyMesh>(*mesh);
        named->material_name = name;
        geo.mesh = named;
        return scene_mesh(geo)->inds.size() / 3u;
    };
    require(triangles("SeedxelCity") == 1 && triangles("SeedxelModularKit_haussmann") == 1, "the buildings of the mesh are drawn a second time");
    require(triangles("SeedxelSdf") > 20, "an unrelated mesh must not hide the buildings");
}

void basements_stay_below_the_ground() {
    BuildingSpec b = building(0, {100, 20, 100}, 3, BuildingZone::Residential);
    b.has_attic = true;
    b.basement_floors = 1;
    const auto plan = [&](uint32_t index, float y) {
        FloorPlan p;
        p.floor_index = index;
        p.elevation_y = b.center.y + y;
        RoomSpec room;
        room.floor_index = index;
        room.min_x = -4.0f; room.max_x = 4.0f; room.min_z = -3.0f; room.max_z = 3.0f;
        room.furniture.push_back({"table", {0.0f, 0.0f, 0.0f}, 0.0f, {1.5f, 0.8f, 1.5f}});
        p.rooms.push_back(room);
        return p;
    };
    b.floorplans = {plan(0, 0.0f)};
    const float section = 1.9f;
    const auto without = scene_mesh(city_of({b}), section);
    b.floorplans.push_back(plan(4, -b.floor_height_m)); // storeys 0-2, attic 3, basement 4
    DoorSpec door;
    door.floor_index = 4;
    door.local_pos = {0.0f, -b.floor_height_m, 1.0f};
    b.interior_doors.push_back(door);
    const auto with = scene_mesh(city_of({b}), section);
    const auto above = [&](const detail::SceneMesh& s) {
        return std::count_if(s.verts.begin(), s.verts.end(), [&](const auto& v) { return v.py > b.center.y + 0.05f; });
    };
    require(with->inds.size() > without->inds.size(), "the basement is missing");
    require(above(*with) == above(*without), "the basement shows up above the ground floor");
}

void shutdown_without_a_device_is_harmless() {
    Vulkan3DRenderer::shutdown_backends(); // runs first: nothing has touched Vulkan yet
}

void saving_never_loses_the_previous_file() {
    namespace fs = std::filesystem;
    const auto stamp = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const fs::path folder = fs::temp_directory_path() / path_from_utf8("seedxel_\xC3\x89lan_\xE4\xB8\x96\xE7\x95\x8C_" + stamp);
    fs::create_directories(folder);
    const std::string file = path_to_utf8(folder / path_from_utf8("\xC3\x98rsted-\xE4\xBF\x9D.sxg"));
    std::string error;
    require(studio::write_file_atomic(file, "first", &error), "save: " + error);
    require(studio::write_file_atomic(file, "second", &error), "save again: " + error);
    require(studio::read_file(file) == "second", "the file does not hold the last version");
#ifdef _WIN32
    // Another program holds the file: the save fails, the file keeps its content and nothing is left behind.
    const HANDLE lock = CreateFileW(path_from_utf8(file).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    require(lock != INVALID_HANDLE_VALUE, "cannot lock the file");
    error.clear();
    const bool saved = studio::write_file_atomic(file, "third", &error);
    CloseHandle(lock);
    require(!saved && !error.empty(), "a refused save must say so");
#endif
    require(studio::read_file(file) == "second", "a refused save changed the file");
    require(std::distance(fs::directory_iterator(folder), fs::directory_iterator()) == 1, "a temporary file stays behind");
    const bool missing_folder = studio::write_file_atomic(path_to_utf8(folder / "no" / "such.sxg"), "x", &error);
    fs::remove_all(folder);
    require(!missing_folder, "saving in a missing folder must fail");
}

void links_can_be_removed_by_id() {
    auto& registry = session().registry();
    graph::Graph g;
    const auto a = g.add_node("terrain.generate_gpu", registry), b = g.add_node("terrain.erode_gpu", registry),
               c = g.add_node("terrain.erode_gpu", registry);
    std::string error;
    require(g.connect(a, 0, b, 0, &error) && g.connect(b, 0, c, 0, &error), "connect: " + error);
    const auto first = studio::make_link_id(b, 0), second = studio::make_link_id(c, 0);
    require(first != second && first != b && second != c, "ids of links and nodes must differ");
    require(studio::remove_link(g, first), "the link stays");
    require(g.links().size() == 1 && g.links()[0].to_node == c, "the wrong link went away");
    require(!studio::remove_link(g, first) && !studio::remove_link(g, a), "removing a missing link must do nothing");
}

void brush_strokes_reach_the_operator() {
    auto& s = session();
    graph::Graph g;
    const auto terrain = g.add_node("terrain.generate_gpu", s.registry());
    g.set_param(terrain, "width", int64_t{128});
    g.set_param(terrain, "height", int64_t{128});
    g.set_output_node(terrain);
    const auto node = studio::ensure_edit_node(g, s.registry(), "edit.paint_zone_mask", "Brush");
    require(node != terrain && g.output_node() == node, "the edit node must become the output");
    require(studio::ensure_edit_node(g, s.registry(), "edit.paint_zone_mask", "Brush") == node, "a second stroke must reuse the node");
    for (int i = 0; i < 3; ++i) {
        require(studio::append_to_json_list(g, node, "strokes_json", {{"x", 300.0f + 40.0f * i}, {"z", 300.0f}, {"radius", 45.0f}, {"zone", "Raise"}, {"strength", 1.0f}}), "stroke");
    }
    const auto before = g.cook(terrain, s.registry(), s.eval_context()), after = g.cook(node, s.registry(), s.eval_context());
    require(before.ok && after.ok && after.output.heightfield, "cook: " + before.error + after.error);
    std::string error;
    const auto low = graph::resolve_heightfield_cpu(*before.output.heightfield, "height", s.eval_context(), nullptr, &error);
    const auto high = graph::resolve_heightfield_cpu(*after.output.heightfield, "height", s.eval_context(), nullptr, &error);
    require(low && high && *low != *high, "the strokes change nothing");
    require(studio::pop_from_json_list(g, node, "strokes_json", 2) && studio::json_list(g, node, "strokes_json").size() == 1, "removing two strokes");
}

void clicks_land_on_the_terrain() {
    studio::TerrainHeights terrain;
    terrain.width = terrain.height = 129;
    terrain.size_x = terrain.size_z = 1024.0f;
    auto values = std::make_shared<std::vector<float>>(129u * 129u);
    for (uint32_t z = 0; z < 129; ++z) {
        for (uint32_t x = 0; x < 129; ++x) {
            (*values)[z * 129u + x] = 60.0f + 25.0f * std::sin(static_cast<float>(x) * 0.11f) * std::cos(static_cast<float>(z) * 0.09f);
        }
    }
    terrain.values = values;
    Camera3D camera;
    camera.target = {512.0f, 60.0f, 512.0f};
    const float aspect = 4.0f / 3.0f;
    const auto basis = studio::camera_basis(camera);
    int hits = 0;
    for (float v = 0.35f; v < 1.0f; v += 0.1f) {
        for (float u = 0.1f; u < 1.0f; u += 0.1f) {
            const auto hit = studio::pick_terrain(terrain, studio::pixel_ray(basis, u, v, aspect));
            if (!hit) continue;
            ++hits;
            require(std::abs(hit->y - terrain.at(hit->x, hit->z)) < 0.05f, "the point is not on the relief");
            const auto back = studio::project(basis, *hit, aspect);
            require(back && std::abs(back->x - u) < 1e-3f && std::abs(back->y - v) < 1e-3f, "the point is not under the pointer");
        }
    }
    require(hits > 40, "only " + std::to_string(hits) + " rays reach the terrain");

    // The renderer and the overlay share one projection: a small object shows up where project() says.
    auto cube = std::make_shared<PolyMesh>();
    const Vec3f at{560.0f, 80.0f, 470.0f};
    auto pos = std::make_shared<std::vector<Vec3f>>();
    for (int i = 0; i < 8; ++i) pos->push_back(at + Vec3f{i & 1 ? 9.0f : -9.0f, i & 2 ? 9.0f : -9.0f, i & 4 ? 9.0f : -9.0f});
    cube->positions = pos;
    cube->indices = std::make_shared<std::vector<uint32_t>>(std::vector<uint32_t>{
        0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5});
    auto away = std::make_shared<PolyMesh>(*cube);
    auto away_pos = std::make_shared<std::vector<Vec3f>>(*pos);
    for (auto& p : *away_pos) p.y += 5000.0f;
    away->positions = away_pos;
    GeometryContainer empty, geo;
    empty.mesh = away;
    geo.mesh = cube;
    for (RenderBackend backend : backends()) {
        if (!available(backend)) continue;
        Render3DOptions o;
        o.width = 320;
        o.height = 240;
        o.auto_frame = false;
        o.enable_shadows = false;
        o.backend = backend;
        const Image without = render(empty, o), with = render(geo, o, std::string("pick_") + label(backend));
        double sum_x = 0, sum_y = 0, n = 0;
        for (uint32_t y = 0; y < o.height; ++y) {
            for (uint32_t x = 0; x < o.width; ++x) {
                const uint8_t *a = with.at(x, y), *b = without.at(x, y);
                if (std::abs(a[0] - b[0]) + std::abs(a[1] - b[1]) + std::abs(a[2] - b[2]) < 24) continue;
                sum_x += x + 0.5;
                sum_y += y + 0.5;
                ++n;
            }
        }
        require(n > 20, std::string(label(backend)) + ": the cube is not visible");
        const auto expected = studio::project(studio::camera_basis(o.camera), at, aspect);
        require(expected && std::abs(sum_x / n - expected->x * 320.0) < 4.0 && std::abs(sum_y / n - expected->y * 240.0) < 4.0,
                std::string(label(backend)) + ": the overlay is not where the renderer draws");
    }
}

void timeline_poses_every_piece() {
    auto& s = session();
    graph::Graph g;
    const auto node = g.add_node("physics.fracture_and_destroy", s.registry());
    g.set_output_node(node);
    const auto report = g.cook(node, s.registry(), s.eval_context());
    require(report.ok && report.output.destruction && report.output.mesh, "cook: " + report.error);
    const auto& scene = *report.output.destruction;
    const uint32_t frames = studio::destruction_frame_count(scene);
    require(frames > 10, "no baked frames");
    const auto first = studio::destruction_frame_mesh(scene, 0), last = studio::destruction_frame_mesh(scene, frames - 1u);
    require(first && last && first->positions->size() == last->positions->size(), "frame meshes");
    const auto distance = [](const Vec3f& a, const Vec3f& b) { return std::hypot(a.x - b.x, a.y - b.y, a.z - b.z); };
    std::size_t vertex = 0, moved = 0;
    for (std::size_t p = 0; p < scene.pieces.size(); ++p) {
        const auto& piece = scene.pieces[p];
        if (piece.local_positions.empty()) continue;
        const Vec3f a = (*first->positions)[vertex], b = (*last->positions)[vertex];
        const Vec3f expected = piece.final_pos + studio::rotate_xyz(piece.local_positions[0], piece.final_rot_rad);
        require(distance(b, expected) < 0.35f, "piece " + std::to_string(p) + " does not end where the simulation left it");
        moved += distance(a, b) > 0.5f ? 1u : 0u;
        vertex += piece.local_positions.size();
    }
    require(moved > scene.pieces.size() / 20u, "nothing moves between the first and the last frame");

    // A neighbour in the same mesh stays while the pieces fly.
    PolyMesh output = *scene.baked_ruins_mesh;
    auto pos = std::make_shared<std::vector<Vec3f>>(std::vector<Vec3f>{{90, 0, 90}, {95, 0, 90}, {90, 5, 90}});
    auto idx = std::make_shared<std::vector<uint32_t>>(std::vector<uint32_t>{0, 1, 2});
    pos->insert(pos->end(), output.positions->begin(), output.positions->end());
    for (uint32_t i : *output.indices) idx->push_back(i + 3u);
    output.positions = pos;
    output.indices = idx;
    output.normals = nullptr;
    output.uvs = nullptr;
    output.colors = nullptr;
    const auto with = studio::destruction_frame_mesh(scene, 0, &output);
    require(with && with->positions->size() == first->positions->size() + 3u && with->indices->size() == first->indices->size() + 3u,
            "the rest of the mesh is lost, or the ruins stay");
    require((*with->positions)[1].x == 95.0f && with->normals->size() == with->positions->size() && with->colors->size() == with->positions->size(),
            "attributes of the kept part");
}

void section_slider_counts_from_the_nearest_building() {
    const auto geo = city_of({building(0, {100, 10, 100}, 6, BuildingZone::Residential), building(1, {300, 60, 100}, 6, BuildingZone::Residential)});
    for (const Vec3f& at : {Vec3f{110, 0, 90}, Vec3f{290, 0, 120}}) {
        const float ground = at.x < 200.0f ? 10.0f : 60.0f;
        const auto scene = scene_mesh(geo, studio::section_height_at(geo, at.x, at.z, 4.5f));
        require(std::abs(scene->bounds.max_pt.y - (ground + 4.5f)) < 0.05f, "the cut is at " + std::to_string(scene->bounds.max_pt.y));
    }
    require(studio::section_height_at(geo, 0, 0, 0.0f) == 0.0f, "0 must stay off");
}

void worker_reports_every_job() {
    std::string order;
    std::atomic<bool> release{false};
    studio::BackgroundWorker worker;
    const auto main_thread = std::this_thread::get_id();
    std::thread::id job_thread, completion_thread;
    require(worker.start([&] { job_thread = std::this_thread::get_id(); while (!release) std::this_thread::yield(); },
                         [&](const std::string& e) { completion_thread = std::this_thread::get_id(); order += e.empty() ? "A" : "!"; }), "start");
    require(worker.busy() && !worker.poll(), "the job is still running");
    require(!worker.start([] {}, [&](const std::string&) { order += "X"; }), "one job at a time");
    release = true;
    worker.wait();
    require(worker.busy() && order.empty(), "the completion waits for poll()");
    require(worker.poll() && !worker.busy() && order == "A", "completion");
    require(job_thread != main_thread && completion_thread == main_thread, "threads");
    worker.start([] { throw std::runtime_error("boom"); }, [&](const std::string& e) {
        order += e;
        worker.start([] {}, [&](const std::string&) { order += "B"; }); // from inside a completion
    });
    worker.wait();
    worker.poll();
    worker.wait();
    worker.poll();
    require(order == "AboomB", "order: " + order);
}

} // namespace

int main(int argc, char** argv) {
    const int code = sx::test::run_cases({
        {"shutdown_without_a_device_is_harmless", shutdown_without_a_device_is_harmless},
        {"double_init_keeps_the_device", double_init_keeps_the_device},
        {"both_backends_show_the_same_side", both_backends_show_the_same_side},
        {"a_lost_device_is_replaced", a_lost_device_is_replaced},
        {"any_vertex_change_refreshes_the_view", any_vertex_change_refreshes_the_view},
        {"tiny_images_are_not_sheared", tiny_images_are_not_sheared},
        {"destroyed_buildings_vanish_everywhere", destroyed_buildings_vanish_everywhere},
        {"prototype_meshes_are_drawn_and_exported", prototype_meshes_are_drawn_and_exported},
        {"trees_outside_the_view_cast_shadows", trees_outside_the_view_cast_shadows},
        {"wind_moves_plants_only", wind_moves_plants_only},
        {"distant_instances_use_simpler_meshes", distant_instances_use_simpler_meshes},
        {"cyveyl_facades_and_roads_have_their_markings", cyveyl_facades_and_roads_have_their_markings},
        {"section_opens_the_storeys", section_opens_the_storeys},
        {"generated_city_opens_at_a_height", generated_city_opens_at_a_height},
        {"rebuilds_release_video_memory", rebuilds_release_video_memory},
        {"device_image_matches_the_downloaded_one", device_image_matches_the_downloaded_one},
        {"saving_never_loses_the_previous_file", saving_never_loses_the_previous_file},
        {"links_can_be_removed_by_id", links_can_be_removed_by_id},
        {"brush_strokes_reach_the_operator", brush_strokes_reach_the_operator},
        {"clicks_land_on_the_terrain", clicks_land_on_the_terrain},
        {"timeline_poses_every_piece", timeline_poses_every_piece},
        {"section_slider_counts_from_the_nearest_building", section_slider_counts_from_the_nearest_building},
        {"worker_reports_every_job", worker_reports_every_job},
        {"buildings_follow_their_tiers", buildings_follow_their_tiers},
        {"a_meshed_city_is_drawn_once", a_meshed_city_is_drawn_once},
        {"basements_stay_below_the_ground", basements_stay_below_the_ground},
    }, argc, argv);
    Vulkan3DRenderer::shutdown_backends();
    return code;
}
