#include "test_support.hpp"

#include "sx/core/file.hpp"
#include "sx/core/image_io.hpp"
#include "sx/core/paths.hpp"
#include "sx/core/process.hpp"
#include "sx/io/exchange.hpp"
#include "sx/mcp/session.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <thread>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

namespace {

using nlohmann::json;
using sx::PolyMesh;
using sx::Vec2f;
using sx::Vec3f;
using sx::test::require;

const std::filesystem::path& work_dir() {
    // Accents and Japanese on purpose: every file of these tests goes through a non-ASCII path.
    static const sx::TemporaryDirectory dir("seedxel_io_\xC3\xA9t\xC3\xA9_\xE6\x97\xA5\xE6\x9C\xAC");
    return dir.path();
}

std::string file(const std::string& name) {
    return sx::path_to_utf8(work_dir() / sx::path_from_utf8(name));
}

void put(const std::string& path, const std::string& content) {
    std::string err;
    require(sx::write_file(path, content, &err), err);
}

std::string get(const std::string& path) {
    std::string out, err;
    require(sx::read_file(path, out, &err), err);
    return out;
}

bool contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

bool close_to(const Vec3f& a, const Vec3f& b, float tolerance = 1e-5f) {
    return std::abs(a.x - b.x) <= tolerance && std::abs(a.y - b.y) <= tolerance && std::abs(a.z - b.z) <= tolerance;
}

std::string text_of(const Vec3f& v) {
    return "(" + std::to_string(v.x) + ", " + std::to_string(v.y) + ", " + std::to_string(v.z) + ")";
}

Vec3f cross(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

Vec3f face_normal(const PolyMesh& m, std::size_t triangle) {
    const auto& p = *m.positions;
    const auto& i = *m.indices;
    const Vec3f a = p[i[triangle * 3]], b = p[i[triangle * 3 + 1]], c = p[i[triangle * 3 + 2]];
    return sx::normalize(cross(b - a, c - a));
}

double area(const PolyMesh& m) {
    double sum = 0.0;
    for (std::size_t t = 0; t < m.triangle_count(); ++t) {
        const auto& p = *m.positions;
        const auto& i = *m.indices;
        const Vec3f n = cross(p[i[t * 3 + 1]] - p[i[t * 3]], p[i[t * 3 + 2]] - p[i[t * 3]]);
        sum += 0.5 * std::sqrt(static_cast<double>(n.x * n.x + n.y * n.y + n.z * n.z));
    }
    return sum;
}

// Two triangles facing +Y, with values that short decimal texts do not hold.
PolyMesh sample_mesh() {
    PolyMesh m;
    m.positions = std::make_shared<std::vector<Vec3f>>(std::vector<Vec3f>{
        {12345.678f, 0.12345679f, 0.1f}, {12345.678f, 1.0e-7f, 1.3f}, {12346.9f, 0.0f, 0.1f}, {12346.9f, 3.3333333f, 1.3f}});
    m.normals = std::make_shared<std::vector<Vec3f>>(std::vector<Vec3f>{
        {0.0f, 1.0f, 0.0f}, {0.6f, 0.8f, 0.0f}, {0.0f, 0.8f, 0.6f}, {0.0f, 1.0f, 0.0f}});
    m.uvs = std::make_shared<std::vector<Vec2f>>(std::vector<Vec2f>{{0.1f, 0.2f}, {0.3f, 1.0e-6f}, {0.7f, 0.75f}, {2.5f, -1.25f}});
    m.colors = std::make_shared<std::vector<Vec3f>>(std::vector<Vec3f>{{1.0f, 0.1f, 0.0f}, {0.2f, 0.3f, 0.4f}, {0.0f, 1.0f, 0.0f}, {0.9f, 0.8f, 0.7f}});
    m.indices = std::make_shared<std::vector<uint32_t>>(std::vector<uint32_t>{0, 1, 2, 2, 1, 3});
    m.material_name = "Sample";
    return m;
}

void require_same(const PolyMesh& a, const PolyMesh& b, const std::string& what) {
    require(a.vertex_count() == b.vertex_count(), what + ": vertex count " + std::to_string(b.vertex_count()));
    require(*a.indices == *b.indices, what + ": indices differ");
    require(b.normals && b.uvs && b.colors, what + ": an attribute was lost");
    for (std::size_t i = 0; i < a.vertex_count(); ++i) {
        const auto same3 = [](const Vec3f& x, const Vec3f& y) { return x.x == y.x && x.y == y.y && x.z == y.z; };
        require(same3((*a.positions)[i], (*b.positions)[i]), what + ": position " + text_of((*b.positions)[i]));
        require(close_to((*a.normals)[i], (*b.normals)[i], 1e-7f), what + ": normal " + text_of((*b.normals)[i]));
        require(same3((*a.colors)[i], (*b.colors)[i]), what + ": color " + text_of((*b.colors)[i]));
        require((*a.uvs)[i].x == (*b.uvs)[i].x && (*a.uvs)[i].y == (*b.uvs)[i].y, what + ": uv");
    }
}

// Minimal GLB with one mesh of one triangle (0,0,0) (0,0,1) (1,0,0), facing +Y. `edit` changes the document.
std::string triangle_glb(const std::function<void(json&)>& edit = {}, std::vector<uint32_t> indices = {0, 1, 2}) {
    const float positions[9] = {0, 0, 0, 0, 0, 1, 1, 0, 0};
    std::string bin(reinterpret_cast<const char*>(positions), sizeof(positions));
    bin.append(reinterpret_cast<const char*>(indices.data()), indices.size() * 4);
    json g{{"asset", {{"version", "2.0"}}},
           {"scene", 0},
           {"scenes", {{{"nodes", {0}}}}},
           {"nodes", {{{"mesh", 0}}}},
           {"meshes", {{{"primitives", {{{"attributes", {{"POSITION", 0}}}, {"indices", 1}}}}}}},
           {"buffers", {{{"byteLength", bin.size()}}}},
           {"bufferViews", {{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 36}},
                            {{"buffer", 0}, {"byteOffset", 36}, {"byteLength", indices.size() * 4}}}},
           {"accessors", {{{"bufferView", 0}, {"componentType", 5126}, {"count", 3}, {"type", "VEC3"}},
                          {{"bufferView", 1}, {"componentType", 5125}, {"count", indices.size()}, {"type", "SCALAR"}}}}};
    if (edit) edit(g);
    std::string text = g.dump();
    text.resize((text.size() + 3) / 4 * 4, ' ');
    std::string out = "glTF";
    auto u32 = [&](std::size_t v) {
        const auto n = static_cast<uint32_t>(v);
        out.append(reinterpret_cast<const char*>(&n), 4);
    };
    u32(2);
    u32(28 + text.size() + bin.size());
    u32(text.size());
    out += "JSON" + text;
    u32(bin.size());
    out += std::string("BIN\0", 4) + bin;
    return out;
}

void require_glb_error(const std::string& name, const std::string& content, const std::string& expected) {
    put(file("bad.glb"), content);
    PolyMesh m;
    std::string err;
    require(!sx::io::read_mesh_glb(file("bad.glb"), m, &err), name + " was accepted");
    require(contains(err, expected), name + ": unexpected message: " + err);
}

void glb_corrupt() {
    require_glb_error("index out of range", triangle_glb({}, {0, 1, 900000000}), "does not exist");
    require_glb_error("accessor count", triangle_glb([](json& g) { g["accessors"][0]["count"] = 1000000; }), "exceeds its buffer view");
    require_glb_error("huge count", triangle_glb([](json& g) { g["accessors"][0]["count"] = UINT64_MAX; }), "exceeds its buffer view");
    require_glb_error("accessor offset", triangle_glb([](json& g) { g["accessors"][0]["byteOffset"] = UINT64_MAX - 3; }), "exceeds");
    require_glb_error("view length", triangle_glb([](json& g) { g["bufferViews"][0]["byteLength"] = 4000; }), "exceeds the binary chunk");
    require_glb_error("view offset", triangle_glb([](json& g) { g["bufferViews"][0]["byteOffset"] = UINT64_MAX; }), "exceeds the binary chunk");
    require_glb_error("small stride", triangle_glb([](json& g) { g["bufferViews"][0]["byteStride"] = 4; }), "exceeds");
    require_glb_error("negative index", triangle_glb([](json& g) { g["nodes"][0]["mesh"] = -1; }), "positive integer");
    require_glb_error("missing accessor", triangle_glb([](json& g) { g["meshes"][0]["primitives"][0]["indices"] = 7; }), "does not exist");
    require_glb_error("wrong type", triangle_glb([](json& g) { g["accessors"] = "none"; }), "not an array");
    require_glb_error("cycle", triangle_glb([](json& g) { g["nodes"][0]["children"] = {0}; }), "used twice");
    require_glb_error("external buffer", triangle_glb([](json& g) { g["buffers"][0]["uri"] = "x.bin"; }), "outside");
    require_glb_error("draco", triangle_glb([](json& g) { g["extensionsRequired"] = {"KHR_draco_mesh_compression"}; }), "compressed");
    const std::string whole = triangle_glb();
    PolyMesh m;
    for (std::size_t n = 0; n < whole.size(); n += 7) {
        put(file("cut.glb"), whole.substr(0, n));
        require(!sx::io::read_mesh_glb(file("cut.glb"), m), "a file cut at " + std::to_string(n) + " was accepted");
    }
    // Any flipped byte must give a mesh or an error, never a crash.
    for (std::size_t n = 0; n < whole.size(); ++n) {
        std::string damaged = whole;
        damaged[n] = static_cast<char>(damaged[n] ^ 0x15);
        put(file("cut.glb"), damaged);
        if (sx::io::read_mesh_glb(file("cut.glb"), m))
            for (const auto i : *m.indices) require(i < m.vertex_count(), "index out of range after byte " + std::to_string(n));
    }
}

void glb_scene_transforms() {
    // Mesh 1 is not in the scene; mesh 0 is placed three times, once mirrored and once by a nested node.
    put(file("scene.glb"), triangle_glb([](json& g) {
        g["meshes"].push_back(g["meshes"][0]);
        g["nodes"] = {{{"mesh", 0}, {"translation", {10, 0, 0}}},
                      {{"mesh", 0}, {"scale", {-2, 1, 1}}},
                      {{"children", {3}}, {"translation", {0, 5, 0}}},
                      {{"mesh", 0}, {"rotation", {0, 0, 0.70710678118, 0.70710678118}}},
                      {{"mesh", 1}}};
        g["scenes"][0]["nodes"] = {0, 1, 2};
    }));
    PolyMesh m;
    std::string err;
    require(sx::io::read_mesh_glb(file("scene.glb"), m, &err), err);
    require(m.triangle_count() == 3, "expected 3 triangles, got " + std::to_string(m.triangle_count()));
    const auto b = m.compute_bounds();
    require(close_to(b.min_pt, {-2, 0, 0}) && close_to(b.max_pt, {11, 6, 1}), "bounds " + text_of(b.min_pt) + " " + text_of(b.max_pt));
    require(close_to(face_normal(m, 0), {0, 1, 0}), "translated triangle must face +Y");
    require(close_to(face_normal(m, 1), {0, 1, 0}), "mirrored triangle must still face +Y");
    require(close_to(face_normal(m, 2), {-1, 0, 0}), "+Y turned by 90 degrees about Z is -X");
}

void glb_strips_and_component_types() {
    // Unsigned byte indices, triangle strip of a quad.
    std::string glb = triangle_glb([](json& g) {
        g["bufferViews"][0]["byteLength"] = 48;
        g["bufferViews"][1] = {{"buffer", 0}, {"byteOffset", 48}, {"byteLength", 4}};
        g["buffers"][0]["byteLength"] = 52;
        g["accessors"][0]["count"] = 4;
        g["accessors"][1] = {{"bufferView", 1}, {"componentType", 5121}, {"count", 4}, {"type", "SCALAR"}};
        g["meshes"][0]["primitives"][0]["mode"] = 5;
    }, {0, 0, 0, 0});
    const float fourth[3] = {1, 0, 1};
    const uint8_t indices[4] = {0, 1, 2, 3};
    std::memcpy(glb.data() + glb.size() - 16, fourth, 12);
    std::memcpy(glb.data() + glb.size() - 4, indices, 4);
    put(file("strip.glb"), glb);
    PolyMesh m;
    std::string err;
    require(sx::io::read_mesh_glb(file("strip.glb"), m, &err), err);
    require(m.triangle_count() == 2 && std::abs(area(m) - 1.0) < 1e-6, "a strip of 4 points is a unit square");
    require(close_to(face_normal(m, 0), {0, 1, 0}) && close_to(face_normal(m, 1), {0, 1, 0}), "strip winding");
}

void round_trips() {
    const PolyMesh m = sample_mesh();
    std::string err;
    for (const char* name : {"trip.glb", "trip.obj", "trip.usda"}) {
        PolyMesh back;
        require(sx::io::write_mesh_universal(file(name), m, &err), err);
        require(sx::io::read_mesh_universal(file(name), back, &err), err);
        require_same(m, back, name);
    }
    // The file follows the convention of its format: texture origin at the bottom in OBJ.
    require(contains(get(file("trip.obj")), "\nvt 0.7 0.25\n"), "OBJ must store 1 - v");
    PolyMesh invalid = sample_mesh();
    invalid.indices = std::make_shared<std::vector<uint32_t>>(std::vector<uint32_t>{0, 1, 77});
    for (const char* name : {"invalid.glb", "invalid.obj", "invalid.usda"}) {
        require(!sx::io::write_mesh_universal(file(name), invalid, &err), "invalid indices were written");
        require(!std::filesystem::exists(work_dir() / name), "a refused export must not leave a file");
    }
}

void obj_reader() {
    // A unit cube of quads without normals welds to 24 vertices, one per corner of each face, because of its hard edges.
    put(file("cube.obj"),
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n"
        "f 4 3 2 1\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n");
    PolyMesh m;
    std::string err;
    require(sx::io::read_mesh_obj(file("cube.obj"), m, &err), err);
    require(m.triangle_count() == 12 && m.vertex_count() == 24, "cube: " + std::to_string(m.vertex_count()) + " vertices");
    require(!m.uvs, "no UV in the file, none in the mesh");
    for (std::size_t t = 0; t < 12; ++t) require(close_to(face_normal(m, t), (*m.normals)[(*m.indices)[t * 3]]), "flat faces keep flat normals");

    // Relative indices, an L-shaped polygon, a continued line, and the name of the material.
    put(file("l.obj"), "o thing\nusemtl Old Oak \nv 0 0 0\nv 2 0 0\nv 2 1 0\nv 1 1 0\nv 1 2 0\nv 0 2 0\nf -6 -5 -4 \\\n -3 -2 -1\r\n");
    require(sx::io::read_mesh_obj(file("l.obj"), m, &err), err);
    require(m.triangle_count() == 4 && std::abs(area(m) - 3.0) < 1e-6, "concave polygon area " + std::to_string(area(m)));
    require(contains(m.material_name, "Old Oak"), "material name: " + m.material_name);

    for (const char* bad : {"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 99999999999999999999\n",
                            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 -4\n", "v 0 0\n", "v 0 0 0\nf 1 1\n", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n"}) {
        put(file("bad.obj"), bad);
        err.clear();
        require(!sx::io::read_mesh_obj(file("bad.obj"), m, &err) && contains(err, "OBJ"), std::string("accepted: ") + bad);
    }
}

void usda_reader() {
    // Polygons, nested transforms, a mirror, Z up, centimetres, face-varying UVs, a hidden mesh and an over.
    put(file("stage.usda"), R"(#usda 1.0
(
    """A comment with { and "quotes" """
    metersPerUnit = 0.01
    upAxis = "Z"
)
def Xform "Root" ( kind = "group" )
{
    double3 xformOp:translate = (100, 0, 0)
    float3 xformOp:scale = (-1, 1, 1)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    def Mesh "Pentagon"
    {
        int[] faceVertexCounts = [5, 3]
        int[] faceVertexIndices = [0, 1, 2, 3, 4, 0, 2, 1] # the last one faces down
        point3f[] points = [(0, 0, 0), (200, 0, 0), (200, 100, 0), (100, 200, 0), (0, 100, 0)]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0.5, 1), (0, 1)] ( interpolation = "faceVarying" )
        int[] primvars:st:indices = [0, 1, 2, 3, 4, 0, 2, 1]
    }
    def Mesh "Hidden"
    {
        token visibility = "invisible"
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    }
}
over "Other" { int x = 3 }
)");
    PolyMesh m;
    std::string err;
    require(sx::io::read_mesh_usda(file("stage.usda"), m, &err), err);
    require(m.triangle_count() == 4, "expected 4 triangles, got " + std::to_string(m.triangle_count()));
    const auto b = m.compute_bounds();
    require(close_to(b.min_pt, {-1, 0, -2}) && close_to(b.max_pt, {1, 0, 0}), "bounds " + text_of(b.min_pt) + " " + text_of(b.max_pt));
    require(close_to(face_normal(m, 0), {0, 1, 0}), "+Z becomes +Y and the mirror flips the winding");
    require(m.uvs && std::abs((*m.uvs)[(*m.indices)[0]].y - 1.0f) < 1e-6f, "UV origin moves to the top");

    const auto mesh = [](const std::string& counts, const std::string& indices) {
        return "#usda 1.0\ndef Mesh \"M\"\n{\n int[] faceVertexCounts = [" + counts + "]\n int[] faceVertexIndices = [" + indices +
               "]\n point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]\n}\n";
    };
    for (const std::string& bad : {mesh("3", "0, 1, 4"), mesh("3", "0, 1, -1"), mesh("4", "0, 1, 2"), mesh("3", "0, 1, x"),
                                   std::string("#usda 1.0\ndef Mesh \"M\" {"), std::string("PXR-USDC\0\0", 10)}) {
        put(file("bad.usda"), bad);
        require(!sx::io::read_mesh_usda(file("bad.usda"), m, &err) && contains(err, "USD"), "accepted: " + bad);
    }
    std::string deep = "#usda 1.0\n";
    for (int i = 0; i < 100000; ++i) deep += "def Xform \"a\" {";
    put(file("bad.usda"), deep);
    require(!sx::io::read_mesh_usda(file("bad.usda"), m, &err), "unbounded nesting must be an error");
}

void fbx_mirrored() {
    const auto fbx = [](int scale_x) {
        return R"(; FBX 7.4.0 project file
FBXHeaderExtension:  { FBXVersion: 7400 }
GlobalSettings:  { Version: 1000
 Properties70:  {
  P: "UpAxis", "int", "Integer", "",1
  P: "UpAxisSign", "int", "Integer", "",1
  P: "FrontAxis", "int", "Integer", "",2
  P: "FrontAxisSign", "int", "Integer", "",1
  P: "CoordAxis", "int", "Integer", "",0
  P: "CoordAxisSign", "int", "Integer", "",1
  P: "UnitScaleFactor", "double", "Number", "",100
 } }
Objects:  {
 Geometry: 100, "Geometry::Q", "Mesh" {
  Vertices: *12 { a: 0,0,0,0,0,1,1,0,1,1,0,0 }
  PolygonVertexIndex: *4 { a: 0,1,2,-4 }
  GeometryVersion: 124
  LayerElementUV: 0 { Version: 101
   Name: "map"
   MappingInformationType: "ByPolygonVertex"
   ReferenceInformationType: "Direct"
   UV: *8 { a: 0,0,0,1,1,1,1,0 }
  }
  Layer: 0 { Version: 100
   LayerElement:  { Type: "LayerElementUV"
    TypedIndex: 0 } }
 }
 Model: 200, "Model::Q", "Mesh" { Version: 232
  Properties70:  {
   P: "Lcl Scaling", "Lcl Scaling", "", "A",)" + std::to_string(scale_x) + R"(,1,1
  } }
}
Connections:  {
 C: "OO",200,0
 C: "OO",100,200
}
)";
    };
    std::string err;
    for (const int scale : {1, -1}) {
        put(file("q.fbx"), fbx(scale));
        PolyMesh m;
        require(sx::io::read_mesh_fbx(file("q.fbx"), m, &err), err);
        require(m.vertex_count() == 4 && m.triangle_count() == 2, "corners shared by the two triangles are welded");
        for (std::size_t t = 0; t < 2; ++t) {
            require(close_to(face_normal(m, t), {0, 1, 0}), "scale " + std::to_string(scale) + ": the face must point up");
            require(close_to((*m.normals)[(*m.indices)[t * 3]], {0, 1, 0}), "scale " + std::to_string(scale) + ": normal");
        }
        for (std::size_t i = 0; i < 4; ++i)
            require(std::abs((*m.uvs)[i].y - (1.0f - (*m.positions)[i].z)) < 1e-6f, "FBX V must be flipped");
    }
}

constexpr int kExrUint = 0, kExrFloat = 2; // Pixel types of the format

// Uncompressed one-channel EXR of 37 x 21 pixels worth x + 100 * y.
void write_test_exr(const std::string& path, int pixel_type, bool tiled) {
    constexpr int w = 37, h = 21, tile = 16;
    std::string out;
    const auto raw = [](std::string& to, auto v) { to.append(reinterpret_cast<const char*>(&v), sizeof(v)); };
    const auto attribute = [&](const std::string& name, const std::string& type, const std::string& value) {
        out += name + '\0' + type + '\0';
        raw(out, static_cast<int32_t>(value.size()));
        out += value;
    };
    const auto packed = [&](std::initializer_list<int32_t> values) {
        std::string v;
        for (const auto i : values) raw(v, i);
        return v;
    };
    raw(out, int32_t{20000630});
    raw(out, int32_t{tiled ? 0x202 : 2});
    attribute("channels", "chlist", std::string("Y\0", 2) + packed({pixel_type, 0, 1, 1}) + '\0');
    attribute("compression", "compression", std::string(1, '\0'));
    attribute("dataWindow", "box2i", packed({0, 0, w - 1, h - 1}));
    attribute("displayWindow", "box2i", packed({0, 0, w - 1, h - 1}));
    attribute("lineOrder", "lineOrder", std::string(1, '\0'));
    attribute("pixelAspectRatio", "float", packed({0x3F800000}));
    attribute("screenWindowCenter", "v2f", packed({0, 0}));
    attribute("screenWindowWidth", "float", packed({0x3F800000}));
    if (tiled) attribute("tiles", "tiledesc", packed({tile, tile}) + '\0');
    out += '\0';

    std::vector<std::string> chunks;
    const auto pixel = [&](std::string& to, int x, int y) {
        const float v = static_cast<float>(x + 100 * y);
        if (pixel_type == kExrUint) raw(to, static_cast<uint32_t>(v));
        else raw(to, v);
    };
    for (int ty = 0; ty < h; ty += tiled ? tile : 1)
        for (int tx = 0; tx < w; tx += tiled ? tile : w) {
            std::string data;
            for (int y = ty; y < std::min(h, ty + (tiled ? tile : 1)); ++y)
                for (int x = tx; x < std::min(w, tx + (tiled ? tile : w)); ++x) pixel(data, x, y);
            const auto size = static_cast<int32_t>(data.size());
            chunks.push_back((tiled ? packed({tx / tile, ty / tile, 0, 0, size}) : packed({ty, size})) + data);
        }
    uint64_t offset = out.size() + chunks.size() * 8;
    for (const auto& c : chunks) {
        raw(out, offset);
        offset += c.size();
    }
    for (const auto& c : chunks) out += c;
    put(path, out);
}

void exr_layouts() {
    std::string err;
    for (const bool tiled : {false, true})
        for (const int type : {kExrFloat, kExrUint}) {
            const std::string what = std::string(tiled ? "tiled" : "scanline") + (type == kExrUint ? " uint" : " float");
            write_test_exr(file("t.exr"), type, tiled);
            uint32_t w = 0, h = 0;
            std::vector<float> data;
            require(sx::io::read_exr_f32(file("t.exr"), w, h, data, &err), what + ": " + err);
            require(w == 37 && h == 21, what + ": size");
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x)
                    require(data[y * w + x] == static_cast<float>(x + 100 * y), what + ": pixel " + std::to_string(x) + "," + std::to_string(y));
            const std::string whole = get(file("t.exr"));
            for (std::size_t n = 0; n < whole.size(); n += 97) {
                put(file("cut.exr"), whole.substr(0, n));
                require(!sx::io::read_exr_f32(file("cut.exr"), w, h, data, &err), what + ": a truncated file was accepted");
            }
        }
}

void pfm_reader() {
    const std::vector<float> data{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    std::string err;
    uint32_t w = 0, h = 0;
    std::vector<float> back;
    require(sx::write_pfm_f32(file("h.pfm"), 3, 2, data.data(), &err), err);
    require(sx::io::read_heightfield_file(file("h.pfm"), w, h, back, &err), err);
    require(w == 3 && h == 2 && back == data, "PFM round trip");
    std::string big = "Pf\n1 1\n1.0\n";
    big += std::string("\x3F\x80\x00\x00", 4);
    put(file("big.pfm"), big);
    require(sx::io::read_heightfield_file(file("big.pfm"), w, h, back, &err) && back == std::vector<float>{1.0f}, "big-endian PFM");
    put(file("bad.pfm"), "Pf\n60000 60000\n-1.0\nabcd");
    require(!sx::io::read_heightfield_file(file("bad.pfm"), w, h, back, &err), "a PFM shorter than its header says");
}

void heightfield_stride() {
    sx::Heightfield hf;
    hf.width = 10;
    hf.height = 8;
    hf.world_size_x = 90.0f;
    hf.world_size_z = 70.0f;
    std::vector<float> heights(80);
    for (uint32_t y = 0; y < 8; ++y)
        for (uint32_t x = 0; x < 10; ++x) heights[y * 10 + x] = 2.0f * static_cast<float>(x) * hf.cell_size_x();
    for (const uint32_t stride : {1u, 2u, 3u, 4u, 7u, 100u}) {
        const auto m = sx::io::heightfield_to_polymesh(hf, heights, stride);
        const auto b = m->compute_bounds();
        require(close_to(b.min_pt, {0, 0, 0}) && std::abs(b.max_pt.x - 90.0f) < 1e-4f && std::abs(b.max_pt.z - 70.0f) < 1e-4f,
                "stride " + std::to_string(stride) + " must reach the far corner, not " + text_of(b.max_pt));
        for (const auto& n : *m->normals) // The slope is the same everywhere, borders included
            require(close_to(n, sx::normalize({-2.0f, 1.0f, 0.0f}), 1e-4f), "border normal " + text_of(n));
        for (std::size_t t = 0; t < m->triangle_count(); ++t) require(face_normal(*m, t).y > 0.0f, "winding");
    }
}

void atomic_writes() {
    std::string err;
    put(file("keep/a.txt"), "old");
    {
        sx::AtomicFile f;
        require(f.open(file("keep/a.txt"), &err), err);
        f.write("half of the new cont");
    }
    require(get(file("keep/a.txt")) == "old", "an abandoned write must keep the previous file");
    // The destination cannot be replaced: it is a folder.
    std::filesystem::create_directories(work_dir() / "keep" / "b.obj");
    require(!sx::io::write_mesh_obj(file("keep/b.obj"), sample_mesh(), &err) && !err.empty(), "writing over a folder must fail");
    // Neither can its folder be created: a file has that name.
    require(!sx::io::write_mesh_glb(file("keep/a.txt/c.glb"), sample_mesh(), &err) && contains(err, "folder"), "folder failure: " + err);
    std::size_t entries = 0;
    for (const auto& e : std::filesystem::directory_iterator(work_dir() / "keep")) { (void)e; ++entries; }
    require(entries == 2, "a temporary file was left behind");
    // Readers never see a partial file while it is rewritten.
    const PolyMesh m = sample_mesh();
    require(sx::io::write_mesh_glb(file("live.glb"), m, &err), err);
    std::atomic<bool> stop{false};
    std::thread writer([&] { while (!stop) sx::io::write_mesh_glb(file("live.glb"), m); });
    std::size_t bad = 0;
    std::string why;
    for (int i = 0; i < 200; ++i) {
        PolyMesh back;
        if (!sx::io::read_mesh_glb(file("live.glb"), back, &err) && !contains(err, "Cannot open")) { ++bad; why = err; }
    }
    stop = true;
    writer.join();
    require(bad == 0, "partial file seen: " + why);
    const uint8_t pixel[4] = {1, 2, 3, 4};
    require(sx::write_png_rgba8(file("image \xC3\xA9.png"), 1, 1, pixel, &err), err);
    require(get(file("image \xC3\xA9.png")).starts_with("\x89PNG"), "PNG in a non-ASCII path");
}

void glb_size_limit() {
    std::string err;
    require(sx::io::check_glb_size(1000, 1000), "small");
    require(!sx::io::check_glb_size(1000, uint64_t{1} << 32, &err) && contains(err, "4 GiB"), "over 4 GiB must be refused: " + err);
    require(!sx::io::check_glb_size(1000, UINT32_MAX - 500u, &err), "the total counts, not only each part");
}

void instances_export() {
    auto cone = std::make_shared<PolyMesh>();
    cone->positions = std::make_shared<std::vector<Vec3f>>(std::vector<Vec3f>{{0, 0, 0}, {0, 0, 1}, {2, 0, 0}});
    cone->indices = std::make_shared<std::vector<uint32_t>>(std::vector<uint32_t>{0, 1, 2});
    sx::InstanceSet set;
    set.prototypes.resize(3);
    set.prototypes[0].name = "arrow";
    set.prototypes[0].mesh = cone;
    set.prototypes[1].id = 1;
    set.prototypes[1].name = "oak";
    set.prototypes[1].category = "canopy_tree";
    set.prototypes[2].id = 2; // Unused
    set.positions = {{10, 0, 0}, {0, 5, 0}, {0, 0, 0}, {50, 0, 50}};
    set.prototype_ids = {0, 0, 0, 1};
    set.yaw_radians = {1.5707963f, 0.0f, 0.0f, 0.0f};
    set.scales = {1.0f, 2.0f, 1.0f, 1.0f};
    set.scales3 = {{1, 1, 1}, {3, 1, 1}, {1, 1, 1}, {1, 1, 1}};
    set.tilts_rad = {{0, 0, 0}, {0, 0, 0}, {0, 0, 1.5707963f}, {0, 0, 0}};
    std::string err;
    require(sx::io::write_instanced_glb(file("inst.glb"), nullptr, set, &err), err);
    PolyMesh m;
    require(sx::io::read_mesh_glb(file("inst.glb"), m, &err), err);
    const auto& p = *m.positions;
    // Third vertex (2, 0, 0) of each arrow. Yaw takes local +X to (cos, 0, sin); a tilt about Z takes it to +Y.
    require(close_to(p[2], {10, 0, 2}, 1e-4f), "yaw " + text_of(p[2]));
    require(close_to(p[5], {12, 5, 0}, 1e-4f), "scales3 " + text_of(p[5]));
    require(close_to(p[8], {0, 2, 0}, 1e-4f), "tilt " + text_of(p[8]));
    require(m.triangle_count() > 13, "a tree without mesh gets a stand-in");
    require(m.compute_bounds().max_pt.x > 49.0f, "tree position");
    // Shared geometry: a thousand more instances only add nodes.
    const auto before = std::filesystem::file_size(work_dir() / "inst.glb");
    for (int i = 0; i < 1000; ++i) { set.positions.push_back({0, 0, 0}); set.prototype_ids.push_back(1); }
    require(sx::io::write_instanced_glb(file("inst2.glb"), nullptr, set, &err), err);
    require(std::filesystem::file_size(work_dir() / "inst2.glb") - before < 200000, "geometry must be shared between instances");
    set.prototype_ids[0] = 9;
    require(!sx::io::write_instanced_glb(file("inst2.glb"), nullptr, set, &err) && contains(err, "no prototype"), "unknown prototype");
}

std::string uasset(int32_t legacy, int32_t ue5, bool with_tables = true) {
    std::string out;
    auto i32 = [&](int64_t v) {
        const auto n = static_cast<uint32_t>(v);
        out.append(reinterpret_cast<const char*>(&n), 4);
    };
    auto text = [&](const std::string& s) {
        i32(static_cast<int64_t>(s.size()) + 1);
        out += s + '\0';
    };
    i32(0x9E2A83C1);
    i32(legacy);
    i32(864);
    i32(522);
    if (legacy <= -8) i32(ue5);
    i32(0);
    if (ue5 >= 1016) out.append(24, '\x7F');
    i32(2);
    out.append(40, '\x01');
    if (ue5 < 1016) i32(9999);
    text("/Game/Rock");
    i32(0);
    i32(77); i32(500);
    if (!with_tables) return out;
    if (ue5 >= 1008) { i32(1); i32(600); }
    text("loc");
    i32(0); i32(0);
    i32(5); i32(700);
    i32(9); i32(800);
    return out;
}

void uasset_versions() {
    std::string err;
    struct Version { int32_t legacy, ue5; };
    for (const auto v : {Version{-7, 0}, Version{-8, 1012}, Version{-9, 1014}, Version{-9, 1016}, Version{-9, 1018}}) {
        const std::string what = "legacy " + std::to_string(v.legacy) + " UE5 " + std::to_string(v.ue5);
        sx::io::UAssetHeaderInfo info;
        put(file("P/Content/Props/SM_Rock.uasset"), uasset(v.legacy, v.ue5));
        require(sx::io::inspect_uasset_header(file("P/Content/Props/SM_Rock.uasset"), info, &err), what + ": " + err);
        require(info.name_count == 77 && info.export_count == 5 && info.import_count == 9,
                what + ": " + std::to_string(info.name_count) + " names, " + std::to_string(info.export_count) + " exports");
        require(info.soft_object_path == "/Game/Props/SM_Rock.SM_Rock", info.soft_object_path);
    }
    const auto refused = [&](const std::string& content, const std::string& expected) {
        sx::io::UAssetHeaderInfo info;
        put(file("bad.uasset"), content);
        require(!sx::io::inspect_uasset_header(file("bad.uasset"), info, &err) && contains(err, expected), expected + " expected: " + err);
    };
    refused(uasset(-9, 1500), "newer");
    refused(uasset(-12, 1018), "Unsupported");
    refused(uasset(-9, 1016).substr(0, 60), "Truncated");
    std::string cooked = uasset(-9, 1016);
    std::memset(cooked.data() + 12, 0, 8);
    refused(cooked, "cooked");
}

void blend_without_shell() {
    PolyMesh m;
    std::string err;
#ifdef _WIN32
    const auto set_env = [](const std::string& value) { _wputenv_s(L"SEEDXEL_BLENDER", sx::path_from_utf8(value).c_str()); };
#else
    const auto set_env = [](const std::string& value) { setenv("SEEDXEL_BLENDER", value.c_str(), 1); };
#endif
    // The name would run a second command if it went through a shell.
    const std::string source = file("a & mkdir pwned & b.blend");
    put(source, "not a blend");
    set_env(file("missing.exe"));
    require(!sx::io::read_mesh_blend(source, m, &err) && contains(err, "needs Blender"), err);
    // Python rejects Blender's options: the program starts, receives them and its failure is reported.
    set_env(SEEDXEL_PYTHON_EXE);
    require(!sx::io::read_mesh_blend(source, m, &err) && contains(err, "exited with code"), err);
    require(!std::filesystem::exists(work_dir() / "pwned") && !std::filesystem::exists("pwned"), "the file name was executed");
    set_env("");
}

template <class F>
std::string failure(F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

void graph_editing() {
    sx::mcp::Session s;
    const auto call = [&](const char* name, const json& args) { return s.operations().invoke(name, args); };
    const auto terrain = call("graph.add_node", {{"type", "terrain.generate_gpu"}, {"params", {{"width", 64}}}}).at("id").get<uint64_t>();
    const auto roads = call("graph.add_node", {{"type", "roads.generate_network"}}).at("id").get<uint64_t>();
    call("graph.connect", {{"from_node", terrain}, {"to_node", roads}});

    std::string why = failure([&] { call("graph.set_param", {{"node_id", terrain}, {"param", "widht"}, {"value", 3}}); });
    require(contains(why, "widht") && contains(why, "width, height"), "the valid names must be listed: " + why);
    why = failure([&] { call("graph.set_param", {{"node_id", terrain}, {"param", "width"}, {"value", "wide"}}); });
    require(contains(why, "expects an integer"), why);
    why = failure([&] { call("graph.add_node", {{"type", "terrain.generate_gpu"}, {"params", {{"nope", 1}}}}); });
    require(contains(why, "nope") && s.graph().nodes().size() == 2, "a refused node must not stay in the graph: " + why);

    call("graph.disconnect", {{"to_node", roads}});
    require(s.graph().links().empty(), "disconnect");
    require(!failure([&] { call("graph.disconnect", {{"to_node", roads}}); }).empty(), "nothing left to disconnect");
    call("graph.undo", json::object());
    require(s.graph().links().size() == 1, "undo must restore the link");
    call("graph.redo", json::object());
    require(s.graph().links().empty(), "redo must remove it again");
    call("graph.undo", json::object());
    call("graph.remove_node", {{"node_id", terrain}});
    require(s.graph().nodes().size() == 1 && s.graph().links().empty(), "remove_node removes the links too");
    call("graph.undo", json::object());
    require(s.graph().nodes().size() == 2 && s.graph().links().size() == 1, "undo of remove_node");
    require(sx::graph::param_i64(*s.graph().find_node(terrain), "width") == 64, "parameters survive undo");
    call("graph.reset", {{"scene", "empty"}});
    call("graph.undo", json::object());
    require(s.graph().nodes().size() == 2, "undo of reset");
    while (call("graph.undo", json::object()).at("changed").get<bool>()) {}
    require(s.graph().nodes().empty(), "everything undone");
    require(!failure([&] { call("graph.remove_node", {{"node_id", 77}}); }).empty(), "unknown node");
    require(!failure([&] { call("graph.set_output", {{"node_id", 77}}); }).empty(), "unknown output");
}

void copilot_without_output() {
    sx::mcp::Session s;
    s.add_node("terrain.generate_gpu");
    s.set_output_node(0);
    const auto message = s.execute_copilot_command("winter");
    require(contains(message, "biome.climate_seasons") && s.graph().nodes().size() == 2, message);
}

void threads_share_a_session() {
    sx::mcp::Session s;
    const auto node = s.add_node("terrain.generate_gpu", {}, 0, 0, {{"width", 64}, {"height", 64}});
    std::atomic<int> errors{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t)
        threads.emplace_back([&, t] {
            for (int i = 0; i < 40; ++i) {
                try {
                    if (t == 0) s.set_param(node, "seed", i);
                    else if (t == 1) { const auto id = s.add_node("roads.generate_network"); s.remove_node(id); s.set_output_node(node); }
                    else if (!s.cook(node).ok) ++errors;
                    if (t == 3) s.operations().invoke("graph.get", json::object());
                } catch (const std::exception&) {
                    ++errors;
                }
            }
        });
    for (auto& t : threads) t.join();
    require(errors == 0, std::to_string(errors) + " errors");
}

void lazy_gpu() {
    sx::mcp::Session s;
    s.enable_lazy_gpu();
    s.add_node("terrain.generate_gpu", {}, 0, 0, {{"width", 64}, {"height", 64}, {"prefer_gpu", false}});
    require(s.cook().ok && !s.gpu().is_ready(), "a CPU graph must not start Vulkan");
    const auto erode = s.add_node("terrain.erode_gpu");
    s.connect(1, 0, erode, 0);
    const auto report = s.cook();
    require(report.ok == s.gpu().is_ready(), "the GPU must start when a node needs it: " + report.error);
}

#ifdef _WIN32
void live_link_robustness() {
    sx::mcp::Session s;
    sx::mcp::LiveLinkServer server, second;
    std::string err;
    require(server.start(0, &err), err);
    require(!second.start(server.bound_port(), &err) && contains(err, std::to_string(server.bound_port())), "the port is taken: " + err);

    const SOCKET c = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    to.sin_port = htons(server.bound_port());
    require(connect(c, reinterpret_cast<const sockaddr*>(&to), sizeof(to)) == 0, "connect");
    std::string received;
    const auto exchange = [&](const std::string& data, const std::string& until) {
        if (!data.empty()) send(c, data.data(), static_cast<int>(data.size()), 0);
        for (int i = 0; i < 200 && !contains(received, until); ++i) {
            server.poll(&s);
            u_long pending = 0;
            ioctlsocket(c, FIONREAD, &pending);
            if (pending > 0) {
                std::string part(pending, '\0');
                const int n = recv(c, part.data(), static_cast<int>(pending), 0);
                received.append(part, 0, static_cast<std::size_t>(std::max(0, n)));
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        require(contains(received, until), "expected " + until + " in: " + received.substr(0, 300));
    };
    exchange("", "hello");
    exchange("\"\xFF\xFE\"\n{\"cmd\":\"\xFF\"}\n[1,2]\n{\"cmd\":7}\n", "Malformed");
    require(server.client_count() == 1, "bad input must not drop the client");
    exchange("{\"cmd\":\"pi", "Malformed");
    exchange("ng\"}\r\n", "pong");

    // A client that stops reading for a while gets everything once it resumes.
    sx::mcp::LiveLinkSceneUpdate update;
    update.scene_name = std::string(1000, 'x');
    update.glb_path = "D:/for\xC3\xAAt.glb";
    received.clear();
    for (update.revision = 1; update.revision <= 2000; ++update.revision)
        require(server.broadcast_scene_update(update) == 1, "slow client dropped at " + std::to_string(update.revision));
    exchange("", "\"revision\":2000,");
    std::size_t lines = 0;
    for (std::size_t at = 0, end = 0; (end = received.find('\n', at)) != std::string::npos; at = end + 1, ++lines)
        require(json::parse(received.substr(at, end - at)).at("glb_path") == update.glb_path, "message " + std::to_string(lines));
    require(lines == 2000, std::to_string(lines) + " messages");
    closesocket(c);
}
#endif

// Registers an operator that outputs `output`, so the session tools can be checked on known data.
uint64_t add_fixed_output(sx::mcp::Session& s, sx::GeometryContainer output) {
    s.registry_mut().register_op({"test.fixed", "Test", "Fixed output", 0, 1, {},
                                  [output](const auto&, const auto&, const auto&) {
                                      sx::graph::OpResult r;
                                      r.ok = true;
                                      r.output = output;
                                      return r;
                                  },
                                  nullptr});
    return s.add_node("test.fixed");
}

void city_tools() {
    auto city = std::make_shared<sx::CityLayout>();
    city->districts = {{0, sx::BuildingZone::Downtown, {}, 100.0f, "Centre"}, {1, sx::BuildingZone::Residential, {}, 80.0f, "Hills"}};
    for (uint32_t i = 0; i < 75; ++i) {
        sx::BuildingSpec b;
        b.id = i;
        b.district_id = i % 2;
        b.zone = i % 2 ? sx::BuildingZone::Residential : sx::BuildingZone::Downtown;
        b.floors = 1 + i % 5;
        b.construction_year = i == 0 ? 0 : 1900 + i;
        b.wealth = 0.25f;
        b.is_destroyed = i == 3;
        sx::FloorPlan plan;
        for (uint32_t r = 0; r < 3; ++r) {
            sx::RoomSpec room;
            room.id = r;
            room.type = r == 0 ? sx::RoomType::Restroom : sx::RoomType::Kitchen;
            room.max_x = 2.0f;
            room.max_z = 3.0f;
            plan.rooms.push_back(room);
        }
        b.floorplans = {plan};
        b.interior_doors = {{0, 1, 0, {}, true, 0.9f, 2.1f, false}, {0, 0, 0, {}, true, 1.2f, 2.1f, true}};
        city->buildings.push_back(b);
    }
    sx::mcp::Session s;
    sx::GeometryContainer out;
    out.city = city;
    add_fixed_output(s, out);
    const auto call = [&](const char* name, const json& args) { return s.operations().invoke(name, args); };
    const auto summary = call("city.summary", json::object());
    require(summary["buildings"] == 75 && summary["destroyed_buildings"] == 1 && summary["rooms"] == 225 &&
            summary["oldest_year"] == 1901 && summary["newest_year"] == 1974 && summary["interior_doors"] == 150, summary.dump());
    const auto districts = call("city.list_districts", json::object());
    require(districts["total"] == 2 && districts["items"][0]["name"] == "Centre" && districts["items"][1]["buildings"] == 37, districts.dump());

    std::vector<std::size_t> seen;
    json offset = 0;
    while (!offset.is_null()) {
        const auto page = call("city.list_buildings", {{"offset", offset}, {"limit", 20}});
        require(page["items"].size() <= 20 && page["total"] == 75, "page size");
        for (const auto& b : page["items"]) seen.push_back(b["index"].get<std::size_t>());
        offset = page["next_offset"];
    }
    require(seen.size() == 75 && seen.front() == 0 && seen.back() == 74, "the pages must cover every building once");
    require(call("city.list_buildings", {{"destroyed", true}})["items"][0]["index"] == 3, "destroyed filter");
    require(call("city.list_buildings", {{"zone", "downtown"}, {"min_floors", 5}, {"max_year", 1930}})["total"] == 3, "combined filters");
    require(call("city.list_buildings", {{"offset", 500}})["next_offset"].is_null(), "past the end");
    const auto b = call("city.get_building", {{"index", 1}, {"limit", 2}});
    const auto& rooms = b["rooms_page"];
    require(rooms["total"] == 3 && rooms["next_offset"] == 2 && rooms["items"][0]["type"] == "restroom" &&
            rooms["items"][0]["doors"].size() == 2 && rooms["items"][1]["doors"][0]["to_room"] == 0, b.dump());
    require(!failure([&] { call("city.get_building", {{"index", 75}}); }).empty(), "unknown building");
    require(call("graph.cook", json::object())["city"]["destroyed_buildings"] == 1, "cook report");
    require(contains(failure([&] { call("destruction.summary", json::object()); }), "no destruction"), "clear error");
}

void destruction_tools() {
    auto scene = std::make_shared<sx::DestructionScene>();
    scene->sim_frames = 100;
    scene->events = {{"blast", {1, 2, 3}, 5.0f, 100.0f, 0}, {"fire", {}, 2.0f, 1.0f, 30}};
    scene->pieces.resize(40);
    for (uint32_t i = 0; i < 40; ++i) {
        auto& p = scene->pieces[i];
        p.material = i % 4 ? "brick" : "glass";
        p.event_index = i % 2;
        p.building_index = i < 10 ? 7 : -1;
        p.final_pos = {i < 5 ? 1.0f : 0.0f, 0, 0};
    }
    scene->frame_transforms.resize(4000);
    for (std::size_t f = 0; f < 100; ++f)
        for (std::size_t i = 0; i < 40; ++i) scene->frame_transforms[f * 40 + i].pos = {static_cast<float>(f), static_cast<float>(i), 0};
    sx::mcp::Session s;
    sx::GeometryContainer out;
    out.destruction = scene;
    add_fixed_output(s, out);
    const auto call = [&](const char* name, const json& args) { return s.operations().invoke(name, args); };
    const auto summary = call("destruction.summary", json::object());
    require(summary["pieces"] == 40 && summary["pieces_by_material"]["glass"] == 10 && summary["moved_pieces"] == 5 && summary["frames"] == 100, summary.dump());
    const auto events = call("destruction.list_events", json::object());
    require(events["total"] == 2 && events["items"][1]["kind"] == "fire" && events["items"][1]["pieces"] == 20, events.dump());
    require(call("destruction.list_pieces", {{"building_index", 7}, {"material", "glass"}})["total"] == 3, "piece filters");
    json next = 0;
    std::size_t frames = 0;
    while (!next.is_null()) {
        const auto page = call("destruction.get_frames", {{"pieces", {2, 39}}, {"first_frame", next}, {"frame_step", 3}, {"max_frames", 10}});
        for (std::size_t k = 0; k < page["frames"].size(); ++k)
            require(page["pieces"][1]["track"][k][0] == page["frames"][k] && page["pieces"][1]["track"][k][1] == 39.0, "track");
        frames += page["frames"].size();
        next = page["next_frame"];
    }
    require(frames == 34, "frames 0, 3, ... 99");
    require(call("destruction.get_frames", {{"pieces", {0}}, {"frame_step", UINT64_MAX}})["frames"].size() == 1, "huge step");
    require(!failure([&] { call("destruction.get_frames", {{"pieces", {40}}}); }).empty(), "unknown piece");
}

void export_reports_instances() {
    auto set = std::make_shared<sx::InstanceSet>();
    set->prototypes.resize(1);
    set->prototypes[0].category = "rock";
    set->positions = {{0, 0, 0}, {5, 0, 0}};
    set->prototype_ids = {0, 0};
    sx::mcp::Session s;
    sx::GeometryContainer out;
    out.instances = set;
    out.mesh = std::make_shared<PolyMesh>(sample_mesh());
    add_fixed_output(s, out);
    const auto call = [&](const json& args) { return s.operations().invoke("io.export_glb", args); };
    require(call({{"path", file("e.glb")}})["instances_skipped"] == 2, "left out instances must be reported");
    const auto full = call({{"path", file("e.glb")}, {"include_instances", true}});
    require(full["instances"] == 2 && !full.contains("instances_skipped"), full.dump());
    PolyMesh m;
    require(sx::io::read_mesh_glb(file("e.glb"), m) && m.triangle_count() > 2 && m.colors, "mesh and instances are both in the file");
}

void vat_metadata() {
    sx::DestructionScene scene;
    scene.sim_frames = 2;
    scene.fracture_pattern = "a \"quoted\" name";
    scene.pieces.resize(2);
    for (auto& p : scene.pieces) {
        p.local_positions = {{0, 0, 0}, {0, 0, 1}, {1, 0, 0}};
        p.local_normals.assign(3, {0, 1, 0});
        p.local_indices = {0, 1, 2};
    }
    scene.frame_transforms.resize(4);
    sx::io::VatExportResult result;
    std::string err;
    require(sx::io::write_destruction_vat_pack(file("vat \xC3\xA9"), scene, &result, &err), err);
    require(json::parse(get(result.metadata_json_path)).at("fracture_pattern") == scene.fracture_pattern, "quotes must be escaped");
    require(sx::io::write_destruction_animated_usda(file("new folder/anim.usda"), scene, &err), err);
    PolyMesh m;
    require(sx::io::read_mesh_usda(file("new folder/anim.usda"), m, &err) && m.triangle_count() == 2, err);
}

} // namespace

int main(int argc, char** argv) {
    return sx::test::run_cases({
        {"glb_corrupt", glb_corrupt},
        {"glb_scene_transforms", glb_scene_transforms},
        {"glb_strips_and_component_types", glb_strips_and_component_types},
        {"round_trips", round_trips},
        {"obj_reader", obj_reader},
        {"usda_reader", usda_reader},
        {"fbx_mirrored", fbx_mirrored},
        {"exr_layouts", exr_layouts},
        {"pfm_reader", pfm_reader},
        {"heightfield_stride", heightfield_stride},
        {"atomic_writes", atomic_writes},
        {"glb_size_limit", glb_size_limit},
        {"instances_export", instances_export},
        {"uasset_versions", uasset_versions},
        {"blend_without_shell", blend_without_shell},
        {"graph_editing", graph_editing},
        {"copilot_without_output", copilot_without_output},
        {"threads_share_a_session", threads_share_a_session},
        {"lazy_gpu", lazy_gpu},
#ifdef _WIN32
        {"live_link_robustness", live_link_robustness},
#endif
        {"city_tools", city_tools},
        {"destruction_tools", destruction_tools},
        {"export_reports_instances", export_reports_instances},
        {"vat_metadata", vat_metadata},
    }, argc, argv);
}
