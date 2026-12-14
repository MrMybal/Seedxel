#include "sx/io/exchange.hpp"
#include "sx/core/image_io.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef SEEDXEL_HAS_UFBX
#include <ufbx.h>
#endif

namespace sx::io {

namespace {

std::string lower_ext(const std::string& path) {
    std::string ext = std::filesystem::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

void compute_flat_or_smooth_normals(PolyMesh& mesh) {
    if (!mesh.positions || !mesh.indices) return;
    const auto& pos = *mesh.positions;
    const auto& idx = *mesh.indices;
    auto nrm = std::make_shared<std::vector<Vec3f>>(pos.size(), Vec3f{0.0f, 0.0f, 0.0f});
    for (std::size_t i = 0; i + 2 < idx.size(); i += 3) {
        const uint32_t i0 = idx[i], i1 = idx[i + 1], i2 = idx[i + 2];
        if (i0 >= pos.size() || i1 >= pos.size() || i2 >= pos.size()) continue;
        const Vec3f e1 = pos[i1] - pos[i0];
        const Vec3f e2 = pos[i2] - pos[i0];
        const Vec3f fn{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
        (*nrm)[i0] = (*nrm)[i0] + fn;
        (*nrm)[i1] = (*nrm)[i1] + fn;
        (*nrm)[i2] = (*nrm)[i2] + fn;
    }
    for (auto& n : *nrm) {
        const float l = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
        n = (l > 1e-6f) ? Vec3f{n.x / l, n.y / l, n.z / l} : Vec3f{0.0f, 1.0f, 0.0f};
    }
    mesh.normals = std::move(nrm);
}

} // namespace

// ============================================================================
// 1. Wavefront OBJ (.obj) Native Reader & Writer
// ============================================================================
bool write_mesh_obj(const std::string& path, const PolyMesh& mesh, std::string* error_out) {
    if (!mesh.positions || mesh.positions->empty() || !mesh.indices || mesh.indices->empty()) {
        if (error_out) *error_out = "Cannot write empty PolyMesh to OBJ";
        return false;
    }
    if (const auto parent = std::filesystem::path(path).parent_path(); !parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
    }
    std::ofstream out(path);
    if (!out) {
        if (error_out) *error_out = "Cannot open OBJ output: " + path;
        return false;
    }
    out << "# Seedxel Procedural World Engine — Wavefront OBJ\n";
    out << "o " << (mesh.material_name.empty() ? "SeedxelMesh" : mesh.material_name) << "\n";
    for (const auto& p : *mesh.positions) {
        out << "v " << p.x << ' ' << p.y << ' ' << p.z << '\n';
    }
    const bool has_uv = mesh.uvs && mesh.uvs->size() == mesh.positions->size();
    const bool has_nrm = mesh.normals && mesh.normals->size() == mesh.positions->size();
    if (has_uv) {
        for (const auto& uv : *mesh.uvs) out << "vt " << uv.x << ' ' << uv.y << '\n';
    }
    if (has_nrm) {
        for (const auto& n : *mesh.normals) out << "vn " << n.x << ' ' << n.y << ' ' << n.z << '\n';
    }
    const auto& idx = *mesh.indices;
    for (std::size_t i = 0; i + 2 < idx.size(); i += 3) {
        out << "f";
        for (int k = 0; k < 3; ++k) {
            const uint32_t vi = idx[i + k] + 1u;
            if (has_uv && has_nrm) out << ' ' << vi << '/' << vi << '/' << vi;
            else if (has_nrm) out << ' ' << vi << "//" << vi;
            else if (has_uv) out << ' ' << vi << '/' << vi;
            else out << ' ' << vi;
        }
        out << '\n';
    }
    return static_cast<bool>(out);
}

bool read_mesh_obj(const std::string& path, PolyMesh& out_mesh, std::string* error_out) {
    std::ifstream in(path);
    if (!in) {
        if (error_out) *error_out = "Cannot open OBJ file: " + path;
        return false;
    }
    std::vector<Vec3f> raw_v, raw_vn;
    std::vector<Vec2f> raw_vt;
    auto out_p = std::make_shared<std::vector<Vec3f>>();
    auto out_n = std::make_shared<std::vector<Vec3f>>();
    auto out_uv = std::make_shared<std::vector<Vec2f>>();
    auto out_i = std::make_shared<std::vector<uint32_t>>();
    std::string mat_name = std::filesystem::path(path).stem().string();

    auto resolve_idx = [](int idx, std::size_t count) -> int {
        if (idx > 0) return idx - 1;
        if (idx < 0) return static_cast<int>(count) + idx;
        return -1;
    };

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string tok;
        ss >> tok;
        if (tok == "v") {
            Vec3f v{};
            if (ss >> v.x >> v.y >> v.z) raw_v.push_back(v);
        } else if (tok == "vn") {
            Vec3f n{};
            if (ss >> n.x >> n.y >> n.z) raw_vn.push_back(n);
        } else if (tok == "vt") {
            Vec2f t{};
            if (ss >> t.x >> t.y) raw_vt.push_back(t);
        } else if (tok == "usemtl" || tok == "o") {
            std::string m;
            if (ss >> m) mat_name = m;
        } else if (tok == "f") {
            std::vector<uint32_t> face_verts;
            std::string vspec;
            while (ss >> vspec) {
                int vi = 0, ti = 0, ni = 0;
                const auto s1 = vspec.find('/');
                if (s1 == std::string::npos) {
                    vi = std::stoi(vspec);
                } else {
                    vi = std::stoi(vspec.substr(0, s1));
                    const auto s2 = vspec.find('/', s1 + 1);
                    if (s2 == std::string::npos) {
                        if (s1 + 1 < vspec.size()) ti = std::stoi(vspec.substr(s1 + 1));
                    } else {
                        if (s2 > s1 + 1) ti = std::stoi(vspec.substr(s1 + 1, s2 - s1 - 1));
                        if (s2 + 1 < vspec.size()) ni = std::stoi(vspec.substr(s2 + 1));
                    }
                }
                const int rvi = resolve_idx(vi, raw_v.size());
                if (rvi < 0 || static_cast<std::size_t>(rvi) >= raw_v.size()) continue;
                const int rti = resolve_idx(ti, raw_vt.size());
                const int rni = resolve_idx(ni, raw_vn.size());

                const uint32_t dst = static_cast<uint32_t>(out_p->size());
                out_p->push_back(raw_v[static_cast<std::size_t>(rvi)]);
                out_uv->push_back((rti >= 0 && static_cast<std::size_t>(rti) < raw_vt.size())
                                      ? raw_vt[static_cast<std::size_t>(rti)]
                                      : Vec2f{0.0f, 0.0f});
                out_n->push_back((rni >= 0 && static_cast<std::size_t>(rni) < raw_vn.size())
                                     ? raw_vn[static_cast<std::size_t>(rni)]
                                     : Vec3f{0.0f, 0.0f, 0.0f});
                face_verts.push_back(dst);
            }
            for (std::size_t k = 1; k + 1 < face_verts.size(); ++k) {
                out_i->push_back(face_verts[0]);
                out_i->push_back(face_verts[k]);
                out_i->push_back(face_verts[k + 1]);
            }
        }
    }

    if (out_p->empty() || out_i->empty()) {
        if (error_out) *error_out = "OBJ file contains no triangles: " + path;
        return false;
    }

    out_mesh = PolyMesh{};
    out_mesh.positions = std::move(out_p);
    out_mesh.uvs = std::move(out_uv);
    out_mesh.indices = std::move(out_i);
    out_mesh.material_name = mat_name;
    out_mesh.residency = BufferResidency::CpuOnly;
    if (raw_vn.empty()) {
        compute_flat_or_smooth_normals(out_mesh);
    } else {
        out_mesh.normals = std::move(out_n);
    }
    return true;
}

// ============================================================================
// 2. Autodesk FBX (.fbx) Native Reader (ufbx, MIT)
// ============================================================================
bool read_mesh_fbx(const std::string& path, PolyMesh& out_mesh, std::string* error_out) {
#ifndef SEEDXEL_HAS_UFBX
    (void)path;
    (void)out_mesh;
    if (error_out) *error_out = "FBX support requires Seedxel built with ufbx";
    return false;
#else
    ufbx_load_opts opts{};
    opts.target_axes = ufbx_axes_right_handed_y_up;
    opts.target_unit_meters = 1.0;
    opts.generate_missing_normals = true;

    ufbx_error err{};
    ufbx_scene* scene = ufbx_load_file(path.c_str(), &opts, &err);
    if (!scene) {
        if (error_out) *error_out = std::string("ufbx failed to load FBX: ") + err.description.data;
        return false;
    }

    auto out_p = std::make_shared<std::vector<Vec3f>>();
    auto out_n = std::make_shared<std::vector<Vec3f>>();
    auto out_uv = std::make_shared<std::vector<Vec2f>>();
    auto out_i = std::make_shared<std::vector<uint32_t>>();
    std::string mat_name = std::filesystem::path(path).stem().string();
    std::vector<uint32_t> tri_buf(64);

    for (std::size_t ni = 0; ni < scene->nodes.count; ++ni) {
        const ufbx_node* node = scene->nodes.data[ni];
        if (!node || !node->mesh) continue;
        const ufbx_mesh* m = node->mesh;
        if (m->materials.count > 0 && m->materials.data[0]->name.length > 0) {
            mat_name = m->materials.data[0]->name.data;
        }
        const ufbx_matrix xform = node->geometry_to_world;
        const ufbx_matrix nxf = ufbx_matrix_for_normals(&xform);

        for (std::size_t fi = 0; fi < m->faces.count; ++fi) {
            const ufbx_face face = m->faces.data[fi];
            if (face.num_indices < 3) continue;
            const std::size_t max_tris = face.num_indices - 2;
            if (tri_buf.size() < max_tris * 3) tri_buf.resize(max_tris * 3);
            const std::size_t num_tris = ufbx_triangulate_face(tri_buf.data(), tri_buf.size(), m, face);

            for (std::size_t t = 0; t < num_tris * 3; ++t) {
                const uint32_t corner = tri_buf[t];
                const ufbx_vec3 lp = ufbx_get_vertex_vec3(&m->vertex_position, corner);
                const ufbx_vec3 wp = ufbx_transform_position(&xform, lp);
                Vec3f wn{0.0f, 1.0f, 0.0f};
                if (m->vertex_normal.exists) {
                    const ufbx_vec3 ln = ufbx_get_vertex_vec3(&m->vertex_normal, corner);
                    const ufbx_vec3 tn = ufbx_transform_direction(&nxf, ln);
                    wn = normalize({static_cast<float>(tn.x), static_cast<float>(tn.y), static_cast<float>(tn.z)});
                }
                Vec2f uv{0.0f, 0.0f};
                if (m->vertex_uv.exists) {
                    const ufbx_vec2 luv = ufbx_get_vertex_vec2(&m->vertex_uv, corner);
                    uv = {static_cast<float>(luv.x), static_cast<float>(luv.y)};
                }
                out_i->push_back(static_cast<uint32_t>(out_p->size()));
                out_p->push_back({static_cast<float>(wp.x), static_cast<float>(wp.y), static_cast<float>(wp.z)});
                out_n->push_back(wn);
                out_uv->push_back(uv);
            }
        }
    }

    ufbx_free_scene(scene);
    if (out_p->empty() || out_i->empty()) {
        if (error_out) *error_out = "FBX scene contains no mesh geometry: " + path;
        return false;
    }

    out_mesh = PolyMesh{};
    out_mesh.positions = std::move(out_p);
    out_mesh.normals = std::move(out_n);
    out_mesh.uvs = std::move(out_uv);
    out_mesh.indices = std::move(out_i);
    out_mesh.material_name = mat_name;
    out_mesh.residency = BufferResidency::CpuOnly;
    return true;
#endif
}

// ============================================================================
// 3. OpenUSD ASCII (.usda) Lightweight Reader & Writer
// ============================================================================
bool write_mesh_usda(const std::string& path, const PolyMesh& mesh, std::string* error_out) {
    if (!mesh.positions || mesh.positions->empty() || !mesh.indices || mesh.indices->empty()) {
        if (error_out) *error_out = "Cannot write empty PolyMesh to USDA";
        return false;
    }
    if (const auto parent = std::filesystem::path(path).parent_path(); !parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
    }
    std::ofstream out(path);
    if (!out) {
        if (error_out) *error_out = "Cannot open USDA output: " + path;
        return false;
    }
    const auto& pos = *mesh.positions;
    const auto& idx = *mesh.indices;
    const std::size_t ntris = idx.size() / 3;

    out << "#usda 1.0\n(\n    upAxis = \"Y\"\n    metersPerUnit = 1\n    defaultPrim = \"SeedxelWorld\"\n)\n\n";
    out << "def Xform \"SeedxelWorld\"\n{\n";
    out << "    def Mesh \"SeedxelMesh\"\n    {\n";
    out << "        int[] faceVertexCounts = [";
    for (std::size_t i = 0; i < ntris; ++i) out << (i ? ", " : "") << "3";
    out << "]\n        int[] faceVertexIndices = [";
    for (std::size_t i = 0; i < ntris * 3; ++i) out << (i ? ", " : "") << idx[i];
    out << "]\n        point3f[] points = [";
    for (std::size_t i = 0; i < pos.size(); ++i) {
        out << (i ? ", " : "") << "(" << pos[i].x << ", " << pos[i].y << ", " << pos[i].z << ")";
    }
    out << "]\n";
    if (mesh.normals && mesh.normals->size() == pos.size()) {
        out << "        normal3f[] normals = [";
        for (std::size_t i = 0; i < pos.size(); ++i) {
            const auto& n = (*mesh.normals)[i];
            out << (i ? ", " : "") << "(" << n.x << ", " << n.y << ", " << n.z << ")";
        }
        out << "] (\n            interpolation = \"vertex\"\n        )\n";
    }
    out << "    }\n}\n";
    return static_cast<bool>(out);
}

bool read_mesh_usda(const std::string& path, PolyMesh& out_mesh, std::string* error_out) {
    std::ifstream in(path);
    if (!in) {
        if (error_out) *error_out = "Cannot open USDA file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();

    auto parse_vec3_array = [&](const std::string& key, std::vector<Vec3f>& dst) {
        const auto pos = text.find(key);
        if (pos == std::string::npos) return;
        const auto eq = text.find('=', pos);
        const auto lb = text.find('[', eq);
        const auto rb = text.find(']', lb);
        if (eq == std::string::npos || lb == std::string::npos || rb == std::string::npos) return;
        std::size_t p = lb;
        while ((p = text.find('(', p)) != std::string::npos && p < rb) {
            const auto cp = text.find(')', p);
            if (cp == std::string::npos || cp > rb) break;
            std::string tuple = text.substr(p + 1, cp - p - 1);
            std::replace(tuple.begin(), tuple.end(), ',', ' ');
            std::istringstream ts(tuple);
            Vec3f v{};
            if (ts >> v.x >> v.y >> v.z) dst.push_back(v);
            p = cp + 1;
        }
    };
    auto parse_int_array = [&](const std::string& key, std::vector<uint32_t>& dst) {
        const auto pos = text.find(key);
        if (pos == std::string::npos) return;
        const auto eq = text.find('=', pos);
        const auto lb = text.find('[', eq);
        const auto rb = text.find(']', lb);
        if (eq == std::string::npos || lb == std::string::npos || rb == std::string::npos) return;
        std::string body = text.substr(lb + 1, rb - lb - 1);
        std::replace(body.begin(), body.end(), ',', ' ');
        std::istringstream ts(body);
        uint32_t val = 0;
        while (ts >> val) dst.push_back(val);
    };

    auto pts = std::make_shared<std::vector<Vec3f>>();
    auto nrms = std::make_shared<std::vector<Vec3f>>();
    auto idx = std::make_shared<std::vector<uint32_t>>();
    parse_vec3_array("point3f[] points", *pts);
    parse_vec3_array("normal3f[] normals", *nrms);
    parse_int_array("int[] faceVertexIndices", *idx);

    if (pts->empty() || idx->empty()) {
        if (error_out) *error_out = "USDA file missing points or faceVertexIndices: " + path;
        return false;
    }

    out_mesh = PolyMesh{};
    out_mesh.positions = std::move(pts);
    out_mesh.indices = std::move(idx);
    out_mesh.uvs = std::make_shared<std::vector<Vec2f>>(out_mesh.positions->size(), Vec2f{0.0f, 0.0f});
    out_mesh.material_name = std::filesystem::path(path).stem().string();
    out_mesh.residency = BufferResidency::CpuOnly;
    if (nrms->size() == out_mesh.positions->size()) {
        out_mesh.normals = std::move(nrms);
    } else {
        compute_flat_or_smooth_normals(out_mesh);
    }
    return true;
}

// ============================================================================
// 4. Blender (.blend) Automatic Headless CLI Conversion + Cache
// ============================================================================
bool read_mesh_blend(const std::string& path, PolyMesh& out_mesh, std::string* error_out) {
    if (!std::filesystem::exists(path)) {
        if (error_out) *error_out = "Blender file not found: " + path;
        return false;
    }
    const std::string token = file_mtime_token(path);
    const auto cache_dir = std::filesystem::temp_directory_path() / "seedxel_blend_cache";
    std::error_code ec;
    std::filesystem::create_directories(cache_dir, ec);

    std::string safe_tok = token;
    for (char& c : safe_tok) {
        if (!std::isalnum(static_cast<unsigned char>(c))) c = '_';
    }
    const auto cached_glb = cache_dir / (std::filesystem::path(path).stem().string() + "_" + safe_tok + ".glb");

    if (!std::filesystem::exists(cached_glb)) {
        const auto script = cache_dir / "seedxel_export_blend.py";
        {
            std::ofstream s(script);
            s << "import bpy, sys\n"
              << "out = sys.argv[sys.argv.index('--') + 1]\n"
              << "bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_apply=True)\n";
        }
#ifdef _WIN32
        const std::string cmd = "blender --background \"" + path + "\" --python \"" +
                                script.string() + "\" -- \"" + cached_glb.string() + "\" > NUL 2>&1";
#else
        const std::string cmd = "blender --background \"" + path + "\" --python \"" +
                                script.string() + "\" -- \"" + cached_glb.string() + "\" >/dev/null 2>&1";
#endif
        if (std::system(cmd.c_str()) != 0 || !std::filesystem::exists(cached_glb)) {
            if (error_out) {
                *error_out = "Failed to convert .blend via Blender CLI (ensure 'blender' is on PATH): " + path;
            }
            return false;
        }
    }
    return read_mesh_glb(cached_glb.string(), out_mesh, error_out);
}

// ============================================================================
// 5. Unreal Engine (.uasset / .uobject) Native Package Header Inspector
// ============================================================================
bool inspect_uasset_header(const std::string& path, UAssetHeaderInfo& out_info, std::string* error_out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error_out) *error_out = "Cannot open .uasset/.uobject file: " + path;
        return false;
    }

    auto read_i32 = [&](int32_t& v) -> bool {
        return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), sizeof(v)));
    };
    auto read_u32 = [&](uint32_t& v) -> bool {
        return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), sizeof(v)));
    };
    auto read_fstring = [&](std::string& s) -> bool {
        int32_t len = 0;
        if (!read_i32(len)) return false;
        if (len == 0) { s.clear(); return true; }
        if (len > 0 && len < 4096) {
            s.resize(static_cast<std::size_t>(len));
            if (!in.read(s.data(), len)) return false;
            if (!s.empty() && s.back() == '\0') s.pop_back();
            return true;
        }
        return false;
    };

    uint32_t tag = 0;
    if (!read_u32(tag)) {
        if (error_out) *error_out = "Truncated Unreal package header";
        return false;
    }
    if (tag != 0x9E2A83C1u) {
        if (error_out) *error_out = "Not a valid little-endian Unreal .uasset/.uobject package (bad magic)";
        return false;
    }

    UAssetHeaderInfo info;
    info.valid_ue_package = true;
    read_i32(info.legacy_file_version);
    int32_t legacy_ue3 = 0;
    read_i32(legacy_ue3);
    read_i32(info.file_version_ue4);
    if (info.legacy_file_version <= -8) {
        read_i32(info.file_version_ue5);
        info.is_ue5 = (info.file_version_ue5 > 0);
    }
    int32_t licensee_ver = 0;
    read_i32(licensee_ver);

    // Skip custom version array if present
    int32_t custom_cnt = 0;
    if (read_i32(custom_cnt) && custom_cnt >= 0 && custom_cnt < 1024) {
        in.seekg(static_cast<std::streamoff>(custom_cnt) * 20, std::ios::cur);
    }

    int32_t total_header_size = 0;
    read_i32(total_header_size);
    read_fstring(info.folder_name);
    uint32_t pkg_flags = 0;
    read_u32(pkg_flags);
    read_u32(info.name_count);
    uint32_t name_off = 0;
    read_u32(name_off);

    // Derive Unreal SoftObjectPath (/Game/...) from Content/ folder when present
    std::string norm = std::filesystem::path(path).generic_string();
    const std::string stem = std::filesystem::path(path).stem().string();
    const auto cpos = norm.find("/Content/");
    if (cpos != std::string::npos) {
        std::string rel = norm.substr(cpos + 9);
        const auto dot = rel.rfind('.');
        if (dot != std::string::npos) rel = rel.substr(0, dot);
        info.soft_object_path = "/Game/" + rel + "." + stem;
    } else {
        info.soft_object_path = "/Game/" + stem + "." + stem;
    }

    out_info = std::move(info);
    return true;
}

// ============================================================================
// 5b. Animated OpenUSD (.usda TimeSamples) & UE5 Rigid-Body VAT Pack Exporters
// ============================================================================
namespace {

struct Quat4f {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;
};

Quat4f euler_xyz_to_quat(const Vec3f& r) {
    const float cx = std::cos(r.x * 0.5f), sx = std::sin(r.x * 0.5f);
    const float cy = std::cos(r.y * 0.5f), sy = std::sin(r.y * 0.5f);
    const float cz = std::cos(r.z * 0.5f), sz = std::sin(r.z * 0.5f);
    Quat4f q;
    q.w = cx * cy * cz + sx * sy * sz;
    q.x = sx * cy * cz - cx * sy * sz;
    q.y = cx * sy * cz + sx * cy * sz;
    q.z = cx * cy * sz - sx * sy * cz;
    const float l = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (l > 1e-6f) { q.x /= l; q.y /= l; q.z /= l; q.w /= l; }
    return q;
}

uint8_t pack_u8(float v01) {
    return static_cast<uint8_t>(std::clamp(v01, 0.0f, 1.0f) * 255.0f + 0.5f);
}

} // namespace

bool write_destruction_animated_usda(const std::string& path,
                                     const DestructionScene& scene,
                                     std::string* error_out) {
    if (scene.pieces.empty() || scene.sim_frames == 0 ||
        scene.frame_transforms.size() < scene.pieces.size() * scene.sim_frames) {
        if (error_out) *error_out = "DestructionScene has no valid multi-frame transform cache";
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        if (error_out) *error_out = "Cannot open animated .usda for writing: " + path;
        return false;
    }
    const double fps = (scene.dt > 1e-5f) ? (1.0 / static_cast<double>(scene.dt)) : 60.0;
    const std::size_t np = scene.pieces.size();
    const float rad2deg = 57.2957795f;

    out << "#usda 1.0\n(\n"
        << "    defaultPrim = \"SeedxelDestruction\"\n"
        << "    upAxis = \"Y\"\n"
        << "    metersPerUnit = 1\n"
        << "    startTimeCode = 0\n"
        << "    endTimeCode = " << (scene.sim_frames - 1u) << "\n"
        << "    timeCodesPerSecond = " << fps << "\n"
        << ")\n\n"
        << "def Xform \"SeedxelDestruction\"\n{\n";

    for (std::size_t i = 0; i < np; ++i) {
        const auto& pc = scene.pieces[i];
        out << "    def Mesh \"Piece_" << i << "\"\n    {\n";
        out << "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateXYZ\"]\n";
        out << "        double3 xformOp:translate.timeSamples = {\n";
        for (uint32_t f = 0; f < scene.sim_frames; ++f) {
            const auto& tf = scene.frame_transforms[static_cast<std::size_t>(f) * np + i];
            out << "            " << f << ": (" << tf.pos.x << ", " << tf.pos.y << ", " << tf.pos.z << "),\n";
        }
        out << "        }\n";
        out << "        float3 xformOp:rotateXYZ.timeSamples = {\n";
        for (uint32_t f = 0; f < scene.sim_frames; ++f) {
            const auto& tf = scene.frame_transforms[static_cast<std::size_t>(f) * np + i];
            out << "            " << f << ": (" << tf.rot_rad.x * rad2deg << ", "
                << tf.rot_rad.y * rad2deg << ", " << tf.rot_rad.z * rad2deg << "),\n";
        }
        out << "        }\n";

        if (!pc.local_positions.empty() && !pc.local_indices.empty()) {
            const std::size_t tc = pc.local_indices.size() / 3;
            out << "        int[] faceVertexCounts = [";
            for (std::size_t t = 0; t < tc; ++t) out << (t ? ", " : "") << "3";
            out << "]\n        int[] faceVertexIndices = [";
            for (std::size_t k = 0; k < tc * 3; ++k) out << (k ? ", " : "") << pc.local_indices[k];
            out << "]\n        point3f[] points = [";
            for (std::size_t k = 0; k < pc.local_positions.size(); ++k) {
                const auto& p = pc.local_positions[k];
                out << (k ? ", " : "") << "(" << p.x << ", " << p.y << ", " << p.z << ")";
            }
            out << "]\n";
        }
        out << "    }\n";
    }
    out << "}\n";
    return true;
}

bool write_destruction_vat_pack(const std::string& output_prefix,
                                const DestructionScene& scene,
                                VatExportResult* out_result,
                                std::string* error_out) {
    if (scene.pieces.empty() || scene.sim_frames == 0 ||
        scene.frame_transforms.size() < scene.pieces.size() * scene.sim_frames) {
        if (error_out) *error_out = "DestructionScene has no valid multi-frame transform cache for VAT export";
        return false;
    }

    const uint32_t np = static_cast<uint32_t>(scene.pieces.size());
    const uint32_t nf = scene.sim_frames;
    const std::string pos_png = output_prefix + "_vat_pos.png";
    const std::string rot_png = output_prefix + "_vat_rot.png";
    const std::string meta_json = output_prefix + "_vat_meta.json";
    const std::string rest_glb = output_prefix + "_rest.glb";

    // 1. Compute tight delta-position bounds across all frames & pieces for 8-bit/channel VAT quantization
    Vec3f dmin{1e9f, 1e9f, 1e9f}, dmax{-1e9f, -1e9f, -1e9f};
    for (uint32_t f = 0; f < nf; ++f) {
        for (uint32_t i = 0; i < np; ++i) {
            const Vec3f d = scene.frame_transforms[static_cast<std::size_t>(f) * np + i].pos - scene.pieces[i].initial_pos;
            dmin.x = std::min(dmin.x, d.x); dmin.y = std::min(dmin.y, d.y); dmin.z = std::min(dmin.z, d.z);
            dmax.x = std::max(dmax.x, d.x); dmax.y = std::max(dmax.y, d.y); dmax.z = std::max(dmax.z, d.z);
        }
    }
    const Vec3f span{
        std::max(1e-3f, dmax.x - dmin.x),
        std::max(1e-3f, dmax.y - dmin.y),
        std::max(1e-3f, dmax.z - dmin.z),
    };

    // 2. Pack VAT Position & Quaternion Rotation RGBA8 textures (width = piece_count, height = frame_count)
    std::vector<uint8_t> pos_rgba(static_cast<std::size_t>(np) * nf * 4u, 0u);
    std::vector<uint8_t> rot_rgba(static_cast<std::size_t>(np) * nf * 4u, 0u);
    for (uint32_t f = 0; f < nf; ++f) {
        for (uint32_t i = 0; i < np; ++i) {
            const auto& tf = scene.frame_transforms[static_cast<std::size_t>(f) * np + i];
            const Vec3f d = tf.pos - scene.pieces[i].initial_pos;
            const std::size_t o = (static_cast<std::size_t>(f) * np + i) * 4u;
            pos_rgba[o + 0] = pack_u8((d.x - dmin.x) / span.x);
            pos_rgba[o + 1] = pack_u8((d.y - dmin.y) / span.y);
            pos_rgba[o + 2] = pack_u8((d.z - dmin.z) / span.z);
            pos_rgba[o + 3] = 255u;

            const Quat4f q = euler_xyz_to_quat(tf.rot_rad);
            rot_rgba[o + 0] = pack_u8(q.x * 0.5f + 0.5f);
            rot_rgba[o + 1] = pack_u8(q.y * 0.5f + 0.5f);
            rot_rgba[o + 2] = pack_u8(q.z * 0.5f + 0.5f);
            rot_rgba[o + 3] = pack_u8(q.w * 0.5f + 0.5f);
        }
    }
    if (!write_png_rgba8(pos_png, np, nf, pos_rgba.data(), error_out)) return false;
    if (!write_png_rgba8(rot_png, np, nf, rot_rgba.data(), error_out)) return false;

    // 3. Export Multi-Material Rest-Pose GLB (Exterior Facade vs Fractured Interior Cut material groups!)
    GlbMaterialGroup ext_grp;
    ext_grp.name = "SeedxelFractureExterior_" + scene.fracture_pattern;
    ext_grp.base_color[0] = 0.85f; ext_grp.base_color[1] = 0.83f; ext_grp.base_color[2] = 0.79f;
    ext_grp.roughness = 0.78f;

    GlbMaterialGroup int_grp;
    int_grp.name = "SeedxelFractureInteriorCut_" + scene.fracture_pattern;
    int_grp.base_color[0] = 0.62f; int_grp.base_color[1] = 0.60f; int_grp.base_color[2] = 0.57f;
    int_grp.roughness = 0.94f;

    for (uint32_t i = 0; i < np; ++i) {
        const auto& pc = scene.pieces[i];
        const float vat_u = (static_cast<float>(i) + 0.5f) / static_cast<float>(np);
        const std::size_t tc = pc.local_indices.size() / 3;
        for (std::size_t t = 0; t < tc; ++t) {
            const bool is_int = (t < pc.tri_is_interior.size()) ? (pc.tri_is_interior[t] != 0u) : false;
            GlbMaterialGroup& g = is_int ? int_grp : ext_grp;
            const uint32_t base = static_cast<uint32_t>(g.positions.size());
            for (int k = 0; k < 3; ++k) {
                const uint32_t vi = pc.local_indices[t * 3 + static_cast<std::size_t>(k)];
                if (vi >= pc.local_positions.size()) continue;
                g.positions.push_back(pc.initial_pos + pc.local_positions[vi]);
                g.normals.push_back(vi < pc.local_normals.size() ? pc.local_normals[vi] : Vec3f{0, 1, 0});
                g.uvs.push_back({vat_u, (vi < pc.local_uvs.size()) ? pc.local_uvs[vi].y : 0.0f});
                g.colors.push_back(vi < pc.local_colors.size() ? pc.local_colors[vi] : Vec3f{0.75f, 0.73f, 0.70f});
                g.indices.push_back(base + static_cast<uint32_t>(k));
            }
        }
    }
    std::vector<GlbMaterialGroup> groups;
    if (!ext_grp.indices.empty()) groups.push_back(std::move(ext_grp));
    if (!int_grp.indices.empty()) groups.push_back(std::move(int_grp));
    if (!groups.empty()) {
        if (!write_multi_material_glb(rest_glb, groups, error_out)) return false;
    }

    // 4. Write UE5 VAT + Chaos Geometry Collection Metadata JSON
    std::ofstream jf(meta_json, std::ios::binary);
    if (!jf) {
        if (error_out) *error_out = "Cannot open VAT metadata JSON for writing: " + meta_json;
        return false;
    }
    const double fps = (scene.dt > 1e-5f) ? (1.0 / static_cast<double>(scene.dt)) : 60.0;
    jf << "{\n"
       << "  \"format\": \"SeedxelRBD_VAT_v1\",\n"
       << "  \"unreal_compatible\": \"UE5.5+ RigidBodyVAT & ChaosGeometryCollection\",\n"
       << "  \"fracture_pattern\": \"" << scene.fracture_pattern << "\",\n"
       << "  \"piece_count\": " << np << ",\n"
       << "  \"frame_count\": " << nf << ",\n"
       << "  \"fps\": " << fps << ",\n"
       << "  \"impact_refracture_events\": " << scene.impact_refracture_events << ",\n"
       << "  \"interior_cut_triangles\": " << scene.interior_cut_triangles << ",\n"
       << "  \"rebar_bar_count\": " << scene.rebar_bar_count << ",\n"
       << "  \"pos_bounds_min\": [" << dmin.x << ", " << dmin.y << ", " << dmin.z << "],\n"
       << "  \"pos_bounds_max\": [" << dmax.x << ", " << dmax.y << ", " << dmax.z << "],\n"
       << "  \"textures\": {\"pos\": \"" << std::filesystem::path(pos_png).filename().string()
       << "\", \"rot\": \"" << std::filesystem::path(rot_png).filename().string() << "\"},\n"
       << "  \"rest_mesh\": \"" << std::filesystem::path(rest_glb).filename().string() << "\",\n"
       << "  \"pieces\": [\n";
    for (uint32_t i = 0; i < np; ++i) {
        const auto& pc = scene.pieces[i];
        jf << "    {\"id\": " << pc.id
           << ", \"material\": \"" << pc.material << "\""
           << ", \"level\": " << pc.fracture_level
           << ", \"release_frame\": " << pc.dynamic_release_frame
           << ", \"mass_kg\": " << pc.mass_kg
           << ", \"pivot\": [" << pc.initial_pos.x << ", " << pc.initial_pos.y << ", " << pc.initial_pos.z << "]"
           << ", \"hull_vertices\": " << pc.convex_hull_points.size()
           << "}" << (i + 1u < np ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";

    if (out_result) {
        out_result->pos_texture_path = pos_png;
        out_result->rot_texture_path = rot_png;
        out_result->metadata_json_path = meta_json;
        out_result->rest_glb_path = rest_glb;
        out_result->piece_count = np;
        out_result->frame_count = nf;
    }
    return true;
}

// ============================================================================
// 6. Universal Mesh Dispatcher (.glb, .obj, .fbx, .usda, .blend)
// ============================================================================
bool read_mesh_universal(const std::string& path, PolyMesh& out_mesh, std::string* error_out) {
    const std::string ext = lower_ext(path);
    if (ext == ".glb" || ext == ".gltf") return read_mesh_glb(path, out_mesh, error_out);
    if (ext == ".obj") return read_mesh_obj(path, out_mesh, error_out);
    if (ext == ".fbx") return read_mesh_fbx(path, out_mesh, error_out);
    if (ext == ".usda" || ext == ".usd") return read_mesh_usda(path, out_mesh, error_out);
    if (ext == ".blend") return read_mesh_blend(path, out_mesh, error_out);
    if (error_out) {
        *error_out = "Unsupported mesh extension '" + ext +
                     "' (supported: .glb, .obj, .fbx, .usda, .blend; use inspect_uasset_header for .uasset/.uobject)";
    }
    return false;
}

bool write_mesh_universal(const std::string& path, const PolyMesh& mesh, std::string* error_out) {
    const std::string ext = lower_ext(path);
    if (ext == ".glb") return write_mesh_glb(path, mesh, error_out);
    if (ext == ".obj") return write_mesh_obj(path, mesh, error_out);
    if (ext == ".usda" || ext == ".usd") return write_mesh_usda(path, mesh, error_out);
    if (error_out) {
        *error_out = "Unsupported export extension '" + ext + "' (supported: .glb, .obj, .usda)";
    }
    return false;
}

} // namespace sx::io
