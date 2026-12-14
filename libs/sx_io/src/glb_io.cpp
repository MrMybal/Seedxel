#include "sx/io/exchange.hpp"
#include "sx/core/image_io.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace sx::io {

namespace {

constexpr uint32_t kGlbMagic = 0x46546C67u;       // "glTF"
constexpr uint32_t kGlbVersion = 2u;
constexpr uint32_t kChunkJson = 0x4E4F534Au;      // "JSON"
constexpr uint32_t kChunkBin = 0x004E4942u;       // "BIN\0"

std::size_t pad4(std::size_t n) {
    return (n + 3u) & ~std::size_t{3u};
}

} // namespace

std::shared_ptr<PolyMesh> heightfield_to_polymesh(const Heightfield& hf,
                                                  const std::vector<float>& heights,
                                                  uint32_t stride) {
    stride = std::max(1u, stride);
    const uint32_t gw = (hf.width - 1u) / stride + 1u;
    const uint32_t gh = (hf.height - 1u) / stride + 1u;
    const std::size_t vcount = static_cast<std::size_t>(gw) * gh;

    auto positions = std::make_shared<std::vector<Vec3f>>(vcount);
    auto normals = std::make_shared<std::vector<Vec3f>>(vcount);
    auto uvs = std::make_shared<std::vector<Vec2f>>(vcount);

    auto sample_h = [&](int32_t x, int32_t y) -> float {
        const int32_t cx = std::clamp(x, 0, static_cast<int32_t>(hf.width) - 1);
        const int32_t cy = std::clamp(y, 0, static_cast<int32_t>(hf.height) - 1);
        return heights[static_cast<std::size_t>(cy) * hf.width + static_cast<std::size_t>(cx)];
    };

    const float cell_x = hf.cell_size_x();
    const float cell_z = hf.cell_size_z();

    for (uint32_t gy = 0; gy < gh; ++gy) {
        const uint32_t sy = std::min(gy * stride, hf.height - 1u);
        const float v = static_cast<float>(sy) / std::max(1.0f, static_cast<float>(hf.height - 1u));
        for (uint32_t gx = 0; gx < gw; ++gx) {
            const uint32_t sx = std::min(gx * stride, hf.width - 1u);
            const float u = static_cast<float>(sx) / std::max(1.0f, static_cast<float>(hf.width - 1u));
            const std::size_t vi = static_cast<std::size_t>(gy) * gw + gx;

            const float h = sample_h(static_cast<int32_t>(sx), static_cast<int32_t>(sy));
            (*positions)[vi] = {u * hf.world_size_x, h, v * hf.world_size_z};
            (*uvs)[vi] = {u, v};

            const float dx = (sample_h(static_cast<int32_t>(sx) + 1, static_cast<int32_t>(sy)) -
                              sample_h(static_cast<int32_t>(sx) - 1, static_cast<int32_t>(sy))) /
                             std::max(1e-4f, 2.0f * cell_x);
            const float dz = (sample_h(static_cast<int32_t>(sx), static_cast<int32_t>(sy) + 1) -
                              sample_h(static_cast<int32_t>(sx), static_cast<int32_t>(sy) - 1)) /
                             std::max(1e-4f, 2.0f * cell_z);
            (*normals)[vi] = normalize({-dx, 1.0f, -dz});
        }
    }

    auto indices = std::make_shared<std::vector<uint32_t>>();
    indices->reserve(static_cast<std::size_t>(gw - 1u) * (gh - 1u) * 6u);
    for (uint32_t gy = 0; gy + 1u < gh; ++gy) {
        for (uint32_t gx = 0; gx + 1u < gw; ++gx) {
            const uint32_t i00 = gy * gw + gx;
            const uint32_t i10 = i00 + 1u;
            const uint32_t i01 = i00 + gw;
            const uint32_t i11 = i01 + 1u;
            // Counter-clockwise winding facing +Y
            indices->push_back(i00);
            indices->push_back(i01);
            indices->push_back(i10);
            indices->push_back(i10);
            indices->push_back(i01);
            indices->push_back(i11);
        }
    }

    auto mesh = std::make_shared<PolyMesh>();
    mesh->positions = positions;
    mesh->normals = normals;
    mesh->uvs = uvs;
    mesh->indices = indices;
    mesh->material_name = "SeedxelTerrain";
    mesh->residency = BufferResidency::CpuOnly;
    return mesh;
}

bool write_mesh_glb(const std::string& path,
                    const PolyMesh& mesh,
                    std::string* error_out) {
    if (!mesh.positions || mesh.positions->empty() || !mesh.indices || mesh.indices->empty()) {
        if (error_out) *error_out = "Cannot export empty PolyMesh to GLB";
        return false;
    }

    std::error_code ec;
    const std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }

    const auto& pos = *mesh.positions;
    const auto& idx = *mesh.indices;
    const bool has_normals = mesh.normals && mesh.normals->size() == pos.size();
    const bool has_uvs = mesh.uvs && mesh.uvs->size() == pos.size();
    const Bounds3f b = mesh.compute_bounds();

    std::vector<uint8_t> bin;
    auto append_blob = [&](const void* src, std::size_t bytes) -> std::size_t {
        const std::size_t off = bin.size();
        bin.resize(pad4(off + bytes), 0u);
        std::memcpy(bin.data() + off, src, bytes);
        return off;
    };

    nlohmann::json buffer_views = nlohmann::json::array();
    nlohmann::json accessors = nlohmann::json::array();
    nlohmann::json attributes = nlohmann::json::object();

    // 0: POSITION
    const std::size_t pos_bytes = pos.size() * sizeof(Vec3f);
    const std::size_t pos_off = append_blob(pos.data(), pos_bytes);
    buffer_views.push_back({{"buffer", 0}, {"byteOffset", pos_off}, {"byteLength", pos_bytes}, {"target", 34962}});
    accessors.push_back({
        {"bufferView", 0},
        {"componentType", 5126},
        {"count", pos.size()},
        {"type", "VEC3"},
        {"min", {b.min_pt.x, b.min_pt.y, b.min_pt.z}},
        {"max", {b.max_pt.x, b.max_pt.y, b.max_pt.z}},
    });
    attributes["POSITION"] = 0;

    if (has_normals) {
        const std::size_t n_bytes = mesh.normals->size() * sizeof(Vec3f);
        const std::size_t n_off = append_blob(mesh.normals->data(), n_bytes);
        const auto bv_i = buffer_views.size();
        const auto ac_i = accessors.size();
        buffer_views.push_back({{"buffer", 0}, {"byteOffset", n_off}, {"byteLength", n_bytes}, {"target", 34962}});
        accessors.push_back({{"bufferView", bv_i}, {"componentType", 5126}, {"count", mesh.normals->size()}, {"type", "VEC3"}});
        attributes["NORMAL"] = ac_i;
    }

    if (has_uvs) {
        const std::size_t uv_bytes = mesh.uvs->size() * sizeof(Vec2f);
        const std::size_t uv_off = append_blob(mesh.uvs->data(), uv_bytes);
        const auto bv_i = buffer_views.size();
        const auto ac_i = accessors.size();
        buffer_views.push_back({{"buffer", 0}, {"byteOffset", uv_off}, {"byteLength", uv_bytes}, {"target", 34962}});
        accessors.push_back({{"bufferView", bv_i}, {"componentType", 5126}, {"count", mesh.uvs->size()}, {"type", "VEC2"}});
        attributes["TEXCOORD_0"] = ac_i;
    }

    // Indices (uint32)
    const std::size_t idx_bytes = idx.size() * sizeof(uint32_t);
    const std::size_t idx_off = append_blob(idx.data(), idx_bytes);
    const auto idx_bv = buffer_views.size();
    const auto idx_ac = accessors.size();
    buffer_views.push_back({{"buffer", 0}, {"byteOffset", idx_off}, {"byteLength", idx_bytes}, {"target", 34963}});
    accessors.push_back({{"bufferView", idx_bv}, {"componentType", 5125}, {"count", idx.size()}, {"type", "SCALAR"}});

    nlohmann::json gltf{
        {"asset", {{"version", "2.0"}, {"generator", "Seedxel 0.1.0"}}},
        {"scene", 0},
        {"scenes", nlohmann::json::array({{{"nodes", {0}}}})},
        {"nodes", nlohmann::json::array({{{"mesh", 0}, {"name", mesh.material_name.empty() ? "SeedxelMesh" : mesh.material_name}}})},
        {"meshes", nlohmann::json::array({{{"primitives", nlohmann::json::array({{{"attributes", attributes}, {"indices", idx_ac}, {"material", 0}}})}}})},
        {"materials", nlohmann::json::array({{{"name", mesh.material_name.empty() ? "SeedxelMaterial" : mesh.material_name},
                                              {"pbrMetallicRoughness", {{"baseColorFactor", {0.75, 0.75, 0.75, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.85}}}}})},
        {"buffers", nlohmann::json::array({{{"byteLength", bin.size()}}})},
        {"bufferViews", std::move(buffer_views)},
        {"accessors", std::move(accessors)},
    };

    std::string json_str = gltf.dump();
    while ((json_str.size() & 3u) != 0u) {
        json_str.push_back(' ');
    }

    const uint32_t json_len = static_cast<uint32_t>(json_str.size());
    const uint32_t bin_len = static_cast<uint32_t>(bin.size());
    const uint32_t total_len = 12u + 8u + json_len + 8u + bin_len;

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        if (error_out) *error_out = "Cannot open GLB output file: " + path;
        return false;
    }

    const uint32_t header[3] = {kGlbMagic, kGlbVersion, total_len};
    const uint32_t json_hdr[2] = {json_len, kChunkJson};
    const uint32_t bin_hdr[2] = {bin_len, kChunkBin};

    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(reinterpret_cast<const char*>(json_hdr), sizeof(json_hdr));
    out.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));
    out.write(reinterpret_cast<const char*>(bin_hdr), sizeof(bin_hdr));
    out.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    return static_cast<bool>(out);
}

bool write_multi_material_glb(const std::string& path,
                              const std::vector<GlbMaterialGroup>& groups,
                              std::string* error_out) {
    std::size_t non_empty = 0;
    for (const auto& g : groups) {
        if (!g.positions.empty() && !g.indices.empty()) ++non_empty;
    }
    if (non_empty == 0) {
        if (error_out) *error_out = "Cannot export empty multi-material GLB";
        return false;
    }

    std::error_code ec;
    const std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);

    std::vector<uint8_t> bin;
    auto append_blob = [&](const void* src, std::size_t bytes) -> std::size_t {
        const std::size_t off = bin.size();
        bin.resize(pad4(off + bytes), 0u);
        std::memcpy(bin.data() + off, src, bytes);
        return off;
    };

    nlohmann::json buffer_views = nlohmann::json::array();
    nlohmann::json accessors = nlohmann::json::array();
    nlohmann::json materials = nlohmann::json::array();
    nlohmann::json primitives = nlohmann::json::array();
    nlohmann::json images = nlohmann::json::array();
    nlohmann::json textures = nlohmann::json::array();

    auto embed_png_texture = [&](const std::vector<uint8_t>& png_bytes) -> int {
        if (png_bytes.empty()) return -1;
        const int bv_idx = static_cast<int>(buffer_views.size());
        const std::size_t off = append_blob(png_bytes.data(), png_bytes.size());
        buffer_views.push_back({{"buffer", 0}, {"byteOffset", off}, {"byteLength", png_bytes.size()}});
        const int img_idx = static_cast<int>(images.size());
        images.push_back({{"bufferView", bv_idx}, {"mimeType", "image/png"}});
        const int tex_idx = static_cast<int>(textures.size());
        textures.push_back({{"sampler", 0}, {"source", img_idx}});
        return tex_idx;
    };

    auto push_view_acc = [&](const void* data, std::size_t bytes, std::size_t count, int comp_type,
                             const char* type_str, int target, const nlohmann::json* min_v = nullptr,
                             const nlohmann::json* max_v = nullptr) -> int {
        const int bv_idx = static_cast<int>(buffer_views.size());
        const std::size_t off = append_blob(data, bytes);
        buffer_views.push_back({{"buffer", 0}, {"byteOffset", off}, {"byteLength", bytes}, {"target", target}});
        const int acc_idx = static_cast<int>(accessors.size());
        nlohmann::json acc = {{"bufferView", bv_idx}, {"componentType", comp_type}, {"count", count}, {"type", type_str}};
        if (min_v) acc["min"] = *min_v;
        if (max_v) acc["max"] = *max_v;
        accessors.push_back(std::move(acc));
        return acc_idx;
    };

    for (const auto& g : groups) {
        if (g.positions.empty() || g.indices.empty()) continue;

        const int mat_idx = static_cast<int>(materials.size());
        nlohmann::json pbr = {
            {"baseColorFactor", {g.base_color[0], g.base_color[1], g.base_color[2], g.base_color[3]}},
            {"metallicFactor", g.metallic},
            {"roughnessFactor", g.roughness},
        };
        const int alb_tex = embed_png_texture(g.albedo_png);
        if (alb_tex >= 0) pbr["baseColorTexture"] = {{"index", alb_tex}};

        nlohmann::json mat = {
            {"name", g.name.empty() ? "SeedxelMat" : g.name},
            {"pbrMetallicRoughness", std::move(pbr)},
            {"doubleSided", true},
        };
        const int nrm_tex = embed_png_texture(g.normal_png);
        if (nrm_tex >= 0) mat["normalTexture"] = {{"index", nrm_tex}, {"scale", 1.0}};
        if (g.emissive[0] > 0.0f || g.emissive[1] > 0.0f || g.emissive[2] > 0.0f) {
            mat["emissiveFactor"] = {g.emissive[0], g.emissive[1], g.emissive[2]};
        }
        materials.push_back(std::move(mat));

        Bounds3f b;
        for (const auto& pt : g.positions) b.expand(pt);
        nlohmann::json jmin = {b.min_pt.x, b.min_pt.y, b.min_pt.z};
        nlohmann::json jmax = {b.max_pt.x, b.max_pt.y, b.max_pt.z};

        nlohmann::json attrs = nlohmann::json::object();
        attrs["POSITION"] = push_view_acc(g.positions.data(), g.positions.size() * sizeof(Vec3f), g.positions.size(), 5126, "VEC3", 34962, &jmin, &jmax);
        if (g.normals.size() == g.positions.size()) {
            attrs["NORMAL"] = push_view_acc(g.normals.data(), g.normals.size() * sizeof(Vec3f), g.normals.size(), 5126, "VEC3", 34962);
        }
        if (g.uvs.size() == g.positions.size()) {
            attrs["TEXCOORD_0"] = push_view_acc(g.uvs.data(), g.uvs.size() * sizeof(Vec2f), g.uvs.size(), 5126, "VEC2", 34962);
        }
        if (g.colors.size() == g.positions.size()) {
            attrs["COLOR_0"] = push_view_acc(g.colors.data(), g.colors.size() * sizeof(Vec3f), g.colors.size(), 5126, "VEC3", 34962);
        }
        const int idx_acc = push_view_acc(g.indices.data(), g.indices.size() * sizeof(uint32_t), g.indices.size(), 5125, "SCALAR", 34963);
        primitives.push_back({{"attributes", std::move(attrs)}, {"indices", idx_acc}, {"material", mat_idx}});
    }

    nlohmann::json gltf = {
        {"asset", {{"version", "2.0"}, {"generator", "Seedxel Multi-Material PBR GLB Exporter"}}},
        {"scene", 0},
        {"scenes", {{{"nodes", {0}}}}},
        {"nodes", {{{"mesh", 0}, {"name", "SeedxelAAAScene"}}}},
        {"materials", std::move(materials)},
        {"meshes", {{{"name", "SeedxelAAAScene"}, {"primitives", std::move(primitives)}}}},
        {"buffers", {{{"byteLength", bin.size()}}}},
        {"bufferViews", std::move(buffer_views)},
        {"accessors", std::move(accessors)},
    };
    if (!images.empty()) {
        gltf["images"] = std::move(images);
        gltf["textures"] = std::move(textures);
        gltf["samplers"] = nlohmann::json::array({{
            {"magFilter", 9729},
            {"minFilter", 9987},
            {"wrapS", 10497},
            {"wrapT", 10497},
        }});
    }

    std::string json_str = gltf.dump();
    const std::size_t json_padded = pad4(json_str.size());
    json_str.append(json_padded - json_str.size(), ' ');

    const uint32_t json_len = static_cast<uint32_t>(json_str.size());
    const uint32_t bin_len = static_cast<uint32_t>(bin.size());
    const uint32_t total_len = 12u + 8u + json_len + 8u + bin_len;

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        if (error_out) *error_out = "Cannot open multi-material GLB for write: " + path;
        return false;
    }
    const uint32_t header[3] = {kGlbMagic, kGlbVersion, total_len};
    const uint32_t json_hdr[2] = {json_len, kChunkJson};
    const uint32_t bin_hdr[2] = {bin_len, kChunkBin};
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(reinterpret_cast<const char*>(json_hdr), sizeof(json_hdr));
    out.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));
    out.write(reinterpret_cast<const char*>(bin_hdr), sizeof(bin_hdr));
    out.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    return static_cast<bool>(out);
}

namespace {

bool read_glb_json(std::ifstream& in, nlohmann::json& gltf, std::string* error_out) {
    in.seekg(0, std::ios::end);
    const auto size = in.tellg();
    in.seekg(0);
    uint32_t header[5]{};
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!in || header[0] != kGlbMagic || header[1] != kGlbVersion || header[2] != size ||
        header[4] != kChunkJson || header[3] > header[2] - sizeof(header)) {
        if (error_out) *error_out = "Invalid GLB 2.0 header or JSON chunk";
        return false;
    }
    std::string text(header[3], ' ');
    in.read(text.data(), static_cast<std::streamsize>(text.size()));
    gltf = nlohmann::json::parse(text, nullptr, false);
    if (!in || !gltf.is_object()) {
        if (error_out) *error_out = "Invalid glTF JSON";
        return false;
    }
    return true;
}

} // namespace

bool inspect_scene_glb(const std::string& path, GlbSceneInfo& info, std::string* error_out) {
    std::ifstream in(path, std::ios::binary);
    nlohmann::json gltf;
    if (!read_glb_json(in, gltf, error_out)) return false;
    info = {};
    for (const auto& material : gltf["materials"]) {
        if (material.contains("name") && material["name"].is_string())
            info.material_slots.push_back(material["name"].get<std::string>());
    }
    for (const auto& image : gltf["images"]) {
        if (image.contains("bufferView")) ++info.embedded_images;
    }
    info.textures = gltf["textures"].size();
    return true;
}

bool read_mesh_glb(const std::string& path,
                   PolyMesh& out_mesh,
                   std::string* error_out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error_out) *error_out = "Cannot open GLB file: " + path;
        return false;
    }
    nlohmann::json gltf;
    if (!read_glb_json(in, gltf, error_out)) return false;
    std::vector<uint8_t> bin;
    while (in.peek() != std::char_traits<char>::eof()) {
        uint32_t chdr[2] = {0, 0};
        in.read(reinterpret_cast<char*>(chdr), sizeof(chdr));
        if (!in) break;
        if (chdr[1] == kChunkBin) {
            bin.resize(chdr[0]);
            in.read(reinterpret_cast<char*>(bin.data()), static_cast<std::streamsize>(chdr[0]));
            if (!in) bin.clear();
            break;
        }
        in.seekg(static_cast<std::streamoff>(chdr[0]), std::ios::cur);
    }
    if (bin.empty()) {
        if (error_out) *error_out = "GLB missing BIN chunk: " + path;
        return false;
    }

    if (!gltf.contains("meshes") || gltf["meshes"].empty()) {
        if (error_out) *error_out = "GLB contains no meshes: " + path;
        return false;
    }

    const auto& accessors = gltf.at("accessors");
    const auto& views = gltf.at("bufferViews");
    const auto& prims = gltf["meshes"][0].at("primitives");

    auto get_slice = [&](int acc_idx, std::size_t& out_count, int& out_comp, std::size_t& out_stride) -> const uint8_t* {
        const auto& acc = accessors.at(static_cast<std::size_t>(acc_idx));
        const auto& bv = views.at(acc.at("bufferView").get<std::size_t>());
        out_count = acc.at("count").get<std::size_t>();
        out_comp = acc.at("componentType").get<int>();
        const std::size_t off = bv.value("byteOffset", std::size_t{0}) + acc.value("byteOffset", std::size_t{0});
        out_stride = bv.value("byteStride", std::size_t{0});
        if (off >= bin.size()) return nullptr;
        return bin.data() + off;
    };

    auto positions = std::make_shared<std::vector<Vec3f>>();
    auto normals = std::make_shared<std::vector<Vec3f>>();
    auto uvs = std::make_shared<std::vector<Vec2f>>();
    auto indices = std::make_shared<std::vector<uint32_t>>();
    bool all_have_normals = true;
    bool all_have_uvs = true;

    for (const auto& prim : prims) {
        const auto& attrs = prim.at("attributes");
        const uint32_t base_v = static_cast<uint32_t>(positions->size());

        std::size_t vcount = 0, stride = 0;
        int comp = 0;
        const uint8_t* pos_ptr = get_slice(attrs.at("POSITION").get<int>(), vcount, comp, stride);
        if (!pos_ptr || comp != 5126) {
            if (error_out) *error_out = "Unsupported POSITION accessor in GLB: " + path;
            return false;
        }
        const std::size_t pos_step = stride ? stride : sizeof(Vec3f);
        positions->resize(base_v + vcount);
        for (std::size_t i = 0; i < vcount; ++i) {
            std::memcpy(&(*positions)[base_v + i], pos_ptr + i * pos_step, sizeof(Vec3f));
        }

        if (attrs.contains("NORMAL")) {
            std::size_t nc = 0, ns = 0;
            int ncomp = 0;
            if (const uint8_t* ptr = get_slice(attrs.at("NORMAL").get<int>(), nc, ncomp, ns); ptr && ncomp == 5126 && nc == vcount) {
                const std::size_t step = ns ? ns : sizeof(Vec3f);
                normals->resize(base_v + nc);
                for (std::size_t i = 0; i < nc; ++i) std::memcpy(&(*normals)[base_v + i], ptr + i * step, sizeof(Vec3f));
            } else {
                all_have_normals = false;
            }
        } else {
            all_have_normals = false;
        }

        if (attrs.contains("TEXCOORD_0")) {
            std::size_t uc = 0, us = 0;
            int ucomp = 0;
            if (const uint8_t* ptr = get_slice(attrs.at("TEXCOORD_0").get<int>(), uc, ucomp, us); ptr && ucomp == 5126 && uc == vcount) {
                const std::size_t step = us ? us : sizeof(Vec2f);
                uvs->resize(base_v + uc);
                for (std::size_t i = 0; i < uc; ++i) std::memcpy(&(*uvs)[base_v + i], ptr + i * step, sizeof(Vec2f));
            } else {
                all_have_uvs = false;
            }
        } else {
            all_have_uvs = false;
        }

        if (prim.contains("indices")) {
            std::size_t ic = 0, is = 0;
            int icomp = 0;
            const uint8_t* ptr = get_slice(prim.at("indices").get<int>(), ic, icomp, is);
            if (!ptr) {
                if (error_out) *error_out = "Invalid index buffer in GLB: " + path;
                return false;
            }
            const std::size_t base_i = indices->size();
            indices->resize(base_i + ic);
            if (icomp == 5125) {
                const std::size_t step = is ? is : sizeof(uint32_t);
                for (std::size_t i = 0; i < ic; ++i) {
                    uint32_t v = 0;
                    std::memcpy(&v, ptr + i * step, sizeof(uint32_t));
                    (*indices)[base_i + i] = base_v + v;
                }
            } else if (icomp == 5123) {
                const std::size_t step = is ? is : sizeof(uint16_t);
                for (std::size_t i = 0; i < ic; ++i) {
                    uint16_t v = 0;
                    std::memcpy(&v, ptr + i * step, sizeof(uint16_t));
                    (*indices)[base_i + i] = base_v + v;
                }
            } else {
                if (error_out) *error_out = "Unsupported GLB index componentType";
                return false;
            }
        } else {
            const std::size_t base_i = indices->size();
            indices->resize(base_i + vcount);
            for (std::size_t i = 0; i < vcount; ++i) (*indices)[base_i + i] = base_v + static_cast<uint32_t>(i);
        }
    }

    out_mesh = PolyMesh{};
    out_mesh.positions = positions;
    if (all_have_normals && normals->size() == positions->size()) out_mesh.normals = normals;
    if (all_have_uvs && uvs->size() == positions->size()) out_mesh.uvs = uvs;
    out_mesh.indices = indices;
    out_mesh.residency = BufferResidency::CpuOnly;
    return true;
}

bool synthesize_procedural_pbr_pngs(const std::string& material_preset,
                                    uint32_t size,
                                    std::vector<uint8_t>& out_albedo_png,
                                    std::vector<uint8_t>& out_normal_png) {
    const uint32_t S = std::clamp(size, 32u, 1024u);
    std::vector<float> height_map(static_cast<std::size_t>(S) * S, 0.5f);
    std::vector<uint8_t> albedo(static_cast<std::size_t>(S) * S * 4u, 255u);

    auto hash2 = [](uint32_t x, uint32_t y) -> float {
        uint32_t h = x * 374761393u + y * 668265263u;
        h = (h ^ (h >> 13u)) * 1274126177u;
        return static_cast<float>((h ^ (h >> 16u)) & 0xFFFFu) / 65535.0f;
    };

    for (uint32_t y = 0; y < S; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(S);
        for (uint32_t x = 0; x < S; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(S);
            const float grain = hash2(x, y);
            const std::size_t idx = static_cast<std::size_t>(y) * S + x;
            float r = 0.85f, g = 0.85f, b = 0.85f, h = 0.5f;

            if (material_preset == "asphalt") {
                const float agg = 0.86f + 0.24f * grain;
                const bool center_dash = (std::abs(u - 0.5f) < 0.025f) && (std::fmod(v * 4.0f, 1.0f) < 0.52f);
                const bool edge_line = (u < 0.04f || u > 0.96f);
                r = g = b = center_dash ? 0.92f : (edge_line ? 0.84f : 0.78f * agg);
                h = 0.45f + 0.18f * grain + (center_dash ? 0.04f : 0.0f);
            } else if (material_preset == "masonry") {
                const uint32_t row = static_cast<uint32_t>(v * 8.0f);
                const float fu = std::fmod(u * 4.0f + ((row & 1u) ? 0.5f : 0.0f), 1.0f);
                const float fv = std::fmod(v * 8.0f, 1.0f);
                const bool mortar = (fu < 0.05f || fv < 0.08f);
                const float tone = 0.88f + 0.12f * hash2(static_cast<uint32_t>(u * 4.0f), row);
                r = mortar ? 0.74f : 0.96f * tone;
                g = mortar ? 0.72f : 0.94f * tone;
                b = mortar ? 0.68f : 0.90f * tone;
                h = mortar ? 0.18f : (0.72f + 0.10f * grain);
            } else if (material_preset == "glass") {
                const float fu = std::fmod(u * 4.0f, 1.0f);
                const float fv = std::fmod(v * 4.0f, 1.0f);
                const bool mullion = (fu < 0.06f || fv < 0.07f);
                r = mullion ? 0.55f : (0.86f + 0.10f * v);
                g = mullion ? 0.58f : (0.90f + 0.08f * v);
                b = mullion ? 0.64f : (0.96f + 0.04f * v);
                h = mullion ? 0.82f : 0.35f;
            } else if (material_preset == "roof") {
                const uint32_t row = static_cast<uint32_t>(v * 10.0f);
                const float fu = std::fmod(u * 8.0f + ((row & 1u) ? 0.5f : 0.0f), 1.0f);
                const float fv = std::fmod(v * 10.0f, 1.0f);
                const bool seam = (fu < 0.06f || fv < 0.10f);
                const float tone = 0.86f + 0.14f * hash2(static_cast<uint32_t>(u * 8.0f), row);
                r = g = b = seam ? 0.68f : (0.94f * tone);
                h = seam ? 0.20f : (0.55f + 0.35f * fv);
            } else { // concrete / flagstones
                const float fu = std::fmod(u * 4.0f, 1.0f);
                const float fv = std::fmod(v * 4.0f, 1.0f);
                const bool joint = (fu < 0.035f || fv < 0.035f);
                r = g = b = joint ? 0.72f : (0.92f + 0.08f * grain);
                h = joint ? 0.22f : (0.62f + 0.08f * grain);
            }

            height_map[idx] = h;
            const std::size_t o = idx * 4u;
            albedo[o + 0] = static_cast<uint8_t>(std::clamp(r * 255.0f, 0.0f, 255.0f));
            albedo[o + 1] = static_cast<uint8_t>(std::clamp(g * 255.0f, 0.0f, 255.0f));
            albedo[o + 2] = static_cast<uint8_t>(std::clamp(b * 255.0f, 0.0f, 255.0f));
            albedo[o + 3] = 255u;
        }
    }

    // Derive crisp Tangent-Space Normal Map from procedural height_map via wrap-around finite differences
    std::vector<uint8_t> normal_rgba(static_cast<std::size_t>(S) * S * 4u, 255u);
    const float bump_str = 2.6f;
    for (uint32_t y = 0; y < S; ++y) {
        const uint32_t ym = (y + S - 1u) % S;
        const uint32_t yp = (y + 1u) % S;
        for (uint32_t x = 0; x < S; ++x) {
            const uint32_t xm = (x + S - 1u) % S;
            const uint32_t xp = (x + 1u) % S;
            const float dx = (height_map[static_cast<std::size_t>(y) * S + xp] - height_map[static_cast<std::size_t>(y) * S + xm]) * bump_str;
            const float dy = (height_map[static_cast<std::size_t>(yp) * S + x] - height_map[static_cast<std::size_t>(ym) * S + x]) * bump_str;
            const float nx = -dx, ny = -dy, nz = 1.0f;
            const float inv = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
            const std::size_t o = (static_cast<std::size_t>(y) * S + x) * 4u;
            normal_rgba[o + 0] = static_cast<uint8_t>(std::clamp((nx * inv * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            normal_rgba[o + 1] = static_cast<uint8_t>(std::clamp((ny * inv * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            normal_rgba[o + 2] = static_cast<uint8_t>(std::clamp((nz * inv * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            normal_rgba[o + 3] = 255u;
        }
    }

    return encode_png_rgba8(S, S, albedo.data(), out_albedo_png) &&
           encode_png_rgba8(S, S, normal_rgba.data(), out_normal_png);
}

} // namespace sx::io
