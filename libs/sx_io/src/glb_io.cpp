#include "sx/io/exchange.hpp"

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

bool read_mesh_glb(const std::string& path,
                   PolyMesh& out_mesh,
                   std::string* error_out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error_out) *error_out = "Cannot open GLB file: " + path;
        return false;
    }

    uint32_t header[3] = {0, 0, 0};
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!in || header[0] != kGlbMagic || header[1] != kGlbVersion) {
        if (error_out) *error_out = "Invalid GLB 2.0 header: " + path;
        return false;
    }

    std::string json_text;
    std::vector<uint8_t> bin;
    while (in.peek() != std::char_traits<char>::eof()) {
        uint32_t chdr[2] = {0, 0};
        in.read(reinterpret_cast<char*>(chdr), sizeof(chdr));
        if (!in) break;
        if (chdr[1] == kChunkJson) {
            json_text.resize(chdr[0]);
            in.read(json_text.data(), static_cast<std::streamsize>(chdr[0]));
        } else if (chdr[1] == kChunkBin) {
            bin.resize(chdr[0]);
            in.read(reinterpret_cast<char*>(bin.data()), static_cast<std::streamsize>(chdr[0]));
        } else {
            in.seekg(static_cast<std::streamoff>(chdr[0]), std::ios::cur);
        }
    }

    if (json_text.empty() || bin.empty()) {
        if (error_out) *error_out = "GLB missing JSON or BIN chunk: " + path;
        return false;
    }

    const nlohmann::json gltf = nlohmann::json::parse(json_text);
    if (!gltf.contains("meshes") || gltf["meshes"].empty()) {
        if (error_out) *error_out = "GLB contains no meshes: " + path;
        return false;
    }

    const auto& accessors = gltf.at("accessors");
    const auto& views = gltf.at("bufferViews");
    const auto& prim = gltf["meshes"][0].at("primitives").at(0);
    const auto& attrs = prim.at("attributes");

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

    // POSITION
    std::size_t vcount = 0, stride = 0;
    int comp = 0;
    const uint8_t* pos_ptr = get_slice(attrs.at("POSITION").get<int>(), vcount, comp, stride);
    if (!pos_ptr || comp != 5126) {
        if (error_out) *error_out = "Unsupported POSITION accessor in GLB: " + path;
        return false;
    }
    const std::size_t pos_step = stride ? stride : sizeof(Vec3f);
    auto positions = std::make_shared<std::vector<Vec3f>>(vcount);
    for (std::size_t i = 0; i < vcount; ++i) {
        std::memcpy(&(*positions)[i], pos_ptr + i * pos_step, sizeof(Vec3f));
    }

    std::shared_ptr<std::vector<Vec3f>> normals;
    if (attrs.contains("NORMAL")) {
        std::size_t nc = 0, ns = 0;
        int ncomp = 0;
        if (const uint8_t* ptr = get_slice(attrs.at("NORMAL").get<int>(), nc, ncomp, ns); ptr && ncomp == 5126 && nc == vcount) {
            const std::size_t step = ns ? ns : sizeof(Vec3f);
            normals = std::make_shared<std::vector<Vec3f>>(nc);
            for (std::size_t i = 0; i < nc; ++i) {
                std::memcpy(&(*normals)[i], ptr + i * step, sizeof(Vec3f));
            }
        }
    }

    std::shared_ptr<std::vector<Vec2f>> uvs;
    if (attrs.contains("TEXCOORD_0")) {
        std::size_t uc = 0, us = 0;
        int ucomp = 0;
        if (const uint8_t* ptr = get_slice(attrs.at("TEXCOORD_0").get<int>(), uc, ucomp, us); ptr && ucomp == 5126 && uc == vcount) {
            const std::size_t step = us ? us : sizeof(Vec2f);
            uvs = std::make_shared<std::vector<Vec2f>>(uc);
            for (std::size_t i = 0; i < uc; ++i) {
                std::memcpy(&(*uvs)[i], ptr + i * step, sizeof(Vec2f));
            }
        }
    }

    auto indices = std::make_shared<std::vector<uint32_t>>();
    if (prim.contains("indices")) {
        std::size_t ic = 0, is = 0;
        int icomp = 0;
        const uint8_t* ptr = get_slice(prim.at("indices").get<int>(), ic, icomp, is);
        if (!ptr) {
            if (error_out) *error_out = "Invalid index buffer in GLB: " + path;
            return false;
        }
        indices->resize(ic);
        if (icomp == 5125) {
            const std::size_t step = is ? is : sizeof(uint32_t);
            for (std::size_t i = 0; i < ic; ++i) {
                std::memcpy(&(*indices)[i], ptr + i * step, sizeof(uint32_t));
            }
        } else if (icomp == 5123) {
            const std::size_t step = is ? is : sizeof(uint16_t);
            for (std::size_t i = 0; i < ic; ++i) {
                uint16_t v = 0;
                std::memcpy(&v, ptr + i * step, sizeof(uint16_t));
                (*indices)[i] = v;
            }
        } else {
            if (error_out) *error_out = "Unsupported GLB index componentType";
            return false;
        }
    } else {
        indices->resize(vcount);
        for (std::size_t i = 0; i < vcount; ++i) (*indices)[i] = static_cast<uint32_t>(i);
    }

    out_mesh = PolyMesh{};
    out_mesh.positions = positions;
    out_mesh.normals = normals;
    out_mesh.uvs = uvs;
    out_mesh.indices = indices;
    out_mesh.residency = BufferResidency::CpuOnly;
    return true;
}

} // namespace sx::io
