#include "mesh_util.hpp"
#include "text_scan.hpp"

#include "sx/core/file.hpp"
#include "sx/io/exchange.hpp"

#include <algorithm>

namespace sx::io {

using namespace detail;

// OBJ, FBX and USD put the texture origin at the bottom left; Seedxel, like glTF, at the top left. The flipped
// coordinate is written and read in double precision so that a round trip restores the exact value.

bool write_mesh_obj(const std::string& path, const PolyMesh& mesh, std::string* error_out) {
    if (!check_mesh(mesh, "OBJ", error_out)) return false;
    AtomicFile file;
    if (!file.open(path, error_out)) return false;
    TextWriter out(file);
    std::string name = mesh.material_name.empty() ? "SeedxelMesh" : mesh.material_name;
    std::replace_if(name.begin(), name.end(), [](unsigned char c) { return c < 32; }, ' ');
    out << "# Seedxel Procedural World Engine - Wavefront OBJ\n";
    out << "o " << name << '\n';

    const auto& pos = *mesh.positions;
    const bool has_uv = mesh.uvs && mesh.uvs->size() == pos.size();
    const bool has_nrm = mesh.normals && mesh.normals->size() == pos.size();
    const bool has_col = mesh.colors && mesh.colors->size() == pos.size();
    for (std::size_t i = 0; i < pos.size(); ++i) {
        const Vec3f& p = pos[i];
        out << "v " << p.x << ' ' << p.y << ' ' << p.z;
        if (has_col) {
            const Vec3f& c = (*mesh.colors)[i];
            out << ' ' << c.x << ' ' << c.y << ' ' << c.z;
        }
        out << '\n';
    }
    if (has_uv) {
        for (const auto& uv : *mesh.uvs) out << "vt " << uv.x << ' ' << (1.0 - static_cast<double>(uv.y)) << '\n';
    }
    if (has_nrm) {
        for (const auto& n : *mesh.normals) out << "vn " << n.x << ' ' << n.y << ' ' << n.z << '\n';
    }
    const auto& idx = *mesh.indices;
    for (std::size_t i = 0; i + 2 < idx.size(); i += 3) {
        out << 'f';
        for (std::size_t k = 0; k < 3; ++k) {
            const uint64_t v = uint64_t{idx[i + k]} + 1u;
            out << ' ' << v;
            if (has_uv) out << '/' << v;
            if (has_nrm) out << (has_uv ? "/" : "//") << v;
        }
        out << '\n';
    }
    out.flush();
    return file.commit(error_out);
}

bool read_mesh_obj(const std::string& path, PolyMesh& out_mesh, std::string* error_out) {
    std::string text;
    if (!read_file(path, text, error_out)) return false;

    CornerMesh m;
    bool any_color = false, any_uv = false, any_normal = false;
    std::string object_name, first_material;
    std::vector<Vec3f> corners;
    std::vector<uint32_t> face, triangles; // `face` holds position, uv, normal per corner

    const char* p = text.data();
    const char* const end = p + text.size();
    auto fail = [&](const char* at, const std::string& why) {
        if (error_out) *error_out = "OBJ line " + std::to_string(line_of(text, at)) + ": " + why + " (" + path + ")";
        return false;
    };
    auto skip_blanks = [&] {
        for (; p != end; ++p) {
            if (*p == ' ' || *p == '\t' || *p == '\r') continue;
            // A backslash before the line break continues the statement.
            if (*p == '\\' && end - p > 1 && p[1] == '\n') { ++p; continue; }
            if (*p == '\\' && end - p > 2 && p[1] == '\r' && p[2] == '\n') { p += 2; continue; }
            break;
        }
    };
    auto end_of_statement = [&] { return p == end || *p == '\n' || *p == '#'; };
    // Resolves a 1-based or negative index. A positive one may refer to data further down: checked at the end.
    auto resolve = [&](int64_t index, std::size_t count, uint32_t& out) {
        if (index < 0) index += static_cast<int64_t>(count) + 1;
        if (index < 1 || index > static_cast<int64_t>(kNone)) return false;
        out = static_cast<uint32_t>(index - 1);
        return true;
    };

    while (p != end) {
        skip_blanks();
        const char* const statement = p;
        while (p != end && !(*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == '#')) ++p;
        const std::string_view key(statement, static_cast<std::size_t>(p - statement));
        skip_blanks();
        if (key == "v" || key == "vn") {
            float v[6]{};
            int n = 0;
            while (n < 6 && scan_number(p, end, v[n])) { ++n; skip_blanks(); }
            if (n < 3) return fail(statement, "expected three numbers");
            if (key == "vn") {
                m.normals.push_back({v[0], v[1], v[2]});
            } else {
                m.positions.push_back({v[0], v[1], v[2]});
                m.colors.push_back(n == 6 ? Vec3f{v[3], v[4], v[5]} : Vec3f{1.0f, 1.0f, 1.0f});
                any_color |= n == 6;
            }
        } else if (key == "vt") {
            float u = 0.0f;
            double v = 0.0;
            if (!scan_number(p, end, u)) return fail(statement, "expected a texture coordinate");
            skip_blanks();
            scan_number(p, end, v); // Optional in the format
            m.uvs.push_back({u, static_cast<float>(1.0 - v)});
        } else if (key == "f") {
            face.clear();
            while (!end_of_statement()) {
                uint32_t corner[3] = {kNone, kNone, kNone};
                int64_t index = 0;
                if (!scan_number(p, end, index) || !resolve(index, m.positions.size(), corner[0]))
                    return fail(statement, "invalid vertex index");
                if (p != end && *p == '/') {
                    ++p;
                    if (scan_number(p, end, index)) {
                        if (!resolve(index, m.uvs.size(), corner[1])) return fail(statement, "invalid texture index");
                        any_uv = true;
                    }
                    if (p != end && *p == '/') {
                        ++p;
                        if (scan_number(p, end, index)) {
                            if (!resolve(index, m.normals.size(), corner[2])) return fail(statement, "invalid normal index");
                            any_normal = true;
                        }
                    }
                }
                if (!end_of_statement() && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\\')
                    return fail(statement, "unexpected text in a face");
                face.insert(face.end(), corner, corner + 3);
                skip_blanks();
            }
            const std::size_t count = face.size() / 3;
            if (count < 3) return fail(statement, "a face needs at least three vertices");
            triangles.clear();
            if (count == 3) {
                triangles.assign({0u, 1u, 2u});
            } else {
                corners.clear();
                for (std::size_t i = 0; i < count; ++i) {
                    if (face[i * 3] >= m.positions.size())
                        return fail(statement, "vertex " + std::to_string(face[i * 3] + 1ull) + " is not defined");
                    corners.push_back(m.positions[face[i * 3]]);
                }
                triangulate_polygon(corners, triangles);
            }
            for (const uint32_t c : triangles) {
                m.position_index.push_back(face[c * 3]);
                m.uv_index.push_back(face[c * 3 + 1]);
                m.normal_index.push_back(face[c * 3 + 2]);
            }
        } else if (key == "o" || key == "usemtl") {
            const char* const first = p;
            while (p != end && *p != '\n' && *p != '\r') ++p;
            std::string& name = key == "o" ? object_name : first_material;
            if (name.empty()) name.assign(first, p);
        }
        while (p != end && *p != '\n') ++p;
        if (p != end) ++p;
    }

    if (m.position_index.empty()) {
        if (error_out) *error_out = "OBJ file contains no triangles: " + path;
        return false;
    }
    auto in_range = [&](const std::vector<uint32_t>& index, std::size_t count, const char* what) {
        for (const uint32_t i : index) {
            if (i == kNone || i < count) continue;
            if (error_out)
                *error_out = std::string("OBJ face refers to ") + what + " " + std::to_string(i + 1ull) + " but the file has " +
                             std::to_string(count) + ": " + path;
            return false;
        }
        return true;
    };
    if (!in_range(m.position_index, m.positions.size(), "vertex") || !in_range(m.uv_index, m.uvs.size(), "texture coordinate") ||
        !in_range(m.normal_index, m.normals.size(), "normal"))
        return false;

    if (!any_uv) m.uv_index.clear();
    if (!any_normal) m.normal_index.clear();
    if (any_color) m.color_index = m.position_index;
    else m.colors.clear();
    out_mesh = weld(std::move(m));
    out_mesh.material_name = !first_material.empty() ? first_material : !object_name.empty() ? object_name : file_stem(path);
    return true;
}

} // namespace sx::io
