#include "sx/io/exchange.hpp"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>

namespace sx::io {

bool load_modular_kit(const std::string& kit_json_path,
                      ModularKit& out_kit,
                      bool load_piece_meshes,
                      std::string* error_out) {
    std::ifstream in(kit_json_path);
    if (!in) {
        if (error_out) *error_out = "Cannot open modular kit manifest: " + kit_json_path;
        return false;
    }

    nlohmann::json j;
    try {
        in >> j;
    } catch (const std::exception& e) {
        if (error_out) *error_out = std::string("Invalid JSON in modular kit: ") + e.what();
        return false;
    }

    const std::filesystem::path base_dir = std::filesystem::path(kit_json_path).parent_path();

    ModularKit kit;
    kit.name = j.value("name", std::filesystem::path(kit_json_path).stem().string());
    kit.source_path = kit_json_path;
    kit.base_grid_unit = j.value("base_grid_unit", 4.0f);
    kit.floor_height = j.value("floor_height", 3.0f);

    if (j.contains("pieces") && j["pieces"].is_array()) {
        for (const auto& jp : j["pieces"]) {
            ModularPieceDef p;
            p.id = jp.at("id").get<std::string>();
            const std::string rel_glb = jp.value("glb", std::string{});
            if (!rel_glb.empty()) {
                std::filesystem::path gp(rel_glb);
                if (gp.is_relative()) gp = base_dir / gp;
                p.glb_path = gp.lexically_normal().string();
            }
            if (jp.contains("grid_size") && jp["grid_size"].is_array() && jp["grid_size"].size() == 3) {
                p.grid_size = {jp["grid_size"][0].get<float>(),
                               jp["grid_size"][1].get<float>(),
                               jp["grid_size"][2].get<float>()};
            }
            if (jp.contains("tags") && jp["tags"].is_array()) {
                for (const auto& t : jp["tags"]) p.tags.push_back(t.get<std::string>());
            }
            if (jp.contains("sockets") && jp["sockets"].is_array()) {
                for (const auto& js : jp["sockets"]) {
                    ModularSocket s;
                    s.name = js.value("name", std::string{});
                    s.socket_type = js.value("type", std::string{});
                    if (js.contains("pos") && js["pos"].is_array() && js["pos"].size() == 3) {
                        s.position = {js["pos"][0].get<float>(), js["pos"][1].get<float>(), js["pos"][2].get<float>()};
                    }
                    if (js.contains("normal") && js["normal"].is_array() && js["normal"].size() == 3) {
                        s.normal = {js["normal"][0].get<float>(), js["normal"][1].get<float>(), js["normal"][2].get<float>()};
                    }
                    p.sockets.push_back(std::move(s));
                }
            }

            if (load_piece_meshes && !p.glb_path.empty()) {
                auto mesh = std::make_shared<PolyMesh>();
                if (!read_mesh_glb(p.glb_path, *mesh, error_out)) {
                    return false;
                }
                p.loaded_mesh = std::move(mesh);
            }

            kit.pieces.push_back(std::move(p));
        }
    }

    out_kit = std::move(kit);
    return true;
}

bool save_modular_kit(const std::string& kit_json_path,
                      const ModularKit& kit,
                      std::string* error_out) {
    std::error_code ec;
    const std::filesystem::path p(kit_json_path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }

    nlohmann::json pieces = nlohmann::json::array();
    for (const auto& piece : kit.pieces) {
        nlohmann::json sockets = nlohmann::json::array();
        for (const auto& s : piece.sockets) {
            sockets.push_back({
                {"name", s.name},
                {"type", s.socket_type},
                {"pos", {s.position.x, s.position.y, s.position.z}},
                {"normal", {s.normal.x, s.normal.y, s.normal.z}},
            });
        }
        pieces.push_back({
            {"id", piece.id},
            {"glb", piece.glb_path},
            {"grid_size", {piece.grid_size.x, piece.grid_size.y, piece.grid_size.z}},
            {"tags", piece.tags},
            {"sockets", std::move(sockets)},
        });
    }

    nlohmann::json j{
        {"schema", "seedxel.modular_kit.v1"},
        {"name", kit.name},
        {"base_grid_unit", kit.base_grid_unit},
        {"floor_height", kit.floor_height},
        {"pieces", std::move(pieces)},
    };

    std::ofstream out(kit_json_path);
    if (!out) {
        if (error_out) *error_out = "Cannot write modular kit manifest: " + kit_json_path;
        return false;
    }
    out << j.dump(2) << '\n';
    return static_cast<bool>(out);
}

} // namespace sx::io
