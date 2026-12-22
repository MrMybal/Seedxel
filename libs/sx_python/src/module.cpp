#include "sx/mcp/session.hpp"
#include "sx/viewport/renderer_3d.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <stdexcept>

namespace nb = nanobind;

namespace {

using Session = sx::mcp::Session;

std::string json_text(const nb::object& obj) {
    return nb::cast<std::string>(nb::module_::import_("json").attr("dumps")(obj));
}

nb::object json_object(const cymcp::Json& value) {
    return nb::module_::import_("json").attr("loads")(value.dump());
}

// Runs `body` with the session locked and the interpreter released, so other Python threads (including an in-process
// HTTP server) make progress during a cook. `body` must not touch Python objects.
template <class Body>
auto locked(const Session& session, Body&& body) {
    nb::gil_scoped_release release;
    const auto lock = session.lock();
    return body();
}

// Same, for graph edits: an invalid request raises ValueError.
template <class Body>
auto edited(Session& session, Body&& body) {
    try {
        return locked(session, std::forward<Body>(body));
    } catch (const cymcp::Error& e) {
        throw nb::value_error(e.what());
    }
}

cymcp::Json invoke_operation(Session& session, const std::string& name, const cymcp::Json& args) {
    return locked(session, [&] { return session.operations().invoke(name, args); });
}

nb::object invoke_with(Session& session, const std::string& name, const nb::kwargs& arguments) {
    return json_object(invoke_operation(session, name, cymcp::Json::parse(json_text(arguments))));
}

cymcp::Json py_to_json(const nb::object& obj) {
    if (nb::isinstance<nb::bool_>(obj)) return nb::cast<bool>(obj);
    if (nb::isinstance<nb::int_>(obj)) return nb::cast<int64_t>(obj);
    if (nb::isinstance<nb::float_>(obj)) return nb::cast<double>(obj);
    if (nb::isinstance<nb::dict>(obj) || nb::isinstance<nb::list>(obj) || nb::isinstance<nb::tuple>(obj))
        return json_text(obj);
    return nb::cast<std::string>(nb::str(obj));
}

std::shared_ptr<const std::vector<float>> cook_layer(Session& s, const std::string& layer, uint64_t target, std::size_t (&shape)[2]) {
    return locked(s, [&] {
        const auto report = s.cook(target);
        if (!report.ok || !report.output.heightfield) {
            throw std::runtime_error(report.ok ? "No heightfield output" : report.error);
        }
        std::string err;
        const auto gpu_lock = Session::lock_gpu();
        auto column = sx::graph::resolve_heightfield_cpu(*report.output.heightfield, layer, s.eval_context(), nullptr, &err);
        if (!column) throw std::runtime_error(err);
        shape[0] = report.output.heightfield->height;
        shape[1] = report.output.heightfield->width;
        return column;
    });
}

std::shared_ptr<const std::vector<sx::Vec3f>> cook_points(Session& s, uint64_t target) {
    return locked(s, [&] {
        const auto report = s.cook(target);
        if (!report.ok || !report.output.points || !report.output.points->positions) {
            throw std::runtime_error(report.ok ? "No point cloud output" : report.error);
        }
        return report.output.points->positions;
    });
}

// Python object that keeps a column alive for the arrays viewing it.
template <class Column>
nb::capsule column_owner(const Column& column) {
    auto* holder = new Column(column);
    return nb::capsule(holder, [](void* p) noexcept { delete static_cast<Column*>(p); });
}

} // namespace

NB_MODULE(seedxel, m) {
    m.doc() = "Seedxel procedural world creation engine (C++20 / Vulkan 1.3 / Slang / Zero-Copy NumPy & DLPack)";

    // Release the shared GPU renderer while the interpreter and driver DLLs
    // are still alive. The C runtime exit handler can run too late for a .pyd.
    nb::module_::import_("atexit").attr("register")(
        nb::cpp_function(&sx::viewport::Vulkan3DRenderer::shutdown_backends));

    nb::class_<Session>(m, "Session")
        .def(nb::init<>())
        .def("init_gpu", [](Session& s) {
            return locked(s, [&] {
                const auto gpu_lock = Session::lock_gpu();
                return s.init_gpu();
            });
        })
        .def("gpu_info_json", [](const Session& s) {
            const auto lock = locked(s, [&] { return s.lock(); });
            const auto& info = s.gpu().info();
            nlohmann::json j{
                {"available", info.available},
                {"device_name", info.device_name},
                {"vram_mb", static_cast<double>(info.device_local_vram_bytes) / (1024.0 * 1024.0)},
                {"timestamp_period_ns", info.timestamp_period_ns},
                {"slangc", s.slang().slangc_path()},
                {"init_error", info.init_error},
            };
            return j.dump();
        })
        .def("describe", [](Session& s) {
            return json_object(s.operations().describe());
        }, "Return all Seedxel operation definitions and schemas.")
        .def("invoke", [](Session& s, const std::string& name, const nb::dict& arguments) {
            return json_object(invoke_operation(s, name, cymcp::Json::parse(json_text(arguments))));
        }, nb::arg("name"), nb::arg("arguments") = nb::dict(), "Call a Seedxel operation with MCP arguments.")
        .def("create_unified_world_demo_graph", [](Session& s) { edited(s, [&] { s.edit([&] { s.create_unified_world_demo_graph(); }); }); })
        .def("create_demo_graph", [](Session& s) { edited(s, [&] { s.edit([&] { s.create_demo_graph(); }); }); })
        .def("create_world_demo_graph", [](Session& s) { edited(s, [&] { s.edit([&] { s.create_world_demo_graph(); }); }); })
        .def("create_city_demo_graph", [](Session& s) { edited(s, [&] { s.edit([&] { s.create_city_demo_graph(); }); }); })
        .def("create_sdf_demo_graph", [](Session& s) { edited(s, [&] { s.edit([&] { s.create_sdf_demo_graph(); }); }); })
        .def("render_3d_view", [](Session& s,
                                  const std::string& path,
                                  uint32_t width,
                                  uint32_t height,
                                  uint32_t mode,
                                  float yaw_rad,
                                  float pitch_rad,
                                  uint64_t target, const nb::kwargs& options) {
            auto args = cymcp::Json::parse(json_text(options));
            args.update({{"path", path}, {"width", width}, {"height", height}, {"mode", mode},
                         {"yaw_rad", yaw_rad}, {"pitch_rad", pitch_rad}});
            if (!args.contains("target_node")) args["target_node"] = target;
            return invoke_operation(s, "graph.render_3d_view", args).dump();
        }, nb::arg("path"), nb::arg("width") = 1024, nb::arg("height") = 768, nb::arg("mode") = 0,
           nb::arg("yaw_rad") = 0.65f, nb::arg("pitch_rad") = 0.45f, nb::arg("target") = 0, nb::arg("options"))
        .def("add_node", [](Session& s,
                            const std::string& type,
                            const std::string& name,
                            float pos_x,
                            float pos_y) {
            return edited(s, [&] { return s.add_node(type, name, pos_x, pos_y); });
        }, nb::arg("type"), nb::arg("name") = "", nb::arg("pos_x") = 0.0f, nb::arg("pos_y") = 0.0f)
        .def("connect", [](Session& s,
                           uint64_t from_node,
                           uint32_t from_port,
                           uint64_t to_node,
                           uint32_t to_port) {
            locked(s, [&] { s.connect(from_node, from_port, to_node, to_port); });
            return true;
        }, nb::arg("from_node"), nb::arg("from_port") = 0, nb::arg("to_node"), nb::arg("to_port") = 0,
           "Connect two nodes. Raises RuntimeError, leaving the graph unchanged, when the link is not possible.")
        .def("disconnect", [](Session& s, uint64_t to_node, uint32_t to_port) {
            return edited(s, [&] { return s.disconnect(to_node, to_port); });
        }, nb::arg("to_node"), nb::arg("to_port") = 0, "Remove the link arriving at an input. Returns False when there was none.")
        .def("remove_node", [](Session& s, uint64_t node_id) {
            edited(s, [&] { s.remove_node(node_id); });
        }, nb::arg("node_id"), "Remove a node and its links.")
        .def("undo", [](Session& s) { return edited(s, [&] { return s.undo(); }); }, "Cancel the last graph edit. Returns False when there is none.")
        .def("redo", [](Session& s) { return edited(s, [&] { return s.redo(); }); }, "Reapply the last cancelled edit. Returns False when there is none.")
        .def("set_param", [](Session& s, uint64_t node_id, const std::string& name, nb::object value) {
            const auto json = py_to_json(value);
            edited(s, [&] { s.set_param(node_id, name, json); });
            return true;
        }, nb::arg("node_id"), nb::arg("name"), nb::arg("value"),
           "Set a parameter. Raises ValueError for an unknown node, an unknown parameter or a value of the wrong type.")
        .def("set_output_node", [](Session& s, uint64_t node_id) {
            edited(s, [&] { s.set_output_node(node_id); });
        }, nb::arg("node_id"), "Select the node cooked by default (0 for none). Raises ValueError when it does not exist.")
        .def("graph_json", [](const Session& s) {
            return locked(s, [&] { return s.graph().to_json().dump(2); });
        })
        .def("load_graph_json", [](Session& s, const std::string& text) {
            locked(s, [&] { s.load_graph(nlohmann::json::parse(text)); });
        })
        .def("cook_json", [](Session& s, uint64_t target) {
            return locked(s, [&] { return sx::mcp::cook_report_to_json(s.cook(target)).dump(); });
        }, nb::arg("target") = 0)
        .def("render_preview", [](Session& s, const std::string& path, uint64_t target, uint32_t viz_mode) {
            auto result = invoke_operation(s, "graph.render_preview", {{"path", path}, {"target_node", target}, {"viz_mode", viz_mode}});
            result.erase("cook");
            return result.dump();
        }, nb::arg("path"), nb::arg("target") = 0, nb::arg("viz_mode") = 0)
        .def("export_exr", [](Session& s, const std::string& path, const std::string& layer, uint64_t target) {
            invoke_operation(s, "io.export_exr", {{"path", path}, {"layer", layer}, {"target_node", target}});
            return true;
        }, nb::arg("path"), nb::arg("layer") = "height", nb::arg("target") = 0)
        .def("export_glb", [](Session& s, const std::string& path, uint32_t stride, uint64_t target, const nb::object& include_instances) {
            cymcp::Json args{{"path", path}, {"stride", std::max(1u, stride)}, {"target_node", target}};
            if (!include_instances.is_none()) args["include_instances"] = nb::cast<bool>(include_instances);
            invoke_operation(s, "io.export_glb", args);
            return true;
        }, nb::arg("path"), nb::arg("stride") = 2, nb::arg("target") = 0, nb::arg("include_instances") = nb::none(),
           "Export the mesh or the heightfield as GLB. include_instances adds trees, rocks and props; by default they are only "
           "exported when the output holds nothing else.")
        .def("city_summary", [](Session& s, const nb::kwargs& options) { return invoke_with(s, "city.summary", options); }, nb::arg("options"),
             "Totals of the cooked city. Options: see the city.summary operation.")
        .def("city_districts", [](Session& s, const nb::kwargs& options) { return invoke_with(s, "city.list_districts", options); },
             nb::arg("options"), "One page of districts: total, items, next_offset. Options: offset, limit, target_node.")
        .def("city_buildings", [](Session& s, const nb::kwargs& options) { return invoke_with(s, "city.list_buildings", options); },
             nb::arg("options"),
             "One page of buildings: total, items, next_offset. Options: offset, limit, district_id, zone, destroyed, min_floors, "
             "max_floors, min_year, max_year, target_node.")
        .def("city_building", [](Session& s, std::size_t index, const nb::kwargs& options) {
            auto args = cymcp::Json::parse(json_text(options));
            args["index"] = index;
            return json_object(invoke_operation(s, "city.get_building", args));
        }, nb::arg("index"), nb::arg("options"),
           "One building with a page of its rooms and doors. Options: floor, include_furniture, offset, limit, target_node.")
        .def("destruction_summary", [](Session& s, const nb::kwargs& options) { return invoke_with(s, "destruction.summary", options); },
             nb::arg("options"), "Totals of the cooked destruction. Options: target_node.")
        .def("destruction_events", [](Session& s, const nb::kwargs& options) { return invoke_with(s, "destruction.list_events", options); },
             nb::arg("options"), "One page of destruction events. Options: offset, limit, target_node.")
        .def("destruction_pieces", [](Session& s, const nb::kwargs& options) { return invoke_with(s, "destruction.list_pieces", options); },
             nb::arg("options"),
             "One page of destruction pieces. Options: offset, limit, building_index, event_index, material, target_node.")
        .def("destruction_frames", [](Session& s, const std::vector<std::size_t>& pieces, const nb::kwargs& options) {
            auto args = cymcp::Json::parse(json_text(options));
            args["pieces"] = pieces;
            return json_object(invoke_operation(s, "destruction.get_frames", args));
        }, nb::arg("pieces"), nb::arg("options"),
           "Animation of some pieces. Options: first_frame, frame_step, max_frames, target_node.")
        // Zero-copy 2D float32 DLPack tensor view (works with NumPy, PyTorch, JAX, or pure Python via __dlpack__).
        .def("heightfield_dlpack", [](Session& s, const std::string& layer, uint64_t target) {
            std::size_t shape[2]{};
            const auto column = cook_layer(s, layer, target, shape);
            return nb::ndarray<const float, nb::ndim<2>, nb::device::cpu>(column->data(), 2, shape, column_owner(column));
        }, nb::arg("layer") = "height", nb::arg("target") = 0)
        // Zero-copy 2D float32 NumPy ndarray view (when numpy is installed).
        .def("heightfield_array", [](Session& s, const std::string& layer, uint64_t target) {
            std::size_t shape[2]{};
            const auto column = cook_layer(s, layer, target, shape);
            return nb::ndarray<nb::numpy, const float, nb::ndim<2>>(column->data(), 2, shape, column_owner(column));
        }, nb::arg("layer") = "height", nb::arg("target") = 0)
        // Zero-copy (N, 3) float32 DLPack point positions view.
        .def("points_dlpack", [](Session& s, uint64_t target) {
            const auto positions = cook_points(s, target);
            const std::size_t shape[2] = {positions->size(), 3};
            return nb::ndarray<const float, nb::ndim<2>, nb::device::cpu>(
                reinterpret_cast<const float*>(positions->data()), 2, shape, column_owner(positions));
        }, nb::arg("target") = 0)
        // Zero-copy (N, 3) float32 NumPy point positions view.
        .def("points_array", [](Session& s, uint64_t target) {
            const auto positions = cook_points(s, target);
            const std::size_t shape[2] = {positions->size(), 3};
            return nb::ndarray<nb::numpy, const float, nb::ndim<2>>(
                reinterpret_cast<const float*>(positions->data()), 2, shape, column_owner(positions));
        }, nb::arg("target") = 0);
}
