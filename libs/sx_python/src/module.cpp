#include "sx/core/image_io.hpp"
#include "sx/io/exchange.hpp"
#include "sx/mcp/session.hpp"
#include "sx/viewport/renderer_3d.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <mutex>

namespace nb = nanobind;

namespace {

std::string json_text(const nb::object& obj) {
    return nb::cast<std::string>(nb::module_::import_("json").attr("dumps")(obj));
}

nb::object json_object(const cymcp::Json& value) {
    return nb::module_::import_("json").attr("loads")(value.dump());
}

cymcp::Json invoke_operation(sx::mcp::Session& session, const std::string& name, const cymcp::Json& args) {
    // Let Python workers (including an in-process HTTP server) make progress
    // during a cook. Serialize access to the shared Vulkan dispatch table.
    static std::mutex operations_mutex;
    nb::gil_scoped_release release;
    std::lock_guard lock(operations_mutex);
    return session.operations().invoke(name, args);
}

sx::graph::ParamValue py_to_param(const nb::object& obj) {
    if (nb::isinstance<nb::bool_>(obj)) return nb::cast<bool>(obj);
    if (nb::isinstance<nb::int_>(obj)) return nb::cast<int64_t>(obj);
    if (nb::isinstance<nb::float_>(obj)) return nb::cast<double>(obj);
    if (nb::isinstance<nb::dict>(obj) || nb::isinstance<nb::list>(obj) || nb::isinstance<nb::tuple>(obj))
        return json_text(obj);
    return nb::cast<std::string>(nb::str(obj));
}

} // namespace

NB_MODULE(seedxel, m) {
    m.doc() = "Seedxel procedural world creation engine (C++20 / Vulkan 1.3 / Slang / Zero-Copy NumPy & DLPack)";

    // Release the shared GPU renderer while the interpreter and driver DLLs
    // are still alive. The C runtime exit handler can run too late for a .pyd.
    nb::module_::import_("atexit").attr("register")(
        nb::cpp_function(&sx::viewport::Vulkan3DRenderer::shutdown_backends));

    nb::class_<sx::mcp::Session>(m, "Session")
        .def(nb::init<>())
        .def("init_gpu", [](sx::mcp::Session& s) {
            std::string err;
            return s.init_gpu({}, false, &err);
        })
        .def("gpu_info_json", [](const sx::mcp::Session& s) {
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
        .def("describe", [](sx::mcp::Session& s) {
            return json_object(s.operations().describe());
        }, "Return all Seedxel operation definitions and schemas.")
        .def("invoke", [](sx::mcp::Session& s, const std::string& name, const nb::dict& arguments) {
            return json_object(invoke_operation(s, name, cymcp::Json::parse(json_text(arguments))));
        }, nb::arg("name"), nb::arg("arguments") = nb::dict(), "Call a Seedxel operation with MCP arguments.")
        .def("create_unified_world_demo_graph", &sx::mcp::Session::create_unified_world_demo_graph)
        .def("create_demo_graph", &sx::mcp::Session::create_demo_graph)
        .def("create_world_demo_graph", &sx::mcp::Session::create_world_demo_graph)
        .def("create_city_demo_graph", &sx::mcp::Session::create_city_demo_graph)
        .def("create_sdf_demo_graph", &sx::mcp::Session::create_sdf_demo_graph)
        .def("render_3d_view", [](sx::mcp::Session& s,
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
        .def("add_node", [](sx::mcp::Session& s,
                            const std::string& type,
                            const std::string& name,
                            float pos_x,
                            float pos_y) {
            return s.graph().add_node(type, s.registry(), name, pos_x, pos_y);
        }, nb::arg("type"), nb::arg("name") = "", nb::arg("pos_x") = 0.0f, nb::arg("pos_y") = 0.0f)
        .def("connect", [](sx::mcp::Session& s,
                           uint64_t from_node,
                           uint32_t from_port,
                           uint64_t to_node,
                           uint32_t to_port) {
            std::string err;
            if (!s.graph().connect(from_node, from_port, to_node, to_port, &err)) {
                throw std::runtime_error(err);
            }
            return true;
        }, nb::arg("from_node"), nb::arg("from_port") = 0, nb::arg("to_node"), nb::arg("to_port") = 0)
        .def("set_param", [](sx::mcp::Session& s, uint64_t node_id, const std::string& name, nb::object value) {
            return s.graph().set_param(node_id, name, py_to_param(value));
        })
        .def("set_output_node", [](sx::mcp::Session& s, uint64_t node_id) {
            s.graph().set_output_node(node_id);
        })
        .def("graph_json", [](const sx::mcp::Session& s) {
            return s.graph().to_json().dump(2);
        })
        .def("load_graph_json", [](sx::mcp::Session& s, const std::string& text) {
            sx::graph::Graph next;
            std::string err;
            if (!sx::graph::Graph::from_json(nlohmann::json::parse(text), s.registry(), next, &err)) {
                throw std::runtime_error(err);
            }
            s.graph() = std::move(next);
        })
        .def("cook_json", [](sx::mcp::Session& s, uint64_t target) {
            return sx::mcp::cook_report_to_json(s.cook(target)).dump();
        }, nb::arg("target") = 0)
        .def("render_preview", [](sx::mcp::Session& s, const std::string& path, uint64_t target, uint32_t viz_mode) {
            const auto report = s.cook(target);
            if (!report.ok) {
                throw std::runtime_error(report.error);
            }
            uint32_t w = 0, h = 0;
            std::vector<uint8_t> rgba;
            bool used_gpu = false;
            double gpu_ms = 0.0;
            std::string err;
            if (!sx::graph::render_geometry_preview_rgba8(
                    report.output, s.eval_context(), w, h, rgba, &used_gpu, &gpu_ms, &err, viz_mode)) {
                throw std::runtime_error(err);
            }
            if (!sx::write_png_rgba8(path, w, h, rgba.data(), &err)) {
                throw std::runtime_error(err);
            }
            nlohmann::json j{
                {"ok", true},
                {"path", path},
                {"width", w},
                {"height", h},
                {"viz_mode", viz_mode},
                {"used_gpu", used_gpu},
                {"gpu_ms", gpu_ms},
            };
            return j.dump();
        }, nb::arg("path"), nb::arg("target") = 0, nb::arg("viz_mode") = 0)
        .def("export_exr", [](sx::mcp::Session& s, const std::string& path, const std::string& layer, uint64_t target) {
            const auto report = s.cook(target);
            if (!report.ok || !report.output.heightfield) {
                throw std::runtime_error(report.ok ? "No heightfield output" : report.error);
            }
            std::string err;
            auto col = sx::graph::resolve_heightfield_cpu(*report.output.heightfield, layer, s.eval_context(), nullptr, &err);
            if (!col) throw std::runtime_error(err);
            if (!sx::io::write_exr_f32(path, report.output.heightfield->width, report.output.heightfield->height, col->data(), &err)) {
                throw std::runtime_error(err);
            }
            return true;
        }, nb::arg("path"), nb::arg("layer") = "height", nb::arg("target") = 0)
        .def("export_glb", [](sx::mcp::Session& s, const std::string& path, uint32_t stride, uint64_t target) {
            const auto report = s.cook(target);
            if (!report.ok) throw std::runtime_error(report.error);
            std::shared_ptr<const sx::PolyMesh> mesh = report.output.mesh;
            std::string err;
            if (!mesh && report.output.heightfield) {
                auto col = sx::graph::resolve_heightfield_cpu(*report.output.heightfield, "height", s.eval_context(), nullptr, &err);
                if (!col) throw std::runtime_error(err);
                mesh = sx::io::heightfield_to_polymesh(*report.output.heightfield, *col, stride);
            }
            if (!mesh) throw std::runtime_error("No mesh or heightfield to export");
            if (!sx::io::write_mesh_glb(path, *mesh, &err)) throw std::runtime_error(err);
            return true;
        }, nb::arg("path"), nb::arg("stride") = 2, nb::arg("target") = 0)
        // Zero-copy 2D float32 DLPack tensor view (works with NumPy, PyTorch, JAX, or pure Python via __dlpack__).
        .def("heightfield_dlpack", [](sx::mcp::Session& s, const std::string& layer, uint64_t target) {
            const auto report = s.cook(target);
            if (!report.ok || !report.output.heightfield) {
                throw std::runtime_error(report.ok ? "No heightfield output" : report.error);
            }
            std::string err;
            auto col = sx::graph::resolve_heightfield_cpu(*report.output.heightfield, layer, s.eval_context(), nullptr, &err);
            if (!col) throw std::runtime_error(err);

            auto* holder = new sx::FloatColumnPtr(col);
            nb::capsule owner(holder, [](void* p) noexcept { delete static_cast<sx::FloatColumnPtr*>(p); });
            const std::size_t shape[2] = {report.output.heightfield->height, report.output.heightfield->width};
            return nb::ndarray<const float, nb::ndim<2>, nb::device::cpu>(col->data(), 2, shape, owner);
        }, nb::arg("layer") = "height", nb::arg("target") = 0)
        // Zero-copy 2D float32 NumPy ndarray view (when numpy is installed).
        .def("heightfield_array", [](sx::mcp::Session& s, const std::string& layer, uint64_t target) {
            const auto report = s.cook(target);
            if (!report.ok || !report.output.heightfield) {
                throw std::runtime_error(report.ok ? "No heightfield output" : report.error);
            }
            std::string err;
            auto col = sx::graph::resolve_heightfield_cpu(*report.output.heightfield, layer, s.eval_context(), nullptr, &err);
            if (!col) throw std::runtime_error(err);

            auto* holder = new sx::FloatColumnPtr(col);
            nb::capsule owner(holder, [](void* p) noexcept { delete static_cast<sx::FloatColumnPtr*>(p); });
            const std::size_t shape[2] = {report.output.heightfield->height, report.output.heightfield->width};
            return nb::ndarray<nb::numpy, const float, nb::ndim<2>>(col->data(), 2, shape, owner);
        }, nb::arg("layer") = "height", nb::arg("target") = 0)
        // Zero-copy (N, 3) float32 DLPack point positions view.
        .def("points_dlpack", [](sx::mcp::Session& s, uint64_t target) {
            const auto report = s.cook(target);
            if (!report.ok || !report.output.points || !report.output.points->positions) {
                throw std::runtime_error(report.ok ? "No point cloud output" : report.error);
            }
            auto pos = report.output.points->positions;
            auto* holder = new sx::Vec3ColumnPtr(pos);
            nb::capsule owner(holder, [](void* p) noexcept { delete static_cast<sx::Vec3ColumnPtr*>(p); });
            const std::size_t shape[2] = {pos->size(), 3};
            return nb::ndarray<const float, nb::ndim<2>, nb::device::cpu>(
                reinterpret_cast<const float*>(pos->data()), 2, shape, owner);
        }, nb::arg("target") = 0)
        // Zero-copy (N, 3) float32 NumPy point positions view.
        .def("points_array", [](sx::mcp::Session& s, uint64_t target) {
            const auto report = s.cook(target);
            if (!report.ok || !report.output.points || !report.output.points->positions) {
                throw std::runtime_error(report.ok ? "No point cloud output" : report.error);
            }
            auto pos = report.output.points->positions;
            auto* holder = new sx::Vec3ColumnPtr(pos);
            nb::capsule owner(holder, [](void* p) noexcept { delete static_cast<sx::Vec3ColumnPtr*>(p); });
            const std::size_t shape[2] = {pos->size(), 3};
            return nb::ndarray<nb::numpy, const float, nb::ndim<2>>(
                reinterpret_cast<const float*>(pos->data()), 2, shape, owner);
        }, nb::arg("target") = 0);
}
