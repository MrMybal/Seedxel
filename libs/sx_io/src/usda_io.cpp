#include "usda_io.hpp"

#include "mesh_util.hpp"
#include "text_scan.hpp"

#include "sx/io/exchange.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

namespace sx::io {

using namespace detail;

// ============================================================================
// Writer
// ============================================================================
namespace detail {

void write_usd_mesh_body(TextWriter& out,
                         const char* indent,
                         const std::vector<Vec3f>& positions,
                         const std::vector<uint32_t>& indices,
                         const std::vector<Vec3f>* normals,
                         const std::vector<Vec2f>* uvs,
                         const std::vector<Vec3f>* colors) {
    const std::size_t corners = indices.size() / 3 * 3;
    auto vec3_array = [&](const std::vector<Vec3f>& values) {
        out << '[';
        for (std::size_t i = 0; i < values.size(); ++i) {
            const Vec3f& v = values[i];
            out << (i ? ", (" : "(") << v.x << ", " << v.y << ", " << v.z << ')';
        }
        out << ']';
    };
    auto per_vertex = [&] {
        out << " (\n" << indent << "    interpolation = \"vertex\"\n" << indent << ")\n";
    };

    out << indent << "int[] faceVertexCounts = [";
    for (std::size_t i = 0; i < corners; i += 3) out << (i ? ", 3" : "3");
    out << "]\n" << indent << "int[] faceVertexIndices = [";
    for (std::size_t i = 0; i < corners; ++i) out << (i ? ", " : "") << indices[i];
    out << "]\n" << indent << "point3f[] points = ";
    vec3_array(positions);
    out << '\n';
    if (normals && normals->size() == positions.size()) {
        out << indent << "normal3f[] normals = ";
        vec3_array(*normals);
        per_vertex();
    }
    if (uvs && uvs->size() == positions.size()) {
        out << indent << "texCoord2f[] primvars:st = [";
        for (std::size_t i = 0; i < uvs->size(); ++i) {
            // USD puts the texture origin at the bottom left.
            out << (i ? ", (" : "(") << (*uvs)[i].x << ", " << (1.0 - static_cast<double>((*uvs)[i].y)) << ')';
        }
        out << ']';
        per_vertex();
    }
    if (colors && colors->size() == positions.size()) {
        out << indent << "color3f[] primvars:displayColor = ";
        vec3_array(*colors);
        per_vertex();
    }
    // Triangles are final: without this, USD viewers smooth the mesh as a Catmull-Clark cage.
    out << indent << "uniform token subdivisionScheme = \"none\"\n";
}

} // namespace detail

bool write_mesh_usda(const std::string& path, const PolyMesh& mesh, std::string* error_out) {
    if (!check_mesh(mesh, "USDA", error_out)) return false;
    AtomicFile file;
    if (!file.open(path, error_out)) return false;
    TextWriter out(file);
    out << "#usda 1.0\n(\n    defaultPrim = \"SeedxelWorld\"\n    metersPerUnit = 1\n    upAxis = \"Y\"\n)\n\n";
    out << "def Xform \"SeedxelWorld\"\n{\n";
    out << "    def Mesh \"SeedxelMesh\"\n    {\n";
    write_usd_mesh_body(out, "        ", *mesh.positions, *mesh.indices, mesh.normals.get(), mesh.uvs.get(), mesh.colors.get());
    out << "    }\n}\n";
    out.flush();
    return file.commit(error_out);
}

// ============================================================================
// Reader
// ============================================================================
namespace {

struct UsdError : std::runtime_error {
    const char* at;
    UsdError(const char* where, const std::string& message) : std::runtime_error(message), at(where) {}
};

struct Property {
    std::string_view type;
    std::string_view value;
    std::string_view metadata;
};

struct Prim {
    std::string_view type;
    std::map<std::string, Property, std::less<>> properties; // "name" or "name.timeSamples"
    std::vector<Prim> children;
};

struct Layer {
    std::vector<Prim> prims;
    std::string_view metadata;
};

// Tokenizer and structure parser of the USD text format. Values are kept as text and decoded on demand.
class Parser {
public:
    explicit Parser(std::string_view text) : p_(text.data()), end_(text.data() + text.size()) {}

    Layer layer() {
        Layer out;
        skip();
        if (peek() == '(') out.metadata = balanced();
        for (skip(); p_ != end_; skip()) {
            const char* at = p_;
            if (!prim(word(), out.prims, 0)) throw UsdError(at, "expected a prim");
        }
        return out;
    }

    // Value of `name = value` inside a metadata block, or nothing.
    static std::optional<std::string_view> metadata_value(std::string_view block, std::string_view name) {
        if (block.size() < 2) return {};
        Parser in(block.substr(1, block.size() - 2));
        for (in.skip(); in.p_ != in.end_; in.skip()) {
            const auto key = in.word();
            if (key.empty()) { // A documentation string, a separator...
                in.value();
                continue;
            }
            in.skip();
            if (in.peek() != '=') continue; // "prepend", "delete"...
            ++in.p_;
            in.skip();
            const auto value = in.value();
            if (key == name) return value;
        }
        return {};
    }

    // First value of a `{ time: value, ... }` block.
    static std::string_view first_sample(std::string_view block) {
        if (block.size() < 2) return {};
        Parser in(block.substr(1, block.size() - 2));
        in.skip();
        while (in.p_ != in.end_ && *in.p_ != ':') ++in.p_;
        if (in.p_ == in.end_) return {};
        ++in.p_;
        in.skip();
        return in.p_ == in.end_ ? std::string_view{} : in.value();
    }

private:
    static constexpr int kMaxDepth = 200;

    char peek() const { return p_ == end_ ? '\0' : *p_; }

    void skip() {
        while (p_ != end_) {
            if (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n' || *p_ == ';' || *p_ == ',') {
                ++p_;
            } else if (*p_ == '#') {
                while (p_ != end_ && *p_ != '\n') ++p_;
            } else {
                return;
            }
        }
    }

    static bool word_char(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == ':' ||
               c == '.' || c == '!' || static_cast<unsigned char>(c) >= 0x80;
    }

    std::string_view word() {
        const char* begin = p_;
        while (p_ != end_ && word_char(*p_)) ++p_;
        return {begin, static_cast<std::size_t>(p_ - begin)};
    }

    bool starts_with(std::string_view s) const {
        return static_cast<std::size_t>(end_ - p_) >= s.size() && std::string_view(p_, s.size()) == s;
    }

    // Quotes included. Handles "x", 'x' and their tripled multi-line forms.
    std::string_view string() {
        const char* begin = p_;
        const char quote = *p_;
        const std::string triple(3, quote);
        const bool multi = starts_with(triple);
        p_ += multi ? 3 : 1;
        while (p_ != end_) {
            if (*p_ == '\\' && end_ - p_ > 1) {
                p_ += 2;
            } else if (multi ? starts_with(triple) : *p_ == quote) {
                p_ += multi ? 3 : 1;
                return {begin, static_cast<std::size_t>(p_ - begin)};
            } else {
                ++p_;
            }
        }
        throw UsdError(begin, "unterminated string");
    }

    std::string_view delimited(std::string_view close) {
        const char* begin = p_;
        p_ += close.size();
        while (p_ != end_ && !starts_with(close)) ++p_;
        if (p_ == end_) throw UsdError(begin, "unterminated path");
        p_ += close.size();
        return {begin, static_cast<std::size_t>(p_ - begin)};
    }

    // A bracketed block of any kind, its delimiters included.
    std::string_view balanced() {
        const char* begin = p_;
        std::string closers;
        while (p_ != end_) {
            const char c = *p_;
            if (c == '(' || c == '[' || c == '{') {
                closers.push_back(c == '(' ? ')' : c == '[' ? ']' : '}');
                ++p_;
            } else if (c == ')' || c == ']' || c == '}') {
                if (closers.empty() || closers.back() != c) throw UsdError(p_, "mismatched bracket");
                closers.pop_back();
                ++p_;
                if (closers.empty()) return {begin, static_cast<std::size_t>(p_ - begin)};
            } else if (c == '"' || c == '\'') {
                string();
            } else if (c == '@') {
                delimited(starts_with("@@@") ? "@@@" : "@");
            } else if (c == '#') {
                while (p_ != end_ && *p_ != '\n') ++p_;
            } else {
                ++p_;
            }
        }
        throw UsdError(begin, "unterminated block");
    }

    std::string_view value() {
        const char c = peek();
        if (c == '(' || c == '[' || c == '{') return balanced();
        if (c == '"' || c == '\'') return string();
        if (c == '@') return delimited(starts_with("@@@") ? "@@@" : "@");
        if (c == '<') {
            const char* begin = p_;
            while (p_ != end_ && *p_ != '>') ++p_;
            if (p_ == end_) throw UsdError(begin, "unterminated path");
            ++p_;
            return {begin, static_cast<std::size_t>(p_ - begin)};
        }
        const char* begin = p_;
        while (p_ != end_ && (word_char(*p_) || *p_ == '+' || *p_ == '-')) ++p_;
        if (p_ == begin) throw UsdError(p_, "unexpected character");
        return {begin, static_cast<std::size_t>(p_ - begin)};
    }

    // Parses a prim whose specifier has just been read. Returns false when `specifier` is not one.
    bool prim(std::string_view specifier, std::vector<Prim>& siblings, int depth) {
        if (specifier != "def" && specifier != "over" && specifier != "class") return false;
        if (depth > kMaxDepth) throw UsdError(p_, "prims are nested too deeply");
        Prim out;
        skip();
        out.type = word();
        skip();
        if (peek() != '"' && peek() != '\'') throw UsdError(p_, "expected a prim name");
        string();
        skip();
        if (peek() == '(') {
            if (Parser::metadata_value(balanced(), "active") == std::string_view("false")) out.type = "inactive";
            skip();
        }
        if (peek() != '{') throw UsdError(p_, "expected '{'");
        ++p_;
        body(out, depth);
        // "over" and "class" only describe opinions and templates: nothing to show without composition.
        if (specifier == "def" && out.type != "inactive") siblings.push_back(std::move(out));
        return true;
    }

    void body(Prim& out, int depth) {
        for (skip(); peek() != '}'; skip()) {
            if (p_ == end_) throw UsdError(p_, "unexpected end of file inside a prim");
            const char* at = p_;
            std::string_view w = word();
            if (w.empty()) throw UsdError(at, "expected a property or a prim");
            if (prim(w, out.children, depth + 1)) continue;
            if (w == "variantSet") {
                skip();
                value();
                skip();
                if (peek() == '=') { ++p_; skip(); }
                value();
                continue;
            }
            if (w == "reorder") {
                skip();
                word();
                skip();
                if (peek() == '=') { ++p_; skip(); }
                value();
                continue;
            }
            while (w == "custom" || w == "uniform" || w == "varying" || w == "config" || w == "prepend" || w == "append" ||
                   w == "add" || w == "delete") {
                skip();
                w = word();
            }
            Property prop;
            prop.type = w;
            skip();
            if (peek() == '[') balanced(); // Array marker of the type
            skip();
            const std::string name(word());
            if (name.empty()) throw UsdError(p_, "expected a property name");
            skip();
            if (peek() == '=') {
                ++p_;
                skip();
                prop.value = value();
                skip();
            }
            if (peek() == '(') prop.metadata = balanced();
            out.properties[name] = prop;
        }
        ++p_;
    }

    const char* p_;
    const char* end_;
};

// Numbers of a (possibly nested) array or tuple. Throws on anything that is not a number.
template <class T>
std::vector<T> numbers(std::string_view text) {
    std::vector<T> out;
    const char* p = text.data();
    const char* const end = p + text.size();
    if (text == "None") return out;
    while (p != end) {
        const char c = *p;
        if (c == ' ' || c == ',' || c == '\n' || c == '\r' || c == '\t' || c == '(' || c == ')' || c == '[' || c == ']') {
            ++p;
            continue;
        }
        if (c == '#') {
            while (p != end && *p != '\n') ++p;
            continue;
        }
        T v{};
        if (!scan_number(p, end, v)) throw UsdError(p, "invalid number");
        out.push_back(v);
    }
    return out;
}

std::string_view unquote(std::string_view s) {
    return s.size() >= 2 && (s.front() == '"' || s.front() == '\'') ? s.substr(1, s.size() - 2) : s;
}

// Row-vector 4x4 matrix, as USD writes them: p' = p * M.
struct Matrix {
    std::array<double, 16> m{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

    Matrix operator*(const Matrix& o) const {
        Matrix r;
        for (std::size_t i = 0; i < 4; ++i)
            for (std::size_t j = 0; j < 4; ++j) {
                double s = 0.0;
                for (std::size_t k = 0; k < 4; ++k) s += m[i * 4 + k] * o.m[k * 4 + j];
                r.m[i * 4 + j] = s;
            }
        return r;
    }
    Vec3f point(const Vec3f& p) const {
        auto axis = [&](std::size_t j) {
            return static_cast<float>(p.x * m[j] + p.y * m[4 + j] + p.z * m[8 + j] + m[12 + j]);
        };
        return {axis(0), axis(1), axis(2)};
    }
    double cofactor(std::size_t i, std::size_t j) const {
        const std::size_t a = (i + 1) % 3, b = (i + 2) % 3, c = (j + 1) % 3, d = (j + 2) % 3;
        return m[a * 4 + c] * m[b * 4 + d] - m[a * 4 + d] * m[b * 4 + c];
    }
    double determinant() const { return m[0] * cofactor(0, 0) + m[1] * cofactor(0, 1) + m[2] * cofactor(0, 2); }
    // Normals follow the inverse transpose, which is the cofactor matrix up to a positive factor and the sign.
    Vec3f normal(const Vec3f& n, double sign) const {
        auto axis = [&](std::size_t j) {
            return sign * (n.x * cofactor(0, j) + n.y * cofactor(1, j) + n.z * cofactor(2, j));
        };
        const double x = axis(0), y = axis(1), z = axis(2), len = std::sqrt(x * x + y * y + z * z);
        if (!(len > 0.0)) return {0.0f, 1.0f, 0.0f};
        return {static_cast<float>(x / len), static_cast<float>(y / len), static_cast<float>(z / len)};
    }
    Matrix inverse(const char* at) const {
        const double det = determinant();
        if (det == 0.0) throw UsdError(at, "a transform to invert is singular");
        Matrix r;
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) r.m[j * 4 + i] = cofactor(i, j) / det;
        for (std::size_t j = 0; j < 3; ++j)
            r.m[12 + j] = -(m[12] * r.m[j] + m[13] * r.m[4 + j] + m[14] * r.m[8 + j]);
        return r;
    }
};

Matrix rotation(char axis, double degrees) {
    const double a = degrees * 3.14159265358979323846 / 180.0, c = std::cos(a), s = std::sin(a);
    Matrix r;
    if (axis == 'X') { r.m[5] = c; r.m[6] = s; r.m[9] = -s; r.m[10] = c; }
    else if (axis == 'Y') { r.m[0] = c; r.m[2] = -s; r.m[8] = s; r.m[10] = c; }
    else { r.m[0] = c; r.m[1] = s; r.m[4] = -s; r.m[5] = c; }
    return r;
}

std::string_view property_value(const Prim& prim, std::string_view name) {
    if (const auto it = prim.properties.find(name); it != prim.properties.end() && !it->second.value.empty())
        return it->second.value;
    if (const auto it = prim.properties.find(std::string(name) + ".timeSamples"); it != prim.properties.end())
        return Parser::first_sample(it->second.value);
    return {};
}

// Local transform; sets `reset` when the prim ignores its parents.
Matrix local_transform(const Prim& prim, bool& reset) {
    Matrix total;
    std::string_view order = property_value(prim, "xformOpOrder");
    while (true) {
        const auto open = order.find('"');
        if (open == std::string_view::npos) break;
        const auto close = order.find('"', open + 1);
        if (close == std::string_view::npos) break;
        std::string_view op = order.substr(open + 1, close - open - 1);
        order.remove_prefix(close + 1);
        if (op == "!resetXformStack!") {
            reset = true;
            total = Matrix{};
            continue;
        }
        const bool invert = op.starts_with("!invert!");
        if (invert) op.remove_prefix(8);
        const std::string_view text = property_value(prim, op);
        if (text.empty()) throw UsdError(op.data(), "xformOpOrder names an operation without a value");
        const auto v = numbers<double>(text);
        std::string_view kind = op.starts_with("xformOp:") ? op.substr(8) : op;
        kind = kind.substr(0, kind.find(':'));
        auto need = [&](std::size_t n) {
            if (v.size() != n) throw UsdError(text.data(), "a transform operation has the wrong number of values");
        };
        Matrix m;
        if (kind == "translate") {
            need(3);
            m.m[12] = v[0]; m.m[13] = v[1]; m.m[14] = v[2];
        } else if (kind == "scale") {
            need(3);
            m.m[0] = v[0]; m.m[5] = v[1]; m.m[10] = v[2];
        } else if (kind == "transform") {
            need(16);
            std::copy(v.begin(), v.end(), m.m.begin());
        } else if (kind == "orient") {
            need(4);
            const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
            if (n == 0.0) throw UsdError(text.data(), "null quaternion");
            const double w = v[0] / n, x = v[1] / n, y = v[2] / n, z = v[3] / n;
            m.m = {1 - 2 * (y * y + z * z), 2 * (x * y + z * w),     2 * (x * z - y * w),     0,
                   2 * (x * y - z * w),     1 - 2 * (x * x + z * z), 2 * (y * z + x * w),     0,
                   2 * (x * z + y * w),     2 * (y * z - x * w),     1 - 2 * (x * x + y * y), 0,
                   0, 0, 0, 1};
        } else if (kind == "rotateX" || kind == "rotateY" || kind == "rotateZ") {
            need(1);
            m = rotation(kind[6], v[0]);
        } else if (kind == "rotateXYZ" || kind == "rotateXZY" || kind == "rotateYXZ" || kind == "rotateYZX" ||
                   kind == "rotateZXY" || kind == "rotateZYX") {
            need(3);
            for (const char axis : kind.substr(6)) m = m * rotation(axis, v[static_cast<std::size_t>(axis - 'X')]);
        } else {
            throw UsdError(op.data(), "unsupported transform operation " + std::string(op));
        }
        if (invert) m = m.inverse(op.data());
        total = m * total; // The first listed operation is the outermost
    }
    return total;
}

enum class Interpolation { Constant, Uniform, Vertex, FaceVarying };

Interpolation interpolation_of(const Property& p, Interpolation fallback) {
    const auto text = Parser::metadata_value(p.metadata, "interpolation");
    if (!text) return fallback;
    const auto name = unquote(*text);
    if (name == "constant") return Interpolation::Constant;
    if (name == "uniform") return Interpolation::Uniform;
    if (name == "vertex" || name == "varying") return Interpolation::Vertex;
    if (name == "faceVarying") return Interpolation::FaceVarying;
    throw UsdError(text->data(), "unknown interpolation " + std::string(name));
}

class MeshCollector {
public:
    CornerMesh mesh;
    bool any_normal = false, any_uv = false, any_color = false;

    void visit(const Prim& prim, const Matrix& root, const Matrix& parent) {
        if (unquote(property_value(prim, "visibility")) == "invisible") return;
        const auto purpose = unquote(property_value(prim, "purpose"));
        if (purpose == "guide" || purpose == "proxy") return;
        bool reset = false;
        const Matrix local = local_transform(prim, reset);
        const Matrix world = local * (reset ? root : parent);
        if (prim.type == "Mesh") add(prim, world);
        for (const Prim& child : prim.children) visit(child, root, world);
    }

private:
    struct Attribute {
        const Property* property = nullptr;
        std::string name;
        Interpolation interpolation = Interpolation::Vertex;
        std::vector<uint32_t> indices;
    };

    static Attribute find(const Prim& prim, const std::string& name, Interpolation fallback) {
        Attribute a;
        const auto it = prim.properties.find(name);
        if (it == prim.properties.end() || it->second.value.empty() || it->second.value == "None") return a;
        a.property = &it->second;
        a.name = name;
        a.interpolation = interpolation_of(it->second, fallback);
        if (const auto text = property_value(prim, name + ":indices"); !text.empty()) a.indices = numbers<uint32_t>(text);
        return a;
    }

    // Index of the value used by corner `corner` of face `face`, which sits on point `point`.
    static uint32_t pick(const Attribute& a, std::size_t values, std::size_t face, std::size_t corner, uint32_t point) {
        std::size_t i = a.interpolation == Interpolation::Constant  ? 0
                      : a.interpolation == Interpolation::Uniform   ? face
                      : a.interpolation == Interpolation::Vertex    ? point
                                                                    : corner;
        if (!a.indices.empty()) {
            if (i >= a.indices.size()) throw UsdError(a.property->value.data(), a.name + ":indices is too short");
            i = a.indices[i];
        }
        if (i >= values) throw UsdError(a.property->value.data(), a.name + " has too few values");
        return static_cast<uint32_t>(i);
    }

    void add(const Prim& prim, const Matrix& world) {
        const auto points_text = property_value(prim, "points");
        const auto indices_text = property_value(prim, "faceVertexIndices");
        if (points_text.empty() || indices_text.empty()) return;
        const auto xyz = numbers<float>(points_text);
        if (xyz.size() % 3 != 0) throw UsdError(points_text.data(), "points must hold triplets");
        const auto raw_indices = numbers<int64_t>(indices_text);
        if (raw_indices.empty() || xyz.empty()) return;
        const std::size_t point_count = xyz.size() / 3;
        std::vector<uint32_t> indices(raw_indices.size());
        for (std::size_t i = 0; i < indices.size(); ++i) {
            if (raw_indices[i] < 0 || static_cast<uint64_t>(raw_indices[i]) >= point_count)
                throw UsdError(indices_text.data(), "faceVertexIndices refers to point " + std::to_string(raw_indices[i]) +
                                                        " but the mesh has " + std::to_string(point_count));
            indices[i] = static_cast<uint32_t>(raw_indices[i]);
        }
        std::vector<uint32_t> counts;
        if (const auto text = property_value(prim, "faceVertexCounts"); !text.empty()) {
            counts = numbers<uint32_t>(text);
        } else {
            counts.assign(indices.size() / 3, 3u);
        }
        uint64_t total = 0;
        for (const uint32_t c : counts) total += c;
        if (total != indices.size())
            throw UsdError(indices_text.data(), "faceVertexCounts adds up to " + std::to_string(total) + " but there are " +
                                                    std::to_string(indices.size()) + " indices");

        const Attribute normals = [&] {
            auto a = find(prim, "primvars:normals", Interpolation::Constant);
            return a.property ? a : find(prim, "normals", Interpolation::Vertex);
        }();
        const Attribute uvs = [&] {
            for (const char* name : {"primvars:st", "primvars:st0", "primvars:UVMap"}) {
                if (auto a = find(prim, name, Interpolation::Constant); a.property) return a;
            }
            for (const auto& [name, property] : prim.properties) {
                if (name.starts_with("primvars:") && property.type.starts_with("texCoord2"))
                    if (auto a = find(prim, name, Interpolation::Constant); a.property) return a;
            }
            return Attribute{};
        }();
        const Attribute colors = find(prim, "primvars:displayColor", Interpolation::Constant);

        const double det = world.determinant();
        const bool flip = (det < 0.0) != (unquote(property_value(prim, "orientation")) == "leftHanded");
        const std::size_t p0 = mesh.positions.size(), n0 = mesh.normals.size(), t0 = mesh.uvs.size(), c0 = mesh.colors.size();
        if (p0 + point_count >= kNone) throw UsdError(points_text.data(), "the scene has too many points");
        for (std::size_t i = 0; i < point_count; ++i)
            mesh.positions.push_back(world.point({xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]}));
        std::size_t normal_count = 0, uv_count = 0, color_count = 0;
        if (normals.property) {
            const auto v = numbers<float>(normals.property->value);
            normal_count = v.size() / 3;
            for (std::size_t i = 0; i < normal_count; ++i)
                mesh.normals.push_back(world.normal({v[i * 3], v[i * 3 + 1], v[i * 3 + 2]}, det < 0.0 ? -1.0 : 1.0));
        }
        if (uvs.property) {
            const auto v = numbers<double>(uvs.property->value);
            uv_count = v.size() / 2;
            for (std::size_t i = 0; i < uv_count; ++i)
                mesh.uvs.push_back({static_cast<float>(v[i * 2]), static_cast<float>(1.0 - v[i * 2 + 1])});
        }
        if (colors.property) {
            const auto v = numbers<float>(colors.property->value);
            color_count = v.size() / 3;
            for (std::size_t i = 0; i < color_count; ++i) mesh.colors.push_back({v[i * 3], v[i * 3 + 1], v[i * 3 + 2]});
        }
        any_normal |= normal_count > 0;
        any_uv |= uv_count > 0;
        any_color |= color_count > 0;

        std::vector<uint32_t> triangles;
        std::vector<Vec3f> outline;
        std::size_t first = 0;
        for (std::size_t f = 0; f < counts.size(); first += counts[f], ++f) {
            const std::size_t n = counts[f];
            if (n < 3) continue;
            triangles.clear();
            if (n == 3) {
                triangles.assign({0u, 1u, 2u});
            } else {
                outline.clear();
                for (std::size_t k = 0; k < n; ++k) outline.push_back(mesh.positions[p0 + indices[first + k]]);
                triangulate_polygon(outline, triangles);
            }
            for (std::size_t t = 0; t + 2 < triangles.size(); t += 3) {
                if (flip) std::swap(triangles[t + 1], triangles[t + 2]);
                for (std::size_t k = 0; k < 3; ++k) {
                    const std::size_t corner = first + triangles[t + k];
                    const uint32_t point = indices[corner];
                    mesh.position_index.push_back(static_cast<uint32_t>(p0 + point));
                    mesh.normal_index.push_back(normal_count ? static_cast<uint32_t>(n0 + pick(normals, normal_count, f, corner, point)) : kNone);
                    mesh.uv_index.push_back(uv_count ? static_cast<uint32_t>(t0 + pick(uvs, uv_count, f, corner, point)) : kNone);
                    mesh.color_index.push_back(color_count ? static_cast<uint32_t>(c0 + pick(colors, color_count, f, corner, point)) : kNone);
                }
            }
        }
    }
};

} // namespace

bool read_mesh_usda(const std::string& path, PolyMesh& out_mesh, std::string* error_out) {
    std::string text;
    if (!read_file(path, text, error_out)) return false;
    if (text.starts_with("PXR-USDC") || text.starts_with("PK")) {
        if (error_out) *error_out = "Binary USD (.usdc, .usdz) is not supported, save the stage as .usda: " + path;
        return false;
    }
    try {
        const Layer layer = Parser(text).layer();
        // Bring the stage to metres and +Y up.
        Matrix root;
        if (const auto units = Parser::metadata_value(layer.metadata, "metersPerUnit")) {
            const auto v = numbers<double>(*units);
            if (v.size() != 1 || !(v[0] > 0.0)) throw UsdError(units->data(), "invalid metersPerUnit");
            root.m[0] = root.m[5] = root.m[10] = v[0];
        }
        if (const auto axis = Parser::metadata_value(layer.metadata, "upAxis"); axis && unquote(*axis) == "Z")
            root = root * rotation('X', -90.0);

        MeshCollector collector;
        for (const Prim& prim : layer.prims) collector.visit(prim, root, root);
        CornerMesh& m = collector.mesh;
        if (m.position_index.empty()) {
            if (error_out) *error_out = "USDA file contains no Mesh with faces (references and payloads are not followed): " + path;
            return false;
        }
        if (!collector.any_normal) m.normal_index.clear();
        if (!collector.any_uv) m.uv_index.clear();
        if (!collector.any_color) m.color_index.clear();
        out_mesh = weld(std::move(m));
        out_mesh.material_name = file_stem(path);
        return true;
    } catch (const UsdError& e) {
        if (error_out) *error_out = "USDA line " + std::to_string(line_of(text, e.at)) + ": " + e.what() + " (" + path + ")";
        return false;
    }
}

} // namespace sx::io
