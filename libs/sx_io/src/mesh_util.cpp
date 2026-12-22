#include "mesh_util.hpp"

#include "sx/core/paths.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace sx::io::detail {

std::string lower_extension(const std::string& path) {
    std::string ext = path_to_utf8(path_from_utf8(path).extension());
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

std::string file_stem(const std::string& path) {
    return path_to_utf8(path_from_utf8(path).stem());
}

bool check_mesh(const PolyMesh& mesh, const char* format, std::string* error_out) {
    auto fail = [&](const char* why) {
        if (error_out) *error_out = std::string("Cannot write ") + format + ": " + why;
        return false;
    };
    if (!mesh.positions || mesh.positions->empty() || !mesh.indices || mesh.indices->empty())
        return fail("the mesh is empty");
    if (mesh.indices->size() % 3 != 0) return fail("the index count is not a multiple of 3");
    const std::size_t count = mesh.positions->size();
    for (const uint32_t i : *mesh.indices) {
        if (i >= count) return fail("a triangle refers to a vertex that does not exist");
    }
    return true;
}

void triangulate_polygon(const std::vector<Vec3f>& corners, std::vector<uint32_t>& out) {
    const std::size_t n = corners.size();
    if (n < 3) return;
    if (n == 3) {
        out.insert(out.end(), {0u, 1u, 2u});
        return;
    }
    // Newell normal, robust for any simple outline. Coordinates are taken relative to the first corner.
    double nx = 0.0, ny = 0.0, nz = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f a = corners[i] - corners[0];
        const Vec3f b = corners[(i + 1) % n] - corners[0];
        nx += (static_cast<double>(a.y) - b.y) * (static_cast<double>(a.z) + b.z);
        ny += (static_cast<double>(a.z) - b.z) * (static_cast<double>(a.x) + b.x);
        nz += (static_cast<double>(a.x) - b.x) * (static_cast<double>(a.y) + b.y);
    }
    // Project along the dominant axis, keeping the outline counter-clockwise.
    struct P { double x, y; };
    std::vector<P> p(n);
    const double ax = std::abs(nx), ay = std::abs(ny), az = std::abs(nz);
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f d = corners[i] - corners[0];
        if (ax >= ay && ax >= az) p[i] = nx >= 0 ? P{d.y, d.z} : P{d.z, d.y};
        else if (ay >= az) p[i] = ny >= 0 ? P{d.z, d.x} : P{d.x, d.z};
        else p[i] = nz >= 0 ? P{d.x, d.y} : P{d.y, d.x};
    }
    auto area = [&](uint32_t a, uint32_t b, uint32_t c) {
        return (p[b].x - p[a].x) * (p[c].y - p[a].y) - (p[b].y - p[a].y) * (p[c].x - p[a].x);
    };

    std::vector<uint32_t> ring(n);
    for (std::size_t i = 0; i < n; ++i) ring[i] = static_cast<uint32_t>(i);
    bool convex = true;
    for (std::size_t i = 0; i < n && convex; ++i)
        convex = area(ring[i], ring[(i + 1) % n], ring[(i + 2) % n]) >= 0.0;

    // Ear clipping is quadratic: huge outlines, which are not real faces, use the fan too.
    constexpr std::size_t kMaxClipped = 4096;
    if (!convex && n <= kMaxClipped) {
        while (ring.size() > 3) {
            const std::size_t m = ring.size();
            std::size_t ear = m;
            for (std::size_t i = 0; i < m && ear == m; ++i) {
                const uint32_t a = ring[(i + m - 1) % m], b = ring[i], c = ring[(i + 1) % m];
                if (area(a, b, c) <= 0.0) continue;
                bool blocked = false;
                for (const uint32_t q : ring) {
                    if (q == a || q == b || q == c) continue;
                    if (area(a, b, q) >= 0.0 && area(b, c, q) >= 0.0 && area(c, a, q) >= 0.0) {
                        blocked = true;
                        break;
                    }
                }
                if (!blocked) ear = i;
            }
            if (ear == m) break; // Self-intersecting or flat: the rest becomes a fan
            out.insert(out.end(), {ring[(ear + m - 1) % m], ring[ear], ring[(ear + 1) % m]});
            ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(ear));
        }
    }
    for (std::size_t k = 1; k + 1 < ring.size(); ++k) out.insert(out.end(), {ring[0], ring[k], ring[k + 1]});
}

std::vector<Vec3f> smooth_normals(const std::vector<Vec3f>& positions, const std::vector<uint32_t>& indices) {
    std::vector<Vec3f> normals(positions.size());
    for (std::size_t i = 0; i + 2 < indices.size(); i += 3) {
        const uint32_t a = indices[i], b = indices[i + 1], c = indices[i + 2];
        const Vec3f n = cross(positions[b] - positions[a], positions[c] - positions[a]);
        normals[a] = normals[a] + n;
        normals[b] = normals[b] + n;
        normals[c] = normals[c] + n;
    }
    for (auto& n : normals) n = unit_or_up(n);
    return normals;
}

namespace {

void add_missing_normals(CornerMesh& m) {
    const std::size_t corners = m.position_index.size();
    if (m.normal_index.empty()) m.normal_index.assign(corners, kNone);
    if (std::find(m.normal_index.begin(), m.normal_index.end(), kNone) == m.normal_index.end()) return;

    // Corners around each position (compressed rows).
    std::vector<uint32_t> start(m.positions.size() + 1, 0);
    for (const uint32_t p : m.position_index) ++start[p + 1];
    for (std::size_t i = 1; i < start.size(); ++i) start[i] += start[i - 1];
    std::vector<uint32_t> around(corners);
    {
        std::vector<uint32_t> fill(start.begin(), start.end() - 1);
        for (std::size_t c = 0; c < corners; ++c) around[fill[m.position_index[c]]++] = static_cast<uint32_t>(c);
    }

    std::vector<Vec3f> face(corners / 3), unit(corners / 3);
    for (std::size_t f = 0; f < face.size(); ++f) {
        const Vec3f& a = m.positions[m.position_index[f * 3]];
        face[f] = cross(m.positions[m.position_index[f * 3 + 1]] - a, m.positions[m.position_index[f * 3 + 2]] - a);
        unit[f] = unit_or_up(face[f]);
    }

    constexpr float kSmoothCos = 0.5f;
    constexpr uint32_t kMaxValence = 512; // Above, everything around the position is smoothed together
    std::vector<uint32_t> made; // Normals created for the current position
    for (std::size_t p = 0; p < m.positions.size(); ++p) {
        const uint32_t b = start[p], e = start[p + 1];
        made.clear();
        for (uint32_t i = b; i < e; ++i) {
            const uint32_t c = around[i];
            if (m.normal_index[c] != kNone) continue;
            if (e - b > kMaxValence && !made.empty()) {
                m.normal_index[c] = made.front();
                continue;
            }
            const Vec3f& own = unit[c / 3];
            Vec3f sum{};
            for (uint32_t j = b; j < e; ++j) {
                const uint32_t f = around[j] / 3;
                if (e - b > kMaxValence || f == c / 3 || dot(own, unit[f]) >= kSmoothCos) sum = sum + face[f];
            }
            const Vec3f n = unit_or_up(sum);
            uint32_t index = kNone;
            for (const uint32_t k : made) {
                const Vec3f& o = m.normals[k];
                if (o.x == n.x && o.y == n.y && o.z == n.z) index = k;
            }
            if (index == kNone) {
                index = static_cast<uint32_t>(m.normals.size());
                m.normals.push_back(n);
                made.push_back(index);
            }
            m.normal_index[c] = index;
        }
    }
}

} // namespace

PolyMesh weld(CornerMesh&& m) {
    add_missing_normals(m);
    const std::size_t corners = m.position_index.size();
    const auto shares_position_index = [&](const std::vector<uint32_t>& index, std::size_t values) {
        return index.empty() || (values == m.positions.size() && index == m.position_index);
    };
    if (shares_position_index(m.normal_index, m.normals.size()) && shares_position_index(m.uv_index, m.uvs.size()) &&
        shares_position_index(m.color_index, m.colors.size())) {
        PolyMesh out;
        out.normals = std::make_shared<std::vector<Vec3f>>(std::move(m.normals));
        if (!m.uv_index.empty()) out.uvs = std::make_shared<std::vector<Vec2f>>(std::move(m.uvs));
        if (!m.color_index.empty()) out.colors = std::make_shared<std::vector<Vec3f>>(std::move(m.colors));
        out.positions = std::make_shared<std::vector<Vec3f>>(std::move(m.positions));
        out.indices = std::make_shared<std::vector<uint32_t>>(std::move(m.position_index));
        out.residency = BufferResidency::CpuOnly;
        return out;
    }
    struct Key {
        uint32_t p, n, t, c;
        bool operator==(const Key&) const = default;
    };
    auto hash = [](const Key& k) {
        uint64_t h = (static_cast<uint64_t>(k.p) << 32 | k.n) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 32;
        h = (h ^ (static_cast<uint64_t>(k.t) << 32 | k.c)) * 0xD6E8FEB86659FD93ull;
        return h ^ (h >> 32);
    };

    std::vector<Key> keys;
    keys.reserve(m.positions.size());
    std::size_t mask = 1024;
    while (mask < m.positions.size() * 2) mask *= 2;
    std::vector<uint32_t> table(mask, kNone);
    --mask;

    auto indices = std::make_shared<std::vector<uint32_t>>(corners);
    for (std::size_t i = 0; i < corners; ++i) {
        const Key key{m.position_index[i], m.normal_index[i], m.uv_index.empty() ? kNone : m.uv_index[i],
                      m.color_index.empty() ? kNone : m.color_index[i]};
        std::size_t slot = hash(key) & mask;
        while (table[slot] != kNone && !(keys[table[slot]] == key)) slot = (slot + 1) & mask;
        if (table[slot] == kNone) {
            table[slot] = static_cast<uint32_t>(keys.size());
            keys.push_back(key);
            (*indices)[i] = static_cast<uint32_t>(keys.size() - 1);
            if (keys.size() * 2 > mask) {
                mask = mask * 2 + 1;
                table.assign(mask + 1, kNone);
                for (std::size_t k = 0; k < keys.size(); ++k) {
                    std::size_t s = hash(keys[k]) & mask;
                    while (table[s] != kNone) s = (s + 1) & mask;
                    table[s] = static_cast<uint32_t>(k);
                }
            }
        } else {
            (*indices)[i] = table[slot];
        }
    }

    PolyMesh out;
    auto positions = std::make_shared<std::vector<Vec3f>>(keys.size());
    auto normals = std::make_shared<std::vector<Vec3f>>(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
        (*positions)[i] = m.positions[keys[i].p];
        (*normals)[i] = m.normals[keys[i].n];
    }
    if (!m.uv_index.empty()) {
        auto uvs = std::make_shared<std::vector<Vec2f>>(keys.size());
        for (std::size_t i = 0; i < keys.size(); ++i)
            if (keys[i].t != kNone) (*uvs)[i] = m.uvs[keys[i].t];
        out.uvs = std::move(uvs);
    }
    if (!m.color_index.empty()) {
        auto colors = std::make_shared<std::vector<Vec3f>>(keys.size(), Vec3f{1.0f, 1.0f, 1.0f});
        for (std::size_t i = 0; i < keys.size(); ++i)
            if (keys[i].c != kNone) (*colors)[i] = m.colors[keys[i].c];
        out.colors = std::move(colors);
    }
    out.positions = std::move(positions);
    out.normals = std::move(normals);
    out.indices = std::move(indices);
    out.residency = BufferResidency::CpuOnly;
    return out;
}

} // namespace sx::io::detail
