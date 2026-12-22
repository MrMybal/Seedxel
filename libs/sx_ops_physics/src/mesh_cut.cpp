#include "mesh_cut.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>

namespace sx::ops::detail {

namespace {

using Key = std::tuple<float, float, float>;
Key key_of(const Vec3f& p) { return {p.x, p.y, p.z}; }

struct Point2 {
    double x = 0.0, y = 0.0;
};

double area2(const Point2& a, const Point2& b, const Point2& c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

struct Loop {
    std::vector<uint32_t> ids;
    double area = 0.0;
};

bool point_in_loop(const Point2& p, const Loop& loop, const std::vector<Point2>& pts) {
    bool in = false;
    for (std::size_t i = 0, j = loop.ids.size() - 1; i < loop.ids.size(); j = i++) {
        const Point2 &a = pts[loop.ids[i]], &b = pts[loop.ids[j]];
        if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) in = !in;
    }
    return in;
}

bool segments_cross(const Point2& a, const Point2& b, const Point2& c, const Point2& d) {
    const double s1 = area2(a, b, c), s2 = area2(a, b, d), s3 = area2(c, d, a), s4 = area2(c, d, b);
    return ((s1 > 0.0) != (s2 > 0.0)) && ((s3 > 0.0) != (s4 > 0.0)) && s1 != 0.0 && s2 != 0.0 && s3 != 0.0 && s4 != 0.0;
}

// Joins a hole to its outer loop through the nearest vertex pair that no edge of either loop crosses.
bool bridge_hole(std::vector<uint32_t>& outer, const std::vector<uint32_t>& hole, const std::vector<Point2>& pts) {
    std::vector<std::tuple<double, std::size_t, std::size_t>> pairs;
    for (std::size_t i = 0; i < outer.size(); ++i) {
        for (std::size_t j = 0; j < hole.size(); ++j) {
            const double dx = pts[outer[i]].x - pts[hole[j]].x, dy = pts[outer[i]].y - pts[hole[j]].y;
            pairs.emplace_back(dx * dx + dy * dy, i, j);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    for (const auto& [d2, i, j] : pairs) {
        const Point2 &a = pts[outer[i]], &b = pts[hole[j]];
        bool blocked = false;
        for (const std::vector<uint32_t>* loop : {static_cast<const std::vector<uint32_t>*>(&outer), &hole}) {
            for (std::size_t k = 0; k < loop->size() && !blocked; ++k) {
                blocked = segments_cross(a, b, pts[(*loop)[k]], pts[(*loop)[(k + 1) % loop->size()]]);
            }
        }
        if (blocked) continue;
        std::vector<uint32_t> joined(outer.begin(), outer.begin() + static_cast<std::ptrdiff_t>(i) + 1);
        for (std::size_t k = 0; k <= hole.size(); ++k) joined.push_back(hole[(j + k) % hole.size()]);
        joined.insert(joined.end(), outer.begin() + static_cast<std::ptrdiff_t>(i), outer.end());
        outer = std::move(joined);
        return true;
    }
    return false;
}

// Every loop vertex ends up in a triangle (possibly of zero area), so later cuts still see a closed surface.
bool ear_clip(std::vector<uint32_t> ids, const std::vector<Point2>& pts, std::vector<std::array<uint32_t, 3>>& out) {
    while (ids.size() > 3) {
        const std::size_t n = ids.size();
        std::size_t best = n;
        double best_quality = -1.0;
        for (std::size_t i = 0; i < n; ++i) {
            const uint32_t ia = ids[(i + n - 1) % n], ib = ids[i], ic = ids[(i + 1) % n];
            const Point2 &a = pts[ia], &b = pts[ib], &c = pts[ic];
            const double ar = area2(a, b, c);
            const double longest = std::max({(b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y),
                                             (c.x - b.x) * (c.x - b.x) + (c.y - b.y) * (c.y - b.y),
                                             (a.x - c.x) * (a.x - c.x) + (a.y - c.y) * (a.y - c.y), 1e-30});
            const double quality = ar / longest;
            if (quality < -1e-7) continue;
            bool contains = false;
            for (std::size_t k = 0; k < n && !contains; ++k) {
                const uint32_t ip = ids[k];
                if (ip == ia || ip == ib || ip == ic) continue;
                const Point2& p = pts[ip];
                contains = area2(a, b, p) > 0.0 && area2(b, c, p) > 0.0 && area2(c, a, p) > 0.0;
            }
            if (!contains && quality > best_quality) {
                best = i;
                best_quality = quality;
            }
        }
        if (best == n) return false;
        out.push_back({ids[(best + n - 1) % n], ids[best], ids[(best + 1) % n]});
        ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(best));
    }
    if (ids.size() == 3) out.push_back({ids[0], ids[1], ids[2]});
    return true;
}

// `edges` are the directed cap boundary edges (interior on their left seen from +nrm).
bool triangulate_cap(const std::map<std::pair<Key, Key>, int>& edges, const Vec3f& nrm, std::vector<CutTriangle>& out) {
    std::map<Key, uint32_t> index;
    std::vector<Vec3f> points;
    auto id_of = [&](const Key& k) {
        const auto [it, fresh] = index.emplace(k, static_cast<uint32_t>(points.size()));
        if (fresh) points.push_back({std::get<0>(k), std::get<1>(k), std::get<2>(k)});
        return it->second;
    };
    std::multimap<uint32_t, uint32_t> next;
    for (const auto& [edge, count] : edges) {
        for (int k = 0; k < count; ++k) next.emplace(id_of(edge.first), id_of(edge.second));
    }
    if (next.empty()) return true;

    const Vec3f up = std::abs(nrm.y) < 0.9f ? Vec3f{0, 1, 0} : Vec3f{1, 0, 0};
    const Vec3f u = normalize(cross3(up, nrm)), v = cross3(nrm, u);
    std::vector<Point2> pts;
    for (const auto& p : points) {
        const Vec3f d = p - points[0];
        pts.push_back({static_cast<double>(dot3(d, u)), static_cast<double>(dot3(d, v))});
    }

    std::vector<Loop> outers, holes;
    while (!next.empty()) {
        Loop loop;
        const uint32_t start = next.begin()->first;
        uint32_t cur = start, prev = start;
        do {
            loop.ids.push_back(cur);
            const auto range = next.equal_range(cur);
            if (range.first == range.second) return false;
            // Several loops can touch at one vertex: take the sharpest right turn to keep them apart.
            auto pick = range.first;
            if (prev != cur) {
                const double in = std::atan2(pts[cur].y - pts[prev].y, pts[cur].x - pts[prev].x);
                double best = 1e9;
                for (auto it = range.first; it != range.second; ++it) {
                    double turn = std::atan2(pts[it->second].y - pts[cur].y, pts[it->second].x - pts[cur].x) - in;
                    while (turn <= -3.14159265358979) turn += 6.28318530717959;
                    while (turn > 3.14159265358979) turn -= 6.28318530717959;
                    if (turn < best) { best = turn; pick = it; }
                }
            }
            prev = cur;
            cur = pick->second;
            next.erase(pick);
        } while (cur != start);
        for (std::size_t i = 0; i < loop.ids.size(); ++i) {
            const Point2 &a = pts[loop.ids[i]], &b = pts[loop.ids[(i + 1) % loop.ids.size()]];
            loop.area += 0.5 * (a.x * b.y - a.y * b.x);
        }
        if (loop.ids.size() < 3) return false;
        (loop.area >= 0.0 ? outers : holes).push_back(std::move(loop));
    }

    std::vector<std::vector<const Loop*>> holes_of(outers.size());
    for (const auto& h : holes) {
        std::size_t owner = outers.size();
        for (std::size_t o = 0; o < outers.size(); ++o) {
            if (point_in_loop(pts[h.ids[0]], outers[o], pts) && (owner == outers.size() || outers[o].area < outers[owner].area)) owner = o;
        }
        if (owner == outers.size()) return false;
        holes_of[owner].push_back(&h);
    }
    std::vector<std::array<uint32_t, 3>> tris;
    for (std::size_t o = 0; o < outers.size(); ++o) {
        std::vector<uint32_t> ids = outers[o].ids;
        for (const Loop* h : holes_of[o]) {
            if (!bridge_hole(ids, h->ids, pts)) return false;
        }
        if (!ear_clip(std::move(ids), pts, tris)) return false;
    }
    for (const auto& t : tris) {
        CutTriangle ct;
        ct.p = {points[t[0]], points[t[1]], points[t[2]]};
        ct.interior = true;
        out.push_back(ct);
    }
    return true;
}

struct ClipVertex {
    Vec3f p, color;
    float d = 0.0f;
};

// The endpoints are ordered first so that both triangles sharing the edge compute bit-identical points.
ClipVertex cross_edge(ClipVertex a, ClipVertex b) {
    if (key_of(b.p) < key_of(a.p)) std::swap(a, b);
    const float t = a.d / (a.d - b.d);
    return {a.p + (b.p - a.p) * t, a.color + (b.color - a.color) * t, 0.0f};
}

} // namespace

std::vector<CutTriangle> closed_mesh_triangles(const PolyMesh& mesh, const Vec3f& color) {
    if (!mesh.positions || !mesh.indices || mesh.indices->size() < 12) return {};
    const auto& pos = *mesh.positions;
    const bool has_col = mesh.colors && mesh.colors->size() == pos.size();
    const Bounds3f b = mesh.compute_bounds();
    const float grid = std::max(1e-5f, len3(b.max_pt - b.min_pt) * 2e-6f);
    auto snap = [&](const Vec3f& p) {
        return Vec3f{std::round(p.x / grid) * grid + 0.0f, std::round(p.y / grid) * grid + 0.0f, std::round(p.z / grid) * grid + 0.0f};
    };
    std::vector<CutTriangle> out;
    std::map<std::pair<Key, Key>, int> edges;
    for (std::size_t t = 0; t + 2 < mesh.indices->size(); t += 3) {
        CutTriangle ct;
        for (std::size_t k = 0; k < 3; ++k) {
            const uint32_t id = (*mesh.indices)[t + k];
            if (id >= pos.size()) return {};
            ct.p[k] = snap(pos[id]);
            ct.color[k] = has_col ? (*mesh.colors)[id] : color;
        }
        const Key a = key_of(ct.p[0]), c = key_of(ct.p[1]), d = key_of(ct.p[2]);
        if (a == c || c == d || a == d) continue;
        ++edges[{a, c}]; ++edges[{c, d}]; ++edges[{d, a}];
        out.push_back(ct);
    }
    for (const auto& [edge, count] : edges) {
        const auto opposite = edges.find({edge.second, edge.first});
        if (opposite == edges.end() || opposite->second != count) return {};
    }
    return out;
}

bool clip_closed_mesh(std::vector<CutTriangle>& tris, const ConvexPoly3D& cell) {
    for (const auto& face : cell.faces) {
        if (face.verts.size() < 3 || tris.empty()) continue;
        const Vec3f n = normalize(face.normal);
        float scale = 0.0f;
        for (const auto& t : tris) scale = std::max(scale, len3(t.p[0] - face.verts[0]));
        const float eps = std::max(1e-6f, scale * 1e-6f);

        std::vector<CutTriangle> kept;
        kept.reserve(tris.size());
        std::map<std::pair<Key, Key>, int> on_plane;
        auto add_edge = [&](const Vec3f& a, const Vec3f& b) {
            const Key ka = key_of(a), kb = key_of(b);
            if (ka == kb) return;
            const auto twin = on_plane.find({kb, ka});
            if (twin != on_plane.end()) {
                if (--twin->second == 0) on_plane.erase(twin);
            } else {
                ++on_plane[{ka, kb}];
            }
        };
        bool any_out = false;
        for (const auto& t : tris) {
            std::array<ClipVertex, 3> v;
            int outside = 0, inside = 0;
            for (std::size_t k = 0; k < 3; ++k) {
                float d = dot3(t.p[k] - face.verts[0], n);
                if (std::abs(d) <= eps) d = 0.0f;
                v[k] = {t.p[k], t.color[k], d};
                outside += d > 0.0f;
                inside += d < 0.0f;
            }
            any_out = any_out || outside > 0;
            if (outside > 0 && inside == 0) continue;
            if (outside == 0 && inside == 0) {
                // In the plane: part of the surface only when the solid is behind it.
                if (dot3(cross3(t.p[1] - t.p[0], t.p[2] - t.p[0]), n) <= 0.0f) continue;
            }
            std::vector<ClipVertex> poly;
            for (std::size_t k = 0; k < 3; ++k) {
                const ClipVertex &a = v[k], &b = v[(k + 1) % 3];
                if (a.d <= 0.0f) poly.push_back(a);
                if ((a.d < 0.0f && b.d > 0.0f) || (a.d > 0.0f && b.d < 0.0f)) poly.push_back(cross_edge(a, b));
            }
            for (std::size_t k = 0; k < poly.size(); ++k) {
                const ClipVertex &a = poly[k], &b = poly[(k + 1) % poly.size()];
                if (a.d == 0.0f && b.d == 0.0f) add_edge(b.p, a.p);
            }
            for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
                CutTriangle ct;
                ct.p = {poly[0].p, poly[k].p, poly[k + 1].p};
                ct.color = {poly[0].color, poly[k].color, poly[k + 1].color};
                ct.interior = t.interior;
                kept.push_back(ct);
            }
        }
        if (!any_out) continue;
        if (!triangulate_cap(on_plane, n, kept)) return false;
        tris = std::move(kept);
    }
    return true;
}

} // namespace sx::ops::detail
