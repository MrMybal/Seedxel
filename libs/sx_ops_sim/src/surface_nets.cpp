#include "surface_nets.hpp"

#include <algorithm>
#include <cmath>

namespace sx::ops {

namespace {

Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

float len3(const Vec3f& a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }

} // namespace

void recompute_smooth_normals(const std::vector<Vec3f>& pos, const std::vector<uint32_t>& idx, std::vector<Vec3f>& out_nrm) {
    out_nrm.assign(pos.size(), Vec3f{0.0f, 0.0f, 0.0f});
    for (std::size_t t = 0; t + 2 < idx.size(); t += 3) {
        const uint32_t i0 = idx[t], i1 = idx[t + 1], i2 = idx[t + 2];
        if (i0 >= pos.size() || i1 >= pos.size() || i2 >= pos.size()) continue;
        const Vec3f fn = cross3(pos[i1] - pos[i0], pos[i2] - pos[i0]);
        out_nrm[i0] = out_nrm[i0] + fn;
        out_nrm[i1] = out_nrm[i1] + fn;
        out_nrm[i2] = out_nrm[i2] + fn;
    }
    for (auto& nv : out_nrm) {
        const float l = len3(nv);
        nv = (l > 1e-6f) ? (nv * (1.0f / l)) : Vec3f{0.0f, 1.0f, 0.0f};
    }
}

// 3D Surface-Nets smooth iso-surface extractor for 3D Eulerian fluid/smoke scalar fields!
void extract_surface_nets_mesh(const std::vector<float>& field,
                               uint32_t nx, uint32_t ny, uint32_t nz,
                               float iso,
                               const Vec3f& origin,
                               float cell_size,
                               std::vector<Vec3f>& out_pos,
                               std::vector<Vec3f>& out_nrm,
                               std::vector<Vec2f>& out_uv,
                               std::vector<uint32_t>& out_idx) {
    auto f_at = [&](uint32_t x, uint32_t y, uint32_t z) -> float {
        return field[(static_cast<std::size_t>(z) * ny + y) * nx + x];
    };
    const uint32_t cx_n = nx - 1u, cy_n = ny - 1u, cz_n = nz - 1u;
    std::vector<uint32_t> cell_vert(static_cast<std::size_t>(cx_n) * cy_n * cz_n, UINT32_MAX);
    auto cidx = [&](uint32_t x, uint32_t y, uint32_t z) -> std::size_t {
        return (static_cast<std::size_t>(z) * cy_n + y) * cx_n + x;
    };

    static constexpr int kEdges[12][2] = {
        {0,1},{2,3},{4,5},{6,7}, {0,2},{1,3},{4,6},{5,7}, {0,4},{1,5},{2,6},{3,7}
    };
    static constexpr int kOff[8][3] = {
        {0,0,0},{1,0,0},{0,1,0},{1,1,0},{0,0,1},{1,0,1},{0,1,1},{1,1,1}
    };

    // 1. Place one smooth zero-crossing average vertex per active boundary voxel cell
    for (uint32_t z = 0; z < cz_n; ++z) {
        for (uint32_t y = 0; y < cy_n; ++y) {
            for (uint32_t x = 0; x < cx_n; ++x) {
                float val[8];
                uint8_t mask = 0;
                for (int c = 0; c < 8; ++c) {
                    val[c] = f_at(x + static_cast<uint32_t>(kOff[c][0]),
                                  y + static_cast<uint32_t>(kOff[c][1]),
                                  z + static_cast<uint32_t>(kOff[c][2])) - iso;
                    if (val[c] >= 0.0f) mask |= static_cast<uint8_t>(1u << c);
                }
                if (mask == 0u || mask == 255u) continue;
                Vec3f avg{0.0f, 0.0f, 0.0f};
                int cross_cnt = 0;
                for (const auto& e : kEdges) {
                    const float a = val[e[0]], b = val[e[1]];
                    if ((a >= 0.0f) == (b >= 0.0f)) continue;
                    const float t = std::clamp(a / (a - b + 1e-6f), 0.0f, 1.0f);
                    avg.x += static_cast<float>(kOff[e[0]][0]) + (kOff[e[1]][0] - kOff[e[0]][0]) * t;
                    avg.y += static_cast<float>(kOff[e[0]][1]) + (kOff[e[1]][1] - kOff[e[0]][1]) * t;
                    avg.z += static_cast<float>(kOff[e[0]][2]) + (kOff[e[1]][2] - kOff[e[0]][2]) * t;
                    ++cross_cnt;
                }
                if (cross_cnt == 0) continue;
                avg = avg * (1.0f / static_cast<float>(cross_cnt));
                const Vec3f wp{
                    origin.x + (static_cast<float>(x) + avg.x) * cell_size,
                    origin.y + (static_cast<float>(y) + avg.y) * cell_size,
                    origin.z + (static_cast<float>(z) + avg.z) * cell_size,
                };
                cell_vert[cidx(x, y, z)] = static_cast<uint32_t>(out_pos.size());
                out_pos.push_back(wp);
                out_uv.push_back({(static_cast<float>(x) + avg.x) / static_cast<float>(nx),
                                  (static_cast<float>(z) + avg.z) / static_cast<float>(nz)});
            }
        }
    }

    auto emit_quad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d, bool flip) {
        if (a == UINT32_MAX || b == UINT32_MAX || c == UINT32_MAX || d == UINT32_MAX) return;
        if (!flip) {
            out_idx.push_back(a); out_idx.push_back(b); out_idx.push_back(c);
            out_idx.push_back(a); out_idx.push_back(c); out_idx.push_back(d);
        } else {
            out_idx.push_back(a); out_idx.push_back(c); out_idx.push_back(b);
            out_idx.push_back(a); out_idx.push_back(d); out_idx.push_back(c);
        }
    };

    // 2. Connect dual quads across every sign-changing grid edge (X, Y, Z). An edge has four cells around it
    // as soon as its two transverse coordinates are interior; the coordinate along the edge may start at 0
    // (skipping those edges left holes wherever the surface met the first grid layer).
    for (uint32_t z = 0; z < nz; ++z) {
        const bool in_z = z >= 1u && z < cz_n;
        for (uint32_t y = 0; y < ny; ++y) {
            const bool in_y = y >= 1u && y < cy_n;
            for (uint32_t x = 0; x < nx; ++x) {
                const bool in_x = x >= 1u && x < cx_n;
                const float v0 = f_at(x, y, z) - iso;
                if (x < cx_n && in_y && in_z) {
                    const float vx = f_at(x + 1, y, z) - iso;
                    if ((v0 >= 0.0f) != (vx >= 0.0f)) {
                        emit_quad(cell_vert[cidx(x, y - 1, z - 1)], cell_vert[cidx(x, y, z - 1)],
                                  cell_vert[cidx(x, y, z)], cell_vert[cidx(x, y - 1, z)], v0 < 0.0f);
                    }
                }
                if (y < cy_n && in_x && in_z) {
                    const float vy = f_at(x, y + 1, z) - iso;
                    if ((v0 >= 0.0f) != (vy >= 0.0f)) {
                        emit_quad(cell_vert[cidx(x - 1, y, z - 1)], cell_vert[cidx(x - 1, y, z)],
                                  cell_vert[cidx(x, y, z)], cell_vert[cidx(x, y, z - 1)], v0 < 0.0f);
                    }
                }
                if (z < cz_n && in_x && in_y) {
                    const float vz = f_at(x, y, z + 1) - iso;
                    if ((v0 >= 0.0f) != (vz >= 0.0f)) {
                        emit_quad(cell_vert[cidx(x - 1, y - 1, z)], cell_vert[cidx(x, y - 1, z)],
                                  cell_vert[cidx(x, y, z)], cell_vert[cidx(x - 1, y, z)], v0 < 0.0f);
                    }
                }
            }
        }
    }
    // 3. Two-pass Taubin (lambda/mu) volume-preserving smoothing to eliminate voxel stair-stepping!
    if (!out_pos.empty() && !out_idx.empty()) {
        std::vector<std::vector<uint32_t>> adj(out_pos.size());
        for (std::size_t t = 0; t + 2 < out_idx.size(); t += 3) {
            const uint32_t a = out_idx[t], b = out_idx[t + 1], c = out_idx[t + 2];
            adj[a].push_back(b); adj[a].push_back(c);
            adj[b].push_back(a); adj[b].push_back(c);
            adj[c].push_back(a); adj[c].push_back(b);
        }
        auto taubin_pass = [&](float factor) {
            std::vector<Vec3f> next_p = out_pos;
            for (std::size_t i = 0; i < out_pos.size(); ++i) {
                if (adj[i].empty()) continue;
                Vec3f avg{0, 0, 0};
                for (uint32_t nb : adj[i]) avg = avg + out_pos[nb];
                avg = avg * (1.0f / static_cast<float>(adj[i].size()));
                next_p[i] = out_pos[i] + (avg - out_pos[i]) * factor;
            }
            out_pos.swap(next_p);
        };
        for (int it = 0; it < 2; ++it) {
            taubin_pass(0.45f);
            taubin_pass(-0.47f);
        }
    }

    recompute_smooth_normals(out_pos, out_idx, out_nrm);
}

} // namespace sx::ops
