#include "building_solver.hpp"

#include "sx/core/hash.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace sx::ops {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kWall = kFacadeThicknessM;
constexpr float kLandingThicknessM = 0.2f;
constexpr float kPolygonBayM = 4.0f;

using Rect = LocalRect;

float width_x(const Rect& r) { return r.max_x - r.min_x; }
float width_z(const Rect& r) { return r.max_z - r.min_z; }
float mid_x(const Rect& r) { return (r.min_x + r.max_x) * 0.5f; }
float mid_z(const Rect& r) { return (r.min_z + r.max_z) * 0.5f; }

std::vector<Vec3f> ring_of(const Rect& r) {
    return {{r.min_x, 0, r.min_z}, {r.max_x, 0, r.min_z}, {r.max_x, 0, r.max_z}, {r.min_x, 0, r.max_z}};
}

Rect bounds_of(const std::vector<Vec3f>& poly) {
    Rect r{1e9f, -1e9f, 1e9f, -1e9f};
    for (const auto& p : poly) {
        r.min_x = std::min(r.min_x, p.x); r.max_x = std::max(r.max_x, p.x);
        r.min_z = std::min(r.min_z, p.z); r.max_z = std::max(r.max_z, p.z);
    }
    return r;
}

// Yaw, in the building frame, of a module whose front (+Z) looks along (nx, nz).
float yaw_facing(float nx, float nz) { return std::atan2(-nx, nz); }

enum class BayType : uint8_t { Window, Door, Solid };

struct Bay {
    std::size_t edge = 0;
    Vec3f a, b;             // Outer face, along the counter-clockwise outline
    float nx = 0.0f, nz = 1.0f;
    float width = 4.0f;
    float miter_a = 0.0f, miter_b = 0.0f;
    bool solid = false;
};

// Bay of one storey
struct FacadeBay {
    Bay bay;
    BayType type = BayType::Window;
    std::size_t room = 0; // Tile behind a door
};

struct TierShell {
    BuildingTier tier;
    std::vector<Vec3f> inner;    // Area inside the walls
    bool clipped = false;        // The inner outline is not made of rectangles
    Rect main;                   // Street wing inside the walls (bounding rectangle when clipped)
    std::vector<Rect> wings;     // Rear wings; each one touches the back of `main`
    std::vector<Bay> bays;
    std::vector<float> front_cuts, back_cuts; // x where a cross wall meets the facade between two windows
};

struct Tile {
    Rect r;
    RoomType type = RoomType::Storage;
    int32_t apt = -1;
    int open_group = -1;      // Tiles of one group are one space without walls
    bool is_void = false;
    bool has_door_zone = false;
    Rect door_zone;           // Doors only inside this rectangle (landing of a stairwell)
};

struct SharedEdge {
    std::size_t a = 0, b = 0;
    bool along_x = true;
    float c = 0.0f, lo = 0.0f, hi = 0.0f;
};

struct Door {
    std::size_t a = 0, b = 0;
    bool along_x = true;
    float c = 0.0f, pos = 0.0f, width = 0.9f;
    bool open = false;        // Whole shared edge, no wall
    std::size_t edge = 0;
};

struct Level {
    uint32_t floor_index = 0;
    float y = 0.0f;
    bool basement = false;
    bool attic = false;
    std::size_t tier = 0;
};

enum class Scheme { House, DoubleCorridor, SingleCorridor };

struct StairFit {
    bool ok = false;
    float arrival = 1.0f, run = 2.5f, landing = 1.0f, depth = 4.5f;
};

StairFit fit_stair(float available, float floor_height) {
    const float n = static_cast<float>(stair_steps_for_rise(floor_height * 0.5f));
    StairFit f;
    float tread = (available - 2.1f) / n;
    if (tread < 0.22f) {
        f.arrival = f.landing = 0.9f;
        tread = (available - 1.9f) / n;
    }
    if (tread < 0.185f) return f;
    f.run = n * std::min(tread, 0.28f);
    f.depth = f.arrival + f.run + f.landing + 0.1f;
    if (available - f.depth < 1.2f) f.depth = available;
    f.landing = f.depth - f.arrival - f.run - 0.1f;
    f.ok = true;
    return f;
}

struct Obb {
    float cx = 0, cz = 0, ux = 1, uz = 0, hx = 0.5f, hz = 0.5f, y0 = 0.0f, y1 = 3.0f;
};

bool overlaps(const Obb& a, const Obb& b) {
    if (a.y1 <= b.y0 + 1e-3f || b.y1 <= a.y0 + 1e-3f) return false;
    const float dx = b.cx - a.cx, dz = b.cz - a.cz;
    const float reach = a.hx + a.hz + b.hx + b.hz;
    if (dx * dx + dz * dz > reach * reach) return false;
    const float axes[4][2] = {{a.ux, a.uz}, {-a.uz, a.ux}, {b.ux, b.uz}, {-b.uz, b.ux}};
    for (const auto& ax : axes) {
        const float ra = a.hx * std::abs(a.ux * ax[0] + a.uz * ax[1]) + a.hz * std::abs(-a.uz * ax[0] + a.ux * ax[1]);
        const float rb = b.hx * std::abs(b.ux * ax[0] + b.uz * ax[1]) + b.hz * std::abs(-b.uz * ax[0] + b.ux * ax[1]);
        if (std::abs(dx * ax[0] + dz * ax[1]) >= ra + rb - 1e-3f) return false;
    }
    return true;
}

Obb strip_between(float x0, float z0, float x1, float z1, float width) {
    const float dx = x1 - x0, dz = z1 - z0, l = std::sqrt(dx * dx + dz * dz);
    Obb o;
    o.cx = (x0 + x1) * 0.5f;
    o.cz = (z0 + z1) * 0.5f;
    if (l > 1e-4f) { o.ux = dx / l; o.uz = dz / l; }
    o.hx = l * 0.5f + width * 0.25f;
    o.hz = width * 0.5f;
    o.y1 = 2.1f;
    return o;
}

// Places furniture in one room: never outside the walls, over another piece, in front of a door, or on the straight
// walk between a door and the free point of the room.
class RoomFurnisher {
public:
    RoomFurnisher(RoomSpec& room, std::vector<Vec3f> area, std::vector<Obb> obstacles, const std::vector<Obb>& windows, uint32_t seed)
        : room_(room), area_(std::move(area)), blocked_(std::move(obstacles)), windows_(windows), seed_(seed) {
        ok_ = area_.size() >= 3 && signed_area_xz(area_) > 1.0f;
    }

    bool usable() const { return ok_; }
    float area() const { return ok_ ? signed_area_xz(area_) : 0.0f; }
    float random(uint32_t salt) const { return hash_unit_f32(seed_, room_.id, salt); }

    struct Part {
        const char* kind;
        float ox, oz; // From the centre of the group, +oz towards the room
        Vec3f size;
        float y = 0.0f;
        float yaw = 0.0f;
    };

    bool against_wall(float w, float d, float h, const std::vector<Part>& parts, bool centred = false) {
        if (!ok_) return false;
        const std::size_t n = area_.size();
        const std::size_t first = static_cast<std::size_t>(random(100u + calls_++) * static_cast<float>(n));
        for (std::size_t k = 0; k < n; ++k) {
            const Vec3f& a = area_[(first + k) % n];
            const Vec3f& b = area_[(first + k + 1) % n];
            const float ex = b.x - a.x, ez = b.z - a.z, el = std::sqrt(ex * ex + ez * ez);
            if (el < w + 0.02f) continue;
            const float tx = ex / el, tz = ez / el, nx = -tz, nz = tx;
            const float span = el - w - 0.02f;
            const int steps = std::max(1, static_cast<int>(std::ceil(span / 0.3f)));
            for (int i = 0; i <= steps; ++i) {
                float f = static_cast<float>(i) / static_cast<float>(steps);
                if (centred) f = 0.5f + (i % 2 == 0 ? 0.5f : -0.5f) * static_cast<float>((i + 1) / 2 * 2) / static_cast<float>(steps + 1);
                const float t = w * 0.5f + 0.01f + span * std::clamp(f, 0.0f, 1.0f);
                Obb o;
                o.cx = a.x + tx * t + nx * (d * 0.5f + 0.01f);
                o.cz = a.z + tz * t + nz * (d * 0.5f + 0.01f);
                if (try_place(o, yaw_facing(nx, nz), w, d, h, parts)) return true;
            }
        }
        return false;
    }

    bool free_standing(float w, float d, float h, const std::vector<Part>& parts, float margin = 0.5f) {
        if (!ok_) return false;
        const Rect r = bounds_of(area_);
        const bool turn = width_x(r) < width_z(r);
        const float cx = mid_x(r), cz = mid_z(r);
        struct Spot { float x, z, d2; };
        std::vector<Spot> spots;
        for (float x = cx; x < r.max_x; x += 0.45f) {
            for (float z = cz; z < r.max_z; z += 0.45f) {
                const float dx = x - cx, dz = z - cz, q = dx * dx + dz * dz;
                spots.push_back({x, z, q});
                if (dx > 0) spots.push_back({cx - dx, z, q});
                if (dz > 0) spots.push_back({x, cz - dz, q});
                if (dx > 0 && dz > 0) spots.push_back({cx - dx, cz - dz, q});
            }
        }
        std::stable_sort(spots.begin(), spots.end(), [](const Spot& a, const Spot& b) { return a.d2 < b.d2; });
        for (int pass = 0; pass < 2; ++pass) {
            const float yaw = (pass == 0) == turn ? kPi * 0.5f : 0.0f;
            for (const auto& s : spots) {
                Obb o;
                o.cx = s.x;
                o.cz = s.z;
                if (try_place(o, yaw, w, d, h, parts, margin)) return true;
            }
        }
        return false;
    }

    void ceiling_lights(float ceiling) {
        if (!ok_) return;
        const Rect r = bounds_of(area_);
        const int nx = std::clamp(static_cast<int>(std::round(width_x(r) / 4.5f)), 1, 8);
        const int nz = std::clamp(static_cast<int>(std::round(width_z(r) / 4.5f)), 1, 8);
        for (int ix = 0; ix < nx; ++ix) {
            for (int iz = 0; iz < nz; ++iz) {
                const float x = r.min_x + width_x(r) * (static_cast<float>(ix) + 0.5f) / static_cast<float>(nx);
                const float z = r.min_z + width_z(r) * (static_cast<float>(iz) + 0.5f) / static_cast<float>(nz);
                bool inside = true;
                for (float sx : {-0.25f, 0.25f}) {
                    for (float sz : {-0.25f, 0.25f}) inside = inside && point_in_poly_xz(x + sx, z + sz, area_);
                }
                if (inside) room_.furniture.push_back({"ceiling_light", {x, ceiling - 0.07f, z}, 0.0f, {0.4f, 0.07f, 0.4f}});
            }
        }
    }

private:
    RoomSpec& room_;
    std::vector<Vec3f> area_;
    std::vector<Obb> blocked_;
    const std::vector<Obb>& windows_;
    uint32_t seed_ = 0;
    uint32_t calls_ = 0;
    bool ok_ = false;

    bool try_place(Obb o, float yaw, float w, float d, float h, const std::vector<Part>& parts, float margin = 0.0f) {
        o.ux = std::cos(yaw);
        o.uz = std::sin(yaw);
        o.hx = w * 0.5f + margin;
        o.hz = d * 0.5f + margin;
        o.y1 = h;
        for (const auto& b : blocked_) {
            if (overlaps(o, b)) return false;
        }
        if (h > 1.3f) {
            for (const auto& b : windows_) {
                if (overlaps(o, b)) return false;
            }
        }
        for (float sx : {-1.0f, 1.0f}) {
            for (float sz : {-1.0f, 1.0f}) {
                const float x = o.cx + sx * o.hx * o.ux - sz * o.hz * o.uz, z = o.cz + sx * o.hx * o.uz + sz * o.hz * o.ux;
                if (!inside(x, z)) return false;
            }
        }
        o.hx = w * 0.5f;
        o.hz = d * 0.5f;
        blocked_.push_back(o);
        for (const auto& p : parts) {
            InteriorFurniture f;
            f.kind = p.kind;
            f.local_pos = {o.cx + p.ox * o.ux - p.oz * o.uz, p.y, o.cz + p.ox * o.uz + p.oz * o.ux};
            f.local_yaw = yaw + p.yaw;
            f.size = p.size;
            room_.furniture.push_back(std::move(f));
        }
        return true;
    }

    // The area is convex and counter-clockwise.
    bool inside(float x, float z) const {
        const std::size_t n = area_.size();
        for (std::size_t i = 0; i < n; ++i) {
            const Vec3f& a = area_[i];
            const Vec3f& b = area_[(i + 1) % n];
            const float ex = b.x - a.x, ez = b.z - a.z;
            if (ex * (z - a.z) - ez * (x - a.x) < -2e-3f * std::sqrt(ex * ex + ez * ez)) return false;
        }
        return true;
    }
};

void furnish_room(RoomFurnisher& f, const BuildingSpec& b, RoomType type, bool unit_has_kitchen, bool unit_has_bedroom) {
    if (!f.usable()) return;
    const float wealth = std::clamp(b.wealth, 0.0f, 1.0f);
    const float area = f.area();
    auto single = [&](const char* kind, float w, float d, float h, bool centred = false) {
        return f.against_wall(w, d, h, {{kind, 0, 0, {w, h, d}}}, centred);
    };
    auto bed = [&]() {
        const float w = wealth > 0.35f ? 1.6f : 0.95f, side = 0.45f;
        const float total = w + 2.0f * side + 0.04f;
        const float table_z = -2.05f * 0.5f + 0.22f;
        if (f.against_wall(total, 2.05f, 0.75f,
                           {{"bed", 0, 0, {w, 0.6f, 2.0f}},
                            {"nightstand", -(w + side) * 0.5f - 0.01f, table_z, {0.42f, 0.5f, 0.4f}},
                            {"nightstand", (w + side) * 0.5f + 0.01f, table_z, {0.42f, 0.5f, 0.4f}},
                            {"lamp", (w + side) * 0.5f + 0.01f, table_z, {0.2f, 0.25f, 0.2f}, 0.5f}}, true)) return;
        if (f.against_wall(w, 2.05f, 0.6f, {{"bed", 0, 0, {w, 0.6f, 2.0f}}})) return;
        f.against_wall(2.0f, 0.95f, 0.6f, {{"bed", 0, 0, {0.95f, 0.6f, 2.0f}, 0.0f, kPi * 0.5f}});
    };
    auto desk = [&](float w) {
        return f.against_wall(w, 1.35f, 1.0f,
                              {{"desk", 0, -0.32f, {w, 0.75f, 0.68f}}, {"chair", 0, 0.38f, {0.5f, 0.95f, 0.5f}, 0.0f, kPi}});
    };
    auto dining = [&](float w) {
        const float cx = w * 0.27f;
        return f.free_standing(w, 1.95f, 0.95f,
                               {{"table", 0, 0, {w, 0.75f, 0.85f}},
                                {"chair", -cx, -0.72f, {0.45f, 0.9f, 0.45f}},
                                {"chair", cx, -0.72f, {0.45f, 0.9f, 0.45f}},
                                {"chair", -cx, 0.72f, {0.45f, 0.9f, 0.45f}, 0.0f, kPi},
                                {"chair", cx, 0.72f, {0.45f, 0.9f, 0.45f}, 0.0f, kPi}}, 0.05f);
    };
    auto kitchen_line = [&](bool compact) {
        const float cw = compact ? 1.2f : 1.8f, total = cw + 1.35f;
        if (f.against_wall(total, 0.66f, 1.8f,
                           {{"counter", -total * 0.5f + cw * 0.5f, 0, {cw, 0.9f, 0.62f}},
                            {"stove", -total * 0.5f + cw + 0.32f, 0, {0.6f, 0.9f, 0.62f}},
                            {"fridge", total * 0.5f - 0.33f, 0, {0.62f, 1.8f, 0.64f}}})) return;
        if (!f.against_wall(1.25f, 0.66f, 0.9f, {{"counter", -0.32f, 0, {0.6f, 0.9f, 0.62f}}, {"stove", 0.32f, 0, {0.6f, 0.9f, 0.62f}}}) &&
            single("stove", 0.6f, 0.62f, 0.9f)) {
            single("counter", 0.6f, 0.62f, 0.9f);
        }
        single("fridge", 0.62f, 0.64f, 1.8f);
    };
    auto shelves = [&](const char* kind, float w, float d, float h, int count) {
        for (int i = 0; i < count; ++i) {
            if (!single(kind, w, d, h)) break;
        }
    };

    switch (type) {
        case RoomType::LivingRoom: {
            const float w = wealth > 0.3f ? 2.1f : 1.6f;
            if (!unit_has_kitchen) kitchen_line(true);
            if (!unit_has_bedroom) bed();
            if (!f.against_wall(w, 1.95f, 0.85f,
                                {{"sofa", 0, -0.52f, {w, 0.85f, 0.9f}}, {"table", 0, 0.62f, {1.0f, 0.42f, 0.55f}}}, true)) {
                f.against_wall(1.5f, 0.9f, 0.85f, {{"sofa", 0, 0, {1.5f, 0.85f, 0.9f}}});
            }
            f.against_wall(1.4f, 0.42f, 1.15f, {{"cabinet", 0, 0, {1.4f, 0.45f, 0.42f}}, {"tv", 0, 0, {1.1f, 0.62f, 0.08f}, 0.47f}}, true);
            if (area > 14.0f) dining(1.5f);
            single("shelf", 1.2f, 0.35f, 1.9f);
            if (wealth > 0.55f) single("armchair", 0.85f, 0.85f, 0.85f);
            if (wealth > 0.4f) single("plant", 0.4f, 0.4f, 1.1f);
            break;
        }
        case RoomType::DiningRoom:
            dining(wealth > 0.6f ? 2.0f : 1.6f);
            single("cabinet", 1.4f, 0.45f, 0.95f, true);
            single("plant", 0.4f, 0.4f, 1.1f);
            break;
        case RoomType::Bedroom:
            bed();
            single("wardrobe", wealth > 0.5f ? 1.8f : 1.2f, 0.6f, 2.0f);
            if (area > 9.0f) desk(1.1f);
            if (wealth > 0.6f) single("shelf", 0.9f, 0.32f, 1.7f);
            break;
        case RoomType::Kitchen:
            kitchen_line(area < 7.0f);
            if (area > 11.0f) dining(1.3f);
            break;
        case RoomType::Bathroom:
            single("toilet", 0.42f, 0.68f, 0.8f);
            single("sink", 0.55f, 0.45f, 0.85f);
            if (!(wealth > 0.45f && single("bathtub", 1.65f, 0.75f, 0.55f))) single("shower", 0.85f, 0.85f, 2.0f);
            break;
        case RoomType::Restroom:
            shelves("toilet", 0.6f, 0.7f, 0.8f, std::clamp(static_cast<int>(area / 4.0f), 1, 4));
            shelves("sink", 0.6f, 0.45f, 0.85f, std::clamp(static_cast<int>(area / 6.0f), 1, 3));
            break;
        case RoomType::Office: {
            const int desks = std::clamp(static_cast<int>(area / 8.0f), 1, 14);
            for (int i = 0; i < desks; ++i) {
                if (desk(1.5f)) continue;
                if (!f.free_standing(1.5f, 1.35f, 1.0f, {{"desk", 0, -0.32f, {1.5f, 0.75f, 0.68f}},
                                                          {"chair", 0, 0.38f, {0.5f, 0.95f, 0.5f}, 0.0f, kPi}}, 0.35f)) break;
            }
            single("shelf", 1.2f, 0.4f, 1.9f);
            if (wealth > 0.35f) single("plant", 0.4f, 0.4f, 1.1f);
            break;
        }
        case RoomType::MeetingRoom: {
            for (const float w : {3.2f, 2.4f, 1.6f}) {
                std::vector<RoomFurnisher::Part> parts{{"table", 0, 0, {w, 0.75f, 1.1f}}};
                const int seats = static_cast<int>(w / 0.75f);
                for (int i = 0; i < seats; ++i) {
                    const float x = (static_cast<float>(i) + 0.5f - static_cast<float>(seats) * 0.5f) * w / static_cast<float>(seats);
                    parts.push_back({"chair", x, -0.85f, {0.48f, 0.95f, 0.48f}});
                    parts.push_back({"chair", x, 0.85f, {0.48f, 0.95f, 0.48f}, 0.0f, kPi});
                }
                if (f.free_standing(w, 2.25f, 1.0f, parts, 0.1f)) break;
            }
            f.against_wall(1.6f, 0.06f, 1.9f, {{"whiteboard", 0, 0, {1.6f, 1.0f, 0.05f}, 0.9f}}, true);
            break;
        }
        case RoomType::Shop: {
            single("counter", std::min(2.4f, 1.0f + area * 0.04f), 0.7f, 1.0f);
            shelves("shelf", 1.5f, 0.45f, 1.8f, std::clamp(static_cast<int>(area / 9.0f), 1, 8));
            for (int i = 0; i < std::clamp(static_cast<int>(area / 14.0f), 0, 5); ++i) {
                if (!f.free_standing(1.4f, 0.8f, 0.9f, {{"table", 0, 0, {1.4f, 0.85f, 0.8f}}}, 0.4f)) break;
            }
            break;
        }
        case RoomType::Storage:
            shelves("shelf", 1.8f, 0.6f, 2.0f, std::clamp(static_cast<int>(area / 8.0f), 1, 12));
            if (area > 60.0f) {
                for (int i = 0; i < std::clamp(static_cast<int>(area / 45.0f), 1, 8); ++i) {
                    if (!f.free_standing(3.0f, 1.8f, 1.9f, {{"machine", 0, 0, {3.0f, 1.9f, 1.8f}}}, 0.7f)) break;
                }
            }
            if (area > 7.0f) shelves("crate", 1.0f, 1.0f, 0.95f, std::clamp(static_cast<int>(area / 25.0f), 1, 6));
            break;
        case RoomType::Lobby:
            if (area > 9.0f) {
                f.against_wall(1.6f, 1.45f, 1.05f, {{"chair", 0, -0.45f, {0.5f, 0.95f, 0.5f}}, {"counter", 0, 0.35f, {1.6f, 1.05f, 0.6f}}});
            }
            shelves("bench", 1.5f, 0.45f, 0.45f, std::clamp(static_cast<int>(area / 14.0f), 1, 8));
            single("plant", 0.45f, 0.45f, 1.3f);
            break;
        case RoomType::Hallway:
            single("cabinet", 0.7f, 0.3f, 0.95f);
            break;
        case RoomType::Basement:
            if (f.random(5u) < 0.35f) single("boiler", 0.9f, 0.9f, 1.7f);
            shelves("shelf", 1.5f, 0.5f, 1.9f, std::clamp(static_cast<int>(area / 10.0f), 1, 5));
            shelves("crate", 0.8f, 0.8f, 0.75f, std::clamp(static_cast<int>(area / 14.0f), 1, 4));
            break;
        case RoomType::Attic:
            for (int i = 0; i < std::clamp(static_cast<int>(area / 25.0f), 1, 5); ++i) {
                if (!f.free_standing(0.8f, 0.8f, 0.75f, {{"crate", 0, 0, {0.8f, 0.75f, 0.8f}}}, 0.3f)) break;
            }
            break;
        default: break;
    }
}

void set_finishes(RoomSpec& r, const BuildingSpec& b) {
    switch (r.type) {
        case RoomType::Bathroom:
        case RoomType::Restroom: r.floor_finish = "tiles"; r.wall_finish = "tiles"; break;
        case RoomType::Kitchen: r.floor_finish = "tiles"; r.wall_finish = "plaster"; break;
        case RoomType::LivingRoom:
        case RoomType::DiningRoom:
        case RoomType::Bedroom:
        case RoomType::Hallway:
            r.floor_finish = b.wealth < 0.3f ? "vinyl" : "parquet";
            r.wall_finish = b.construction_year != 0 && b.construction_year < 1950 && b.wealth > 0.3f ? "wallpaper" : "plaster";
            break;
        case RoomType::Office:
        case RoomType::MeetingRoom: r.floor_finish = "carpet"; break;
        case RoomType::Lobby: r.floor_finish = "stone"; break;
        case RoomType::Shop: r.floor_finish = b.wealth > 0.5f ? "stone" : "tiles"; break;
        case RoomType::Corridor: r.floor_finish = b.zone == BuildingZone::Downtown ? "carpet" : "tiles"; break;
        case RoomType::Attic: r.floor_finish = "wood"; r.wall_finish = "brick"; break;
        default: r.floor_finish = "concrete"; r.wall_finish = "concrete"; break;
    }
}

class BuildingSolver {
public:
    BuildingSolver(BuildingSpec& b, float grid, uint32_t seed)
        : b_(b), bay_(facade_bay_width(grid)), seed_(seed + b.id * 7919u), fh_(b.floor_height_m), clear_h_(b.floor_height_m - kSlabThicknessM) {}

    // False when no stairs fit: a building without them has a single level.
    bool can_climb() const { return has_stair_ || b_.floors == 1u; }

    void find_entrance() {
        shells_.push_back(make_shell(b_.tiers.front()));
        pick_entrance();
    }

    BuildingSolveReport run() {
        b_.placements.clear();
        b_.floorplans.clear();
        b_.exterior_openings.clear();
        b_.interior_doors.clear();
        b_.vertical_cores.clear();
        for (const auto& t : b_.tiers) shells_.push_back(make_shell(t));
        pick_entrance();
        const uint32_t basements = b_.basement_floors;
        const bool attic = b_.has_attic;
        plan_core(true);
        if (!has_stair_ && b_.floors > 1u) {
            // The slanted walls of a narrow lot can leave more room at the front than behind a central corridor.
            b_.basement_floors = basements;
            b_.has_attic = attic;
            plan_core(false);
        }
        if (!has_stair_ && b_.floors > 1u) return report_;
        make_levels();
        for (std::size_t i = 0; i < levels_.size(); ++i) solve_level(i);
        connect_levels();
        place_slabs();
        place_stairs();
        dress_building(b_);
        return report_;
    }

private:
    BuildingSpec& b_;
    float bay_;
    uint32_t seed_;
    float fh_, clear_h_;
    BuildingSolveReport report_;
    std::vector<TierShell> shells_;
    std::vector<Level> levels_;
    std::size_t door_bay_ = 0;
    Scheme scheme_ = Scheme::House;
    bool has_stair_ = false, has_lift_ = false;
    Rect stair_room_, stair_rect_, landing_zone_, lift_room_, lift_rect_, lobby_;
    float stair_dir_ = -1.0f; // Side of the landing the stairs go to, along Z
    float stair_run_ = 2.5f;
    float cz0_ = 0.0f, cz1_ = 0.0f;
    uint32_t next_room_id_ = 1;
    int32_t next_apt_ = 0;
    std::vector<uint32_t> stair_ids_, lift_ids_; // Per level, 0 = none

    float rnd(uint32_t salt) const { return hash_unit_f32(seed_, b_.id, salt); }

    // ---- Shell ----------------------------------------------------------------------------------------------------

    TierShell make_shell(const BuildingTier& tier) const {
        TierShell s;
        s.tier = tier;
        s.inner = offset_polygon_xz(tier.outline, kWall);
        s.clipped = tier.parts.empty();
        if (s.clipped) {
            s.main = bounds_of(s.inner);
        } else {
            const Rect& m = tier.parts.front();
            s.main = {m.min_x + kWall, m.max_x - kWall, m.min_z + kWall, m.max_z - kWall};
            for (std::size_t i = 1; i < tier.parts.size(); ++i) {
                const Rect& w = tier.parts[i];
                s.wings.push_back({w.min_x + kWall, w.max_x - kWall, w.min_z + kWall, s.main.min_z});
            }
        }
        const auto& o = tier.outline;
        const std::size_t n = o.size();
        const bool lot = b_.shape == BuildingFootprintShape::Polygonal;
        for (std::size_t i = 0; i < n; ++i) {
            const Vec3f& a = o[i];
            const Vec3f& c = o[(i + 1) % n];
            const float ex = c.x - a.x, ez = c.z - a.z, el = std::sqrt(ex * ex + ez * ez);
            if (el < 1e-3f) continue;
            const float target = lot ? kPolygonBayM : bay_;
            const bool round = b_.shape == BuildingFootprintShape::Cylindrical;
            const int count = round ? 1 : std::max(1, static_cast<int>(std::round(el / target)));
            // Lots of a street front share their side walls with the next building.
            const bool party = lot && n == 4 && (i == 1 || i == 3);
            for (int k = 0; k < count; ++k) {
                Bay bay;
                bay.edge = i;
                const float t0 = static_cast<float>(k) / static_cast<float>(count), t1 = static_cast<float>(k + 1) / static_cast<float>(count);
                bay.a = {a.x + ex * t0, 0, a.z + ez * t0};
                bay.b = {a.x + ex * t1, 0, a.z + ez * t1};
                bay.nx = ez / el;
                bay.nz = -ex / el;
                bay.width = el / static_cast<float>(count);
                bay.solid = party || el < (lot ? 3.0f : 1.5f);
                if (k == 0) bay.miter_a = miter(o, i);
                if (k + 1 == count) bay.miter_b = miter(o, (i + 1) % n);
                s.bays.push_back(bay);
                if (bay.nz > 0.35f) { s.front_cuts.push_back(bay.a.x); s.front_cuts.push_back(bay.b.x); }
                if (bay.nz < -0.35f) { s.back_cuts.push_back(bay.a.x); s.back_cuts.push_back(bay.b.x); }
            }
        }
        return s;
    }

    // Length lost by the inner face of a wall at vertex v.
    static float miter(const std::vector<Vec3f>& o, std::size_t v) {
        const std::size_t n = o.size();
        const Vec3f& p = o[(v + n - 1) % n];
        const Vec3f& c = o[v];
        const Vec3f& q = o[(v + 1) % n];
        const float ax = c.x - p.x, az = c.z - p.z, bx = q.x - c.x, bz = q.z - c.z;
        const float turn = std::atan2(ax * bz - az * bx, ax * bx + az * bz);
        return kWall * std::tan(turn * 0.5f);
    }

    void pick_entrance() {
        const TierShell& s = shells_.front();
        // Street facade: the front-most bays facing +Z. The door is in the first one along local X.
        float best_z = -1e9f;
        for (const auto& bay : s.bays) {
            if (bay.nz > 0.9f) best_z = std::max(best_z, std::max(bay.a.z, bay.b.z));
        }
        float best_x = 1e9f;
        for (std::size_t i = 0; i < s.bays.size(); ++i) {
            const Bay& bay = s.bays[i];
            if (bay.nz > 0.9f && std::max(bay.a.z, bay.b.z) > best_z - 0.05f && !bay.solid) {
                const float x = (bay.a.x + bay.b.x) * 0.5f;
                if (x < best_x) { best_x = x; door_bay_ = i; }
            }
        }
        const Bay& d = s.bays[door_bay_];
        b_.entrance_world_pos = b_.local_to_world({(d.a.x + d.b.x) * 0.5f + d.nx * 0.4f, 0.0f, (d.a.z + d.b.z) * 0.5f + d.nz * 0.4f});
    }

    bool rect_inside(const Rect& r) const {
        for (const auto& s : shells_) {
            if (!s.clipped) {
                if (r.min_x < s.main.min_x - 1e-3f || r.max_x > s.main.max_x + 1e-3f || r.min_z < s.main.min_z - 1e-3f ||
                    r.max_z > s.main.max_z + 1e-3f) return false;
                continue;
            }
            const std::size_t n = s.inner.size();
            for (const auto& p : ring_of(r)) {
                for (std::size_t i = 0; i < n; ++i) {
                    const Vec3f& a = s.inner[i];
                    const Vec3f& c = s.inner[(i + 1) % n];
                    if ((c.x - a.x) * (p.z - a.z) - (c.z - a.z) * (p.x - a.x) < -1e-3f) return false;
                }
            }
        }
        return true;
    }

    // ---- Core -----------------------------------------------------------------------------------------------------

    void set_stair(float x0, float x1, float z_corridor, const StairFit& f) {
        const float z_far = z_corridor + stair_dir_ * f.depth;
        stair_room_ = {x0, x1, std::min(z_corridor, z_far), std::max(z_corridor, z_far)};
        const float pad = kCoreWallThicknessM * 0.5f;
        const float zs = z_corridor + stair_dir_ * f.arrival, ze = zs + stair_dir_ * (f.run + f.landing);
        const Rect& m = shells_.front().main;
        const bool on_facade = !shells_.front().clipped && x0 < m.min_x + 1e-3f;
        stair_rect_ = {on_facade ? x0 : x0 + pad, x1 - pad, std::min(zs, ze), std::max(zs, ze)};
        landing_zone_ = {x0, x1, std::min(z_corridor, zs), std::max(z_corridor, zs)};
        stair_run_ = f.run;
        has_stair_ = true;
    }

    void plan_core(bool central_corridor) {
        const Rect& m = shells_.front().main;
        const float depth = width_z(m), width = width_x(m);
        const uint32_t storeys = b_.floors + b_.basement_floors + (b_.has_attic ? 1u : 0u);
        const bool want_stair = storeys > 1;
        const float stair_w = 2.3f;
        const bool small_home = b_.zone == BuildingZone::Residential && b_.floors <= 3 && width <= 12.6f && depth <= 12.6f;
        const bool hall = b_.zone == BuildingZone::Industrial && b_.civic_kind == CivicLandmarkKind::None;
        scheme_ = (small_home || hall) && !shells_.front().clipped ? Scheme::House
                : (central_corridor && depth >= 9.2f && shells_.front().wings.empty()) ? Scheme::DoubleCorridor
                : depth >= 5.4f ? Scheme::SingleCorridor : Scheme::House;

        if (scheme_ == Scheme::House) {
            const Bay& door = shells_.front().bays[door_bay_];
            // First column: lobby towards the street, stairs, passage and bathroom behind it.
            float c0 = m.min_x + std::clamp(3.7f, 0.0f, width * 0.55f);
            float best = 0.95f;
            for (const float x : shells_.front().front_cuts) {
                if (std::abs(x - (m.min_x + 3.7f)) < best && x - m.min_x > 3.3f) { best = std::abs(x - (m.min_x + 3.7f)); c0 = x; }
            }
            c0 = std::max(c0, std::min(std::max(door.a.x, door.b.x), m.max_x - 2.4f));
            const StairFit f = fit_stair(depth - 2.4f, fh_);
            stair_dir_ = -1.0f;
            lobby_ = {m.min_x, c0, m.min_z, m.max_z};
            if (want_stair && f.ok) {
                const StairFit g = fit_stair(std::min(depth - 2.4f, 4.9f), fh_);
                const StairFit& use = g.ok ? g : f;
                set_stair(m.min_x, m.min_x + stair_w, m.min_z + use.depth, use);
            }
        } else {
            const bool twin = scheme_ == Scheme::DoubleCorridor;
            const float cw = twin ? (depth < 11.0f ? 1.4f : 1.6f) : 1.5f;
            const float mid = twin ? mid_z(m) : m.min_z + cw * 0.5f;
            cz0_ = twin ? mid - cw * 0.5f : m.min_z;
            cz1_ = mid + cw * 0.5f;
            const Bay& door = shells_.front().bays[door_bay_];
            lobby_ = {std::min(door.a.x, door.b.x), std::max(door.a.x, door.b.x), cz1_, m.max_z};
            // The street door may be in a narrow bay: the lobby is at least 2.6 m wide.
            if (!shells_.front().clipped) lobby_.min_x = m.min_x;
            if (lobby_.min_x < m.min_x + 1.2f) lobby_.min_x = m.min_x;
            lobby_.max_x = std::min(std::max(lobby_.max_x, lobby_.min_x + 2.6f), m.max_x);
            stair_dir_ = twin ? -1.0f : 1.0f;
            const float z_corr = twin ? cz0_ : cz1_;
            const float avail = twin ? cz0_ - m.min_z : m.max_z - cz1_;
            const bool want_lift = b_.floors >= 5 || (b_.zone == BuildingZone::Downtown && b_.floors >= 4);
            const StairFit f = fit_stair(avail, fh_);
            if (want_stair && f.ok) {
                const float x_from = twin ? m.min_x : lobby_.max_x;
                const bool round = b_.shape == BuildingFootprintShape::Cylindrical;
                for (int lift = want_lift ? 1 : 0; lift >= 0 && !has_stair_; --lift) {
                    const float w = stair_w + (lift ? 2.0f : 0.0f);
                    const int steps = std::max(0, static_cast<int>((m.max_x - x_from - w) / 0.1f));
                    for (int k = 0; k <= steps; ++k) {
                        float x = x_from + 0.1f * static_cast<float>(k);
                        if (round) x = mid_x(m) - w * 0.5f + (k % 2 == 0 ? 0.05f : -0.05f) * static_cast<float>(k);
                        const float zf = z_corr + stair_dir_ * f.depth;
                        Rect need{x, x + w, std::min(z_corr, zf), std::max(z_corr, zf)};
                        if (!rect_inside(need)) {
                            // The far end of the landing may touch a slanted wall; the flights may not.
                            const float zr = z_corr + stair_dir_ * (f.arrival + f.run + 0.9f);
                            need.min_z = std::min(z_corr, zr);
                            need.max_z = std::max(z_corr, zr);
                            if (!rect_inside(need)) continue;
                            StairFit g = f;
                            g.landing = 0.8f;
                            g.depth = f.arrival + f.run + 0.9f;
                            set_stair(x, x + stair_w, z_corr, g);
                        } else {
                            set_stair(x, x + stair_w, z_corr, f);
                        }
                        if (lift) {
                            const float lx = x + stair_w, zl = z_corr + stair_dir_ * 2.0f;
                            const float pad = kCoreWallThicknessM * 0.5f;
                            lift_room_ = {lx, lx + 2.0f, std::min(z_corr, zl), std::max(z_corr, zl)};
                            lift_rect_ = {lx + pad, lx + 2.0f - pad, lift_room_.min_z + pad, lift_room_.max_z - pad};
                            has_lift_ = true;
                        }
                        break;
                    }
                }
            }
        }
        if (!has_stair_) {
            b_.basement_floors = 0;
            b_.has_attic = false;
        }
        if (b_.has_attic) {
            const float x = mid_x(landing_zone_), z = mid_z(landing_zone_);
            if (roof_headroom_at(b_, x, z) < 1.9f) b_.has_attic = false;
        }
        if (has_stair_ && b_.floors + b_.basement_floors + (b_.has_attic ? 1u : 0u) < 2u) has_stair_ = has_lift_ = false;
    }

    void make_levels() {
        const uint32_t base_index = b_.floors + (b_.has_attic ? 1u : 0u);
        for (uint32_t k = b_.basement_floors; k-- > 0;) {
            levels_.push_back({base_index + k, -static_cast<float>(k + 1) * fh_, true, false, 0});
        }
        for (uint32_t f = 0; f < b_.floors; ++f) {
            std::size_t t = 0;
            for (std::size_t i = 0; i < shells_.size(); ++i) {
                if (f >= shells_[i].tier.first_floor) t = i;
            }
            levels_.push_back({f, static_cast<float>(f) * fh_, false, false, t});
        }
        if (b_.has_attic) levels_.push_back({b_.floors, static_cast<float>(b_.floors) * fh_, false, true, shells_.size() - 1});
        stair_ids_.assign(levels_.size(), 0u);
        lift_ids_.assign(levels_.size(), 0u);
    }

    // ---- Layout ---------------------------------------------------------------------------------------------------

    float clipped_area(const TierShell& s, const Rect& r) const {
        if (width_x(r) <= 0.0f || width_z(r) <= 0.0f) return 0.0f;
        if (!s.clipped) return width_x(r) * width_z(r);
        const auto poly = clip_poly_to_convex_xz(ring_of(r), s.inner);
        return poly.size() < 3 ? 0.0f : signed_area_xz(poly);
    }

    // Splits [x0, x1] in columns of about `target` metres whose limits fall between two windows whenever possible.
    std::vector<float> split_columns(float x0, float x1, const std::vector<float>& cuts, float target, float min_w) const {
        const float w = x1 - x0;
        int n = std::max(1, static_cast<int>(std::round(w / target)));
        while (n > 1 && w / static_cast<float>(n) < min_w) --n;
        std::vector<float> xs{x0};
        for (int i = 1; i < n; ++i) {
            const float want = x0 + w * static_cast<float>(i) / static_cast<float>(n);
            const float rest = static_cast<float>(n - i) * min_w;
            float best = want, best_d = 1.4f;
            for (const float c : cuts) {
                if (c - xs.back() < min_w - 1e-3f || x1 - c < rest - 1e-3f) continue;
                if (std::abs(c - want) < best_d) { best_d = std::abs(c - want); best = c; }
            }
            if (best - xs.back() < min_w * 0.8f || x1 - best < min_w * 0.8f) continue;
            xs.push_back(best);
        }
        xs.push_back(x1);
        return xs;
    }

    // Area between a corridor (at z = zc) and a facade. `dir` points away from the corridor.
    struct Strip {
        const TierShell* shell;
        float x0, x1, zc, depth, dir;
        const std::vector<float>* cuts;
        Rect rect(float u0, float u1, float v0, float v1) const {
            const float za = zc + dir * v0, zb = zc + dir * v1;
            return {u0, u1, std::min(za, zb), std::max(za, zb)};
        }
    };

    static void add(std::vector<Tile>& out, const Rect& r, RoomType type, int32_t apt = -1) {
        Tile t;
        t.r = r;
        t.type = type;
        t.apt = apt;
        out.push_back(t);
    }

    void layout_apartment(std::vector<Tile>& out, const Strip& s) {
        const int32_t apt = next_apt_++;
        const float w = s.x1 - s.x0, h = s.depth;
        if (h < 3.6f) {
            if (w < 6.5f) {
                const float bw = std::min(1.9f, w * 0.4f);
                add(out, s.rect(s.x0, s.x0 + bw, 0, h), RoomType::Bathroom, apt);
                add(out, s.rect(s.x0 + bw, s.x1, 0, h), RoomType::LivingRoom, apt);
                return;
            }
            const float x1 = s.x0 + 1.9f, x2 = x1 + 1.5f;
            add(out, s.rect(s.x0, x1, 0, h), RoomType::Bathroom, apt);
            add(out, s.rect(x1, x2, 0, h), RoomType::Hallway, apt);
            const auto xs = split_columns(x2, s.x1, *s.cuts, 4.0f, 2.6f);
            for (std::size_t i = 0; i + 1 < xs.size(); ++i) {
                add(out, s.rect(xs[i], xs[i + 1], 0, h), i == 0 ? RoomType::LivingRoom : RoomType::Bedroom, apt);
            }
            return;
        }
        const float band = std::clamp(h * 0.34f, 1.5f, 2.5f);
        auto xs = split_columns(s.x0, s.x1, *s.cuts, 3.9f, 2.6f);
        // The living room takes the end that a slanted facade cuts the most.
        const std::size_t k = xs.size() - 1;
        const float first = clipped_area(*s.shell, s.rect(xs[0], xs[1], 0, h)) / (xs[1] - xs[0]);
        const float last = clipped_area(*s.shell, s.rect(xs[k - 1], xs[k], 0, h)) / (xs[k] - xs[k - 1]);
        const bool mirror = std::abs(first - last) > 0.2f ? first < last : hash_unit_f32(seed_, static_cast<uint32_t>(xs[0] * 8.0f + 4096.0f), 41u) < 0.5f;
        auto ux = [&](float u) { return mirror ? s.x1 - u : s.x0 + u; };
        auto put = [&](float u0, float u1, float v0, float v1, RoomType type) {
            const float a = ux(u0), c = ux(u1);
            add(out, s.rect(std::min(a, c), std::max(a, c), v0, v1), type, apt);
        };
        std::vector<float> us;
        for (std::size_t i = 0; i <= k; ++i) us.push_back(mirror ? s.x1 - xs[k - i] : xs[i] - s.x0);
        if (k == 1) {
            const float bw = std::clamp(w - 1.5f, 1.2f, 2.0f);
            put(0, bw, 0, band, RoomType::Bathroom);
            put(bw, w, 0, band, RoomType::Hallway);
            put(0, w, band, h, RoomType::LivingRoom);
            return;
        }
        const float living = us[k - 1];
        const float bw = std::clamp(us[1] - 1.15f, 1.4f, 2.3f);
        float hall_end = living + 1.2f;
        const bool kitchen = w - hall_end >= 1.7f &&
                             clipped_area(*s.shell, s.rect(std::min(ux(hall_end), ux(w)), std::max(ux(hall_end), ux(w)), 0, band)) > std::max(2.9f, (w - hall_end) * band * 0.7f);
        if (!kitchen) hall_end = w;
        put(0, bw, 0, band, RoomType::Bathroom);
        put(bw, hall_end, 0, band, RoomType::Hallway);
        if (kitchen) put(hall_end, w, 0, band, RoomType::Kitchen);
        for (std::size_t i = 0; i < k; ++i) {
            const RoomType type = i + 1 == k ? RoomType::LivingRoom : (k >= 4 && i + 2 == k) ? RoomType::DiningRoom : RoomType::Bedroom;
            put(us[i], us[i + 1], band, h, type);
        }
    }

    enum class Program { Apartments, Offices, Shops, Stores, Hall, Cellar, Site };

    void layout_strip(std::vector<Tile>& out, Strip s, Program program, bool near_core) {
        if (s.shell->clipped) {
            const auto poly = clip_poly_to_convex_xz(ring_of(s.rect(s.x0, s.x1, 0, s.depth)), s.shell->inner);
            const Rect b = poly.size() >= 3 ? bounds_of(poly) : Rect{};
            const float x0 = std::max(s.x0, b.min_x), x1 = std::min(s.x1, b.max_x);
            // Slivers left over by a slanted or round wall are walled off.
            auto trim = [&](float from, float to, bool left) {
                float x = left ? from : to;
                for (int i = 0; i < 40; ++i) {
                    const float probe = left ? x + 0.8f : x - 0.8f;
                    const Rect cell = s.rect(std::min(x, probe), std::max(x, probe), 0, s.depth);
                    if (clipped_area(*s.shell, cell) > 0.8f * std::min(1.6f, s.depth * 0.5f)) break;
                    x += left ? 0.2f : -0.2f;
                }
                return x;
            };
            float a = x0, c = x1;
            if (x1 - x0 > 1.0f) {
                a = trim(x0, x1, true);
                c = trim(x0, x1, false);
            }
            if (c - a < 1.0f || clipped_area(*s.shell, s.rect(a, c, 0, s.depth)) < 2.0f) {
                add(out, s.rect(s.x0, s.x1, 0, s.depth), RoomType::Storage);
                out.back().is_void = true;
                return;
            }
            // The end tiles keep the full interval; the wall outline cuts them.
            if (a > s.x0 + 1e-3f && a - s.x0 > 0.6f) {
                add(out, s.rect(s.x0, a, 0, s.depth), RoomType::Storage);
                out.back().is_void = true;
                s.x0 = a;
            }
            if (c < s.x1 - 1e-3f && s.x1 - c > 0.6f) {
                add(out, s.rect(c, s.x1, 0, s.depth), RoomType::Storage);
                out.back().is_void = true;
                s.x1 = c;
            }
        }
        const float w = s.x1 - s.x0;
        if (w < 0.05f) return;
        if (w < 1.0f) {
            add(out, s.rect(s.x0, s.x1, 0, s.depth), RoomType::Storage);
            out.back().is_void = true;
            return;
        }
        if (program == Program::Hall || program == Program::Site) {
            add(out, s.rect(s.x0, s.x1, 0, s.depth), program == Program::Hall ? RoomType::Lobby : RoomType::Storage);
            return;
        }
        if (program == Program::Cellar) {
            const auto xs = split_columns(s.x0, s.x1, {}, 6.0f, 3.0f);
            for (std::size_t i = 0; i + 1 < xs.size(); ++i) add(out, s.rect(xs[i], xs[i + 1], 0, s.depth), RoomType::Basement);
            return;
        }
        if (w < 3.0f) {
            add(out, s.rect(s.x0, s.x1, 0, s.depth), near_core && program != Program::Apartments ? RoomType::Restroom : RoomType::Storage);
            return;
        }
        switch (program) {
            case Program::Apartments: {
                const auto xs = split_columns(s.x0, s.x1, *s.cuts, 9.5f, 5.0f);
                for (std::size_t i = 0; i + 1 < xs.size(); ++i) {
                    Strip u = s;
                    u.x0 = xs[i];
                    u.x1 = xs[i + 1];
                    // What a slanted wall leaves can be too small to live in.
                    const Rect whole = s.rect(u.x0, u.x1, 0, s.depth);
                    if (s.shell->clipped && clipped_area(*s.shell, whole) < 20.0f) add(out, whole, RoomType::Storage);
                    else layout_apartment(out, u);
                }
                break;
            }
            case Program::Offices: {
                const int32_t tenant = next_apt_++;
                float x0 = s.x0;
                if (near_core && w > 6.5f) {
                    add(out, s.rect(x0, x0 + 1.9f, 0, s.depth), RoomType::Restroom);
                    add(out, s.rect(x0 + 1.9f, x0 + 3.8f, 0, s.depth), RoomType::Restroom);
                    x0 += 3.8f;
                }
                const auto xs = split_columns(x0, s.x1, *s.cuts, 4.2f, 2.8f);
                const std::size_t n = xs.size() - 1;
                for (std::size_t i = 0; i < n; ++i) {
                    const bool meeting = n >= 2 && (i % 4 == 1);
                    add(out, s.rect(xs[i], xs[i + 1], 0, s.depth), meeting ? RoomType::MeetingRoom : RoomType::Office, tenant);
                }
                break;
            }
            case Program::Shops: {
                const auto xs = split_columns(s.x0, s.x1, *s.cuts, 8.0f, 3.8f);
                for (std::size_t i = 0; i + 1 < xs.size(); ++i) {
                    const int32_t unit = next_apt_++;
                    const float back = s.depth > 6.0f ? 2.2f : 0.0f;
                    if (back > 0.0f) add(out, s.rect(xs[i], xs[i + 1], 0, back), RoomType::Storage, unit);
                    add(out, s.rect(xs[i], xs[i + 1], back, s.depth), RoomType::Shop, unit);
                }
                break;
            }
            default: {
                float x0 = s.x0;
                if (w > 5.0f) {
                    add(out, s.rect(x0, x0 + 2.2f, 0, s.depth), RoomType::Restroom);
                    x0 += 2.2f;
                }
                const auto xs = split_columns(x0, s.x1, *s.cuts, 5.0f, 2.8f);
                for (std::size_t i = 0; i + 1 < xs.size(); ++i) {
                    add(out, s.rect(xs[i], xs[i + 1], 0, s.depth), i % 2 == 0 ? RoomType::Storage : RoomType::Office);
                }
                break;
            }
        }
    }

    Program program_of(const Level& level, bool street_side) const {
        if (level.basement) return Program::Cellar;
        if (b_.civic_kind == CivicLandmarkKind::ConstructionSite) return Program::Site;
        if (b_.civic_kind != CivicLandmarkKind::None) return Program::Hall;
        const bool ground = level.floor_index == 0;
        switch (b_.zone) {
            case BuildingZone::Downtown: return ground ? (street_side ? Program::Shops : Program::Stores) : Program::Offices;
            case BuildingZone::Commercial:
                if (ground) return street_side ? Program::Shops : Program::Stores;
                return level.floor_index == 1 || rnd(51u) < 0.3f ? Program::Offices : Program::Apartments;
            case BuildingZone::Historic:
                if (ground && rnd(52u) < 0.65f) return street_side ? Program::Shops : Program::Stores;
                return Program::Apartments;
            case BuildingZone::Industrial: return Program::Offices;
            default: return Program::Apartments;
        }
    }

    void add_core(std::vector<Tile>& out) const {
        if (has_stair_) {
            add(out, stair_room_, RoomType::Stairwell);
            out.back().has_door_zone = true;
            out.back().door_zone = landing_zone_;
        }
        if (has_lift_) add(out, lift_room_, RoomType::Elevator);
    }

    void layout_corridor_level(std::vector<Tile>& out, const Level& level) {
        const TierShell& s = shells_[level.tier];
        const Rect& m = s.main;
        const bool ground = level.floor_index == 0 && !level.basement;
        const bool twin = scheme_ == Scheme::DoubleCorridor;
        if (ground) add(out, lobby_, RoomType::Lobby);
        add(out, {m.min_x, m.max_x, cz0_, cz1_}, RoomType::Corridor);
        add_core(out);

        struct Reserved { float x0, x1; };
        auto run = [&](bool front, std::vector<Reserved> taken) {
            Strip strip{&s, m.min_x, m.max_x, front ? cz1_ : cz0_, front ? m.max_z - cz1_ : cz0_ - m.min_z, front ? 1.0f : -1.0f,
                        front ? &s.front_cuts : &s.back_cuts};
            std::sort(taken.begin(), taken.end(), [](const Reserved& a, const Reserved& b) { return a.x0 < b.x0; });
            float x = m.min_x;
            const bool has_core = has_stair_ && (front != twin);
            for (std::size_t i = 0; i <= taken.size(); ++i) {
                const float end = i < taken.size() ? taken[i].x0 : m.max_x;
                if (end - x > 0.02f) {
                    Strip part = strip;
                    part.x0 = x;
                    part.x1 = end;
                    layout_strip(out, part, program_of(level, front), has_core && x > stair_room_.min_x);
                }
                if (i < taken.size()) x = taken[i].x1;
            }
            if (has_core) {
                // Space between the core and the facade
                auto behind = [&](const Rect& core) {
                    const float used = width_z(core);
                    if (strip.depth - used < 0.02f) return;
                    Tile t;
                    t.r = strip.rect(core.min_x, core.max_x, used, strip.depth);
                    t.is_void = strip.depth - used < 1.0f || clipped_area(s, t.r) < 1.6f;
                    out.push_back(t);
                };
                behind(stair_room_);
                if (has_lift_) behind(lift_room_);
            }
        };
        std::vector<Reserved> front, back;
        if (ground) front.push_back({lobby_.min_x, lobby_.max_x});
        if (has_stair_) {
            const Reserved core{stair_room_.min_x, has_lift_ ? lift_room_.max_x : stair_room_.max_x};
            (twin ? back : front).push_back(core);
        }
        run(true, front);
        if (twin) run(false, back);
        if (level.basement) return;
        for (const auto& w : s.wings) {
            Strip strip{&s, w.min_x, w.max_x, w.max_z, width_z(w), -1.0f, &s.back_cuts};
            Program p = program_of(level, false);
            if (p == Program::Shops || p == Program::Stores) p = Program::Stores;
            if (p == Program::Apartments && strip.depth > 9.0f) {
                // Long wing: the flat takes the first part, two more bedrooms behind it.
                Strip near_part = strip;
                near_part.depth = 6.0f;
                layout_apartment(out, near_part);
                const int32_t apt = next_apt_ - 1;
                const auto xs = split_columns(strip.x0, strip.x1, s.back_cuts, 4.0f, 2.6f);
                for (std::size_t i = 0; i + 1 < xs.size(); ++i) add(out, strip.rect(xs[i], xs[i + 1], 6.0f, strip.depth), RoomType::Bedroom, apt);
            } else if (p == Program::Apartments) {
                layout_apartment(out, strip);
            } else {
                layout_strip(out, strip, p, false);
            }
        }
    }

    void layout_house_level(std::vector<Tile>& out, const Level& level) {
        const TierShell& s = shells_[level.tier];
        const Rect& m = s.main;
        const bool ground = level.floor_index == 0 && !level.basement;
        const bool works = b_.zone == BuildingZone::Industrial;
        const bool hall = b_.civic_kind != CivicLandmarkKind::None;
        const float c0 = lobby_.max_x;
        const int32_t home = level.basement || works || hall ? -1 : 0;
        next_apt_ = std::max(next_apt_, 1);
        const RoomType wet = works || hall ? RoomType::Restroom : RoomType::Bathroom;
        const RoomType space = ground ? RoomType::Lobby : RoomType::Corridor;

        float front_from = m.min_z;
        if (has_stair_) {
            add_core(out);
            const float zs = stair_room_.max_z, xs = stair_room_.max_x;
            front_from = zs;
            if (c0 - xs > 1.0f) {
                const float wet_z = level.basement ? m.min_z : m.min_z + 2.0f;
                if (!level.basement) add(out, {xs, c0, m.min_z, wet_z}, wet, home);
                add(out, {xs, c0, wet_z, zs}, RoomType::Corridor);
                out.back().open_group = 1;
            } else if (c0 - xs > 0.02f) {
                add(out, {xs, c0, m.min_z, zs}, RoomType::Storage);
                out.back().is_void = true;
            }
        } else {
            front_from = m.min_z + 2.4f;
            add(out, {m.min_x, c0, m.min_z, front_from}, wet, home);
        }
        const bool extra_room = !ground && !level.basement && !works && m.max_z - front_from > 5.4f;
        const float front_to = extra_room ? m.max_z - 3.6f : m.max_z;
        add(out, {m.min_x, c0, front_from, front_to}, space);
        out.back().open_group = 1;
        if (extra_room) add(out, {m.min_x, c0, front_to, m.max_z}, RoomType::Bedroom, home);

        const float w2 = m.max_x - c0, d = width_z(m);
        const std::vector<float>& cuts = s.front_cuts;
        if (w2 > 0.5f) {
            if (level.basement) {
                add(out, {c0, m.max_x, m.min_z, m.max_z}, RoomType::Basement);
            } else if (works || hall) {
                add(out, {c0, m.max_x, m.min_z, m.max_z}, hall ? RoomType::Lobby : ground ? RoomType::Storage : RoomType::Office);
            } else {
                // Limit between the street rooms and the garden rooms, on a bay line of the side facade
                float mz = mid_z(m), best = 1.6f;
                for (const auto& bay : s.bays) {
                    if (std::abs(bay.nx) < 0.9f) continue;
                    for (const float z : {bay.a.z, bay.b.z}) {
                        if (std::abs(z - mid_z(m)) < best && z - m.min_z > 2.8f && m.max_z - z > 2.8f) { best = std::abs(z - mid_z(m)); mz = z; }
                    }
                }
                const auto xs = split_columns(c0, m.max_x, cuts, 4.0f, 2.7f);
                const auto bx = split_columns(c0, m.max_x, s.back_cuts, 4.0f, 2.7f);
                if (ground) {
                    add(out, {c0, m.max_x, mz, m.max_z}, RoomType::LivingRoom, home);
                    for (std::size_t i = 0; i + 1 < bx.size(); ++i) {
                        const RoomType type = b_.floors == 1 ? (i == 0 && bx.size() > 2 ? RoomType::Kitchen : RoomType::Bedroom)
                                                             : (i == 0 ? RoomType::Kitchen : RoomType::DiningRoom);
                        add(out, {bx[i], bx[i + 1], m.min_z, mz}, type, home);
                    }
                } else if (xs.size() > 2 && d > 6.6f) {
                    const float hw = 0.6f;
                    add(out, {c0, m.max_x, mz - hw, mz + hw}, RoomType::Corridor);
                    out.back().open_group = 1;
                    for (std::size_t i = 0; i + 1 < xs.size(); ++i) add(out, {xs[i], xs[i + 1], mz + hw, m.max_z}, RoomType::Bedroom, home);
                    for (std::size_t i = 0; i + 1 < bx.size(); ++i) {
                        add(out, {bx[i], bx[i + 1], m.min_z, mz - hw}, i + 2 == bx.size() && b_.wealth > 0.5f ? RoomType::Office : RoomType::Bedroom, home);
                    }
                } else {
                    add(out, {c0, m.max_x, mz, m.max_z}, RoomType::Bedroom, home);
                    add(out, {c0, m.max_x, m.min_z, mz}, RoomType::Bedroom, home);
                }
            }
        }
        if (level.basement) return;
        for (const auto& w : s.wings) {
            const RoomType type = works ? RoomType::Storage : ground ? (b_.floors == 1 ? RoomType::Bedroom : RoomType::Office) : RoomType::Bedroom;
            add(out, w, type, home);
        }
    }

    // ---- Doors ----------------------------------------------------------------------------------------------------

    static bool circulation(RoomType t) { return t == RoomType::Lobby || t == RoomType::Corridor; }

    static float door_cost(const Tile& from, const Tile& to, bool unit_has_hall) {
        if (from.open_group >= 0 && from.open_group == to.open_group) return 0.0f;
        if (from.type == RoomType::Elevator) return 80.0f;
        if (from.type == RoomType::Stairwell) return circulation(to.type) ? 1.0f : to.type == RoomType::Basement ? 5.0f : 40.0f;
        const bool fa = from.apt >= 0, ta = to.apt >= 0;
        if (fa && ta && from.apt != to.apt) return 70.0f;
        if (!fa && ta) {
            if (!circulation(from.type)) return 45.0f;
            if (to.type == RoomType::Hallway) return 1.0f;
            if (from.open_group >= 0) return to.type == RoomType::LivingRoom ? 1.5f : 2.0f; // House
            if (unit_has_hall) return 35.0f;
            return to.type == RoomType::Bathroom || to.type == RoomType::Bedroom || to.type == RoomType::Kitchen ? 25.0f : 2.0f;
        }
        if (!ta) {
            if (circulation(from.type)) return circulation(to.type) ? 0.3f : (to.type == RoomType::Stairwell || to.type == RoomType::Elevator) ? 0.5f : 2.0f;
            if (to.type == RoomType::Elevator || to.type == RoomType::Stairwell) return 75.0f;
            if (from.type == RoomType::Basement) return 5.0f;
            return from.type == RoomType::Restroom ? 50.0f : fa ? 20.0f : 12.0f;
        }
        switch (from.type) {
            case RoomType::Hallway:
            case RoomType::Corridor: return to.type == RoomType::Kitchen ? 4.0f : 1.0f; // Open to the living room instead
            case RoomType::LivingRoom: return to.type == RoomType::Bathroom ? 6.0f : 3.0f;
            case RoomType::Shop: return 3.0f;
            case RoomType::DiningRoom:
            case RoomType::Office: return 5.0f;
            case RoomType::Kitchen: return 7.0f;
            case RoomType::Storage: return 9.0f;
            case RoomType::Bedroom:
            case RoomType::MeetingRoom: return 14.0f;
            default: return 30.0f;
        }
    }

    std::vector<SharedEdge> shared_edges(const std::vector<Tile>& tiles, const TierShell& s) const {
        std::vector<SharedEdge> out;
        constexpr float eps = 5e-3f;
        for (std::size_t i = 0; i < tiles.size(); ++i) {
            for (std::size_t j = i + 1; j < tiles.size(); ++j) {
                const Rect &a = tiles[i].r, &b = tiles[j].r;
                SharedEdge e;
                e.a = i;
                e.b = j;
                if (std::abs(a.max_x - b.min_x) < eps || std::abs(b.max_x - a.min_x) < eps) {
                    e.along_x = false;
                    e.c = std::abs(a.max_x - b.min_x) < eps ? a.max_x : a.min_x;
                    e.lo = std::max(a.min_z, b.min_z);
                    e.hi = std::min(a.max_z, b.max_z);
                } else if (std::abs(a.max_z - b.min_z) < eps || std::abs(b.max_z - a.min_z) < eps) {
                    e.along_x = true;
                    e.c = std::abs(a.max_z - b.min_z) < eps ? a.max_z : a.min_z;
                    e.lo = std::max(a.min_x, b.min_x);
                    e.hi = std::min(a.max_x, b.max_x);
                } else {
                    continue;
                }
                if (s.clipped) clip_interval(s.inner, e.along_x, e.c, e.lo, e.hi);
                if (e.hi - e.lo > 0.05f) out.push_back(e);
            }
        }
        return out;
    }

    static void clip_interval(const std::vector<Vec3f>& poly, bool along_x, float c, float& lo, float& hi) {
        const std::size_t n = poly.size();
        for (std::size_t i = 0; i < n && hi > lo; ++i) {
            const Vec3f& a = poly[i];
            const Vec3f& b = poly[(i + 1) % n];
            const float ex = b.x - a.x, ez = b.z - a.z;
            // ex * (z - a.z) - ez * (x - a.x) >= 0 along the line
            const float slope = along_x ? -ez : ex;
            const float base = along_x ? ex * (c - a.z) + ez * a.x : -ex * a.z - ez * (c - a.x);
            if (std::abs(slope) < 1e-6f) {
                if (base < 0.0f) hi = lo;
                continue;
            }
            const float t = -base / slope;
            if (slope > 0.0f) lo = std::max(lo, t);
            else hi = std::min(hi, t);
        }
    }

    static bool usable_interval(const SharedEdge& e, const std::vector<Tile>& tiles, const TierShell& s, float& lo, float& hi) {
        lo = e.lo + 0.1f;
        hi = e.hi - 0.1f;
        if (s.clipped) { // A slanted facade must leave room to step through the door.
            for (const float off : {-0.6f, 0.6f}) {
                float l = e.lo, h = e.hi;
                clip_interval(s.inner, e.along_x, e.c + off, l, h);
                lo = std::max(lo, l + 0.05f);
                hi = std::min(hi, h - 0.05f);
            }
        }
        for (const std::size_t k : {e.a, e.b}) {
            const Tile& t = tiles[k];
            if (!t.has_door_zone) continue;
            const Rect& z = t.door_zone;
            const float c0 = e.along_x ? z.min_z : z.min_x, c1 = e.along_x ? z.max_z : z.max_x;
            if (e.c < c0 - 0.01f || e.c > c1 + 0.01f) return false;
            lo = std::max(lo, (e.along_x ? z.min_x : z.min_z) + 0.1f);
            hi = std::min(hi, (e.along_x ? z.max_x : z.max_z) - 0.1f);
        }
        return hi - lo >= 0.65f;
    }

    // Spanning tree of the rooms grown from `root`, cheapest door first, plus the wide kitchen openings.
    std::vector<Door> plan_doors(std::vector<Tile>& tiles, const std::vector<SharedEdge>& edges, const TierShell& s, std::size_t root) const {
        std::vector<Door> doors;
        auto has_hall = [&](int32_t apt) {
            for (const auto& t : tiles) {
                if (!t.is_void && apt >= 0 && t.apt == apt && t.type == RoomType::Hallway) return true;
            }
            return false;
        };
        std::vector<uint8_t> hall(tiles.size(), 0u), linked(tiles.size(), 0u);
        for (std::size_t i = 0; i < tiles.size(); ++i) hall[i] = has_hall(tiles[i].apt) ? 1u : 0u;
        struct Usable { std::size_t e; float lo, hi; };
        std::vector<Usable> usable;
        for (std::size_t i = 0; i < edges.size(); ++i) {
            float lo = 0, hi = 0;
            if (tiles[edges[i].a].is_void || tiles[edges[i].b].is_void) continue;
            if (usable_interval(edges[i], tiles, s, lo, hi)) usable.push_back({i, lo, hi});
        }
        auto add_door = [&](std::size_t from, std::size_t to, const Usable& u) {
            const SharedEdge& e = edges[u.e];
            const Tile &f = tiles[from], &t = tiles[to];
            Door d;
            d.a = from;
            d.b = to;
            d.along_x = e.along_x;
            d.c = e.c;
            d.edge = u.e;
            const float room = u.hi - u.lo;
            if (f.open_group >= 0 && f.open_group == t.open_group) {
                d.open = true;
                d.width = e.hi - e.lo;
                d.pos = (e.lo + e.hi) * 0.5f;
                doors.push_back(d);
                return;
            }
            const bool wide_kitchen = f.apt >= 0 && f.apt == t.apt && (f.type == RoomType::Kitchen || t.type == RoomType::Kitchen) &&
                                      (f.type == RoomType::LivingRoom || t.type == RoomType::LivingRoom);
            const float want = circulation(f.type) && circulation(t.type) ? 2.4f : wide_kitchen ? 1.6f
                             : t.type == RoomType::Elevator || t.type == RoomType::Shop ? 1.1f
                             : t.type == RoomType::Hallway || t.type == RoomType::Stairwell ? 0.95f
                             : t.type == RoomType::Storage && t.r.max_x - t.r.min_x > 10.0f ? 2.0f : 0.85f;
            d.width = std::min(want, room);
            const bool corner = t.type == RoomType::Bedroom || t.type == RoomType::Office || t.type == RoomType::LivingRoom ||
                                t.type == RoomType::MeetingRoom || t.type == RoomType::Storage || t.type == RoomType::Bathroom ||
                                t.type == RoomType::Kitchen || t.type == RoomType::DiningRoom || t.type == RoomType::Restroom;
            const float at_lo = u.lo + d.width * 0.5f, at_hi = u.hi - d.width * 0.5f;
            const float target = e.along_x ? mid_x(f.r) : mid_z(f.r);
            d.pos = !corner || wide_kitchen ? (u.lo + u.hi) * 0.5f : std::abs(at_lo - target) <= std::abs(at_hi - target) ? at_lo : at_hi;
            doors.push_back(d);
        };
        linked[root] = 1u;
        for (;;) {
            float best = 1e9f;
            std::size_t pick = usable.size();
            bool from_a = true;
            for (std::size_t i = 0; i < usable.size(); ++i) {
                const SharedEdge& e = edges[usable[i].e];
                if (linked[e.a] == linked[e.b]) continue;
                const std::size_t from = linked[e.a] ? e.a : e.b, to = linked[e.a] ? e.b : e.a;
                float cost = door_cost(tiles[from], tiles[to], hall[to] != 0u);
                const float room = usable[i].hi - usable[i].lo;
                if (room < 0.85f) cost += 10.0f;
                cost -= std::min(room, 4.0f) * 0.02f;
                if (cost < best - 1e-5f) { best = cost; pick = i; from_a = from == e.a; }
            }
            if (pick == usable.size()) break;
            const SharedEdge& e = edges[usable[pick].e];
            add_door(from_a ? e.a : e.b, from_a ? e.b : e.a, usable[pick]);
            linked[e.a] = linked[e.b] = 1u;
        }
        for (const auto& u : usable) {
            const SharedEdge& e = edges[u.e];
            const Tile &a = tiles[e.a], &b = tiles[e.b];
            if (!linked[e.a] || !linked[e.b]) continue;
            bool known = false;
            for (const auto& d : doors) known = known || d.edge == u.e;
            if (known) continue;
            const bool open = a.open_group >= 0 && a.open_group == b.open_group;
            const bool kitchen = a.apt >= 0 && a.apt == b.apt &&
                                 ((a.type == RoomType::Kitchen && (b.type == RoomType::LivingRoom || b.type == RoomType::DiningRoom)) ||
                                  (b.type == RoomType::Kitchen && (a.type == RoomType::LivingRoom || a.type == RoomType::DiningRoom)));
            if (open || (kitchen && u.hi - u.lo > 0.95f)) add_door(e.a, e.b, u);
        }
        for (std::size_t i = 0; i < tiles.size(); ++i) {
            if (!linked[i] && !tiles[i].is_void) tiles[i].is_void = true;
        }
        return doors;
    }

    // ---- One level ------------------------------------------------------------------------------------------------

    void solve_level(std::size_t li) {
        const Level& level = levels_[li];
        const TierShell& s = shells_[level.tier];
        std::vector<Tile> tiles;
        std::size_t root = 0;
        if (level.attic) {
            add(tiles, s.main, RoomType::Attic);
        } else {
            if (scheme_ == Scheme::House) layout_house_level(tiles, level);
            else layout_corridor_level(tiles, level);
            const RoomType root_type = level.floor_index == 0 && !level.basement ? RoomType::Lobby : RoomType::Stairwell;
            for (std::size_t i = 0; i < tiles.size(); ++i) {
                if (tiles[i].type == root_type) { root = i; break; }
            }
        }
        const std::size_t void_before = static_cast<std::size_t>(std::count_if(tiles.begin(), tiles.end(), [](const Tile& t) { return t.is_void; }));
        const std::vector<SharedEdge> edges = shared_edges(tiles, s);
        const std::vector<Door> doors = plan_doors(tiles, edges, s, root);
        const std::size_t void_after = static_cast<std::size_t>(std::count_if(tiles.begin(), tiles.end(), [](const Tile& t) { return t.is_void; }));
        report_.dropped_rooms += static_cast<uint32_t>(void_after - void_before);

        // Facade
        std::vector<FacadeBay> bays;
        const bool ground = level.floor_index == 0 && !level.basement;
        if (!level.basement && !level.attic) {
            for (const auto& bay : s.bays) bays.push_back({bay, bay.solid ? BayType::Solid : BayType::Window, tiles.size()});
            if (ground) {
                bays[door_bay_].type = BayType::Door;
                bays[door_bay_].room = root;
                add_shop_doors(tiles, bays);
            }
            fit_windows_to_walls(tiles, edges, doors, level, bays);
            place_facade(s, level, bays);
        }
        if (!level.attic) place_partitions(tiles, edges, doors, s, level);

        // Rooms
        FloorPlan fp;
        fp.floor_index = level.floor_index;
        fp.elevation_y = b_.center.y + level.y;
        std::vector<uint32_t> ids(tiles.size(), 0u);
        for (std::size_t i = 0; i < tiles.size(); ++i) {
            if (tiles[i].is_void) continue;
            ids[i] = next_room_id_++;
            if (tiles[i].type == RoomType::Stairwell) stair_ids_[li] = ids[i];
            if (tiles[i].type == RoomType::Elevator) lift_ids_[li] = ids[i];
            if (level.attic) stair_ids_[li] = ids[i];
        }
        for (const auto& d : doors) {
            DoorSpec spec;
            spec.room_a = ids[d.a];
            spec.room_b = ids[d.b];
            spec.floor_index = level.floor_index;
            spec.local_pos = {d.along_x ? d.pos : d.c, level.y, d.along_x ? d.c : d.pos};
            spec.along_x = d.along_x;
            spec.width_m = d.width;
            spec.height_m = d.open ? clear_h_ : kDoorHeightM;
            b_.interior_doors.push_back(spec);
        }
        for (const auto& fb : bays) {
            if (fb.type != BayType::Door || fb.room >= tiles.size()) continue;
            const Bay& bay = fb.bay;
            const FacadeOpening o = facade_opening("wall_door", bay.width, fh_, b_.facade_material);
            DoorSpec spec;
            spec.room_a = spec.room_b = ids[fb.room];
            spec.floor_index = 0;
            spec.local_pos = {(bay.a.x + bay.b.x) * 0.5f - bay.nx * kWall * 0.5f, 0.0f, (bay.a.z + bay.b.z) * 0.5f - bay.nz * kWall * 0.5f};
            spec.along_x = std::abs(bay.nz) >= std::abs(bay.nx);
            spec.width_m = o.open_w;
            spec.height_m = o.open_h;
            spec.is_exterior = true;
            b_.interior_doors.push_back(spec);
        }

        std::vector<Obb> windows;
        if (!level.basement && !level.attic) {
            for (const auto& fb : bays) {
                if (fb.type == BayType::Solid) continue;
                const Bay& bay = fb.bay;
                Obb o;
                o.ux = -bay.nz;
                o.uz = bay.nx;
                o.cx = (bay.a.x + bay.b.x) * 0.5f - bay.nx * (kWall + 0.15f);
                o.cz = (bay.a.z + bay.b.z) * 0.5f - bay.nz * (kWall + 0.15f);
                o.hx = bay.width * 0.26f;
                o.hz = 0.15f;
                windows.push_back(o);
            }
        }
        for (std::size_t i = 0; i < tiles.size(); ++i) {
            if (!tiles[i].is_void) fp.rooms.push_back(make_room(tiles, i, ids, doors, bays, windows, s, level));
        }
        b_.floorplans.push_back(std::move(fp));
    }

    static void add_shop_doors(const std::vector<Tile>& tiles, std::vector<FacadeBay>& bays) {
        for (std::size_t t = 0; t < tiles.size(); ++t) {
            if (tiles[t].type != RoomType::Shop || tiles[t].is_void) continue;
            float best = 1e9f;
            std::size_t pick = bays.size();
            for (std::size_t i = 0; i < bays.size(); ++i) {
                const Bay& bay = bays[i].bay;
                if (bays[i].type != BayType::Window || bay.nz < 0.9f) continue;
                const float x0 = std::min(bay.a.x, bay.b.x), x1 = std::max(bay.a.x, bay.b.x);
                const float jamb = 0.24f * bay.width;
                if (x0 + jamb < tiles[t].r.min_x + 0.1f || x1 - jamb > tiles[t].r.max_x - 0.1f) continue;
                const float d = std::abs((x0 + x1) * 0.5f - mid_x(tiles[t].r));
                if (d < best) { best = d; pick = i; }
            }
            if (pick < bays.size()) {
                bays[pick].type = BayType::Door;
                bays[pick].room = t;
            }
        }
    }

    // Piece whose opening is the largest a facade bay may get later (ground floor windows can become arcades).
    static const char* widest_piece(const Bay& bay, BayType type, const Level& level) {
        return type == BayType::Door ? "wall_door" : (level.floor_index == 0 && bay.nz > 0.9f) ? "wall_arcade" : "wall_window";
    }

    // Position, from the middle of the bay towards a, where the wall along `e` meets the inner face of the bay.
    static bool wall_meets_bay(const SharedEdge& e, const Bay& bay, float& t) {
        const float cx = (bay.a.x + bay.b.x) * 0.5f - bay.nx * kWall, cz = (bay.a.z + bay.b.z) * 0.5f - bay.nz * kWall;
        for (const float end : {e.lo, e.hi}) {
            const float x = e.along_x ? end : e.c, z = e.along_x ? e.c : end;
            const float gap = (x - cx) * -bay.nx + (z - cz) * -bay.nz;
            t = (x - cx) * -bay.nz + (z - cz) * bay.nx;
            if (std::abs(gap) < 0.08f && std::abs(t) < bay.width * 0.5f) return true;
        }
        return false;
    }

    // Cuts the bays at the walls that end in a window, so that every wall meets the facade between two windows.
    // Stairwells, lift shafts and slivers get a plain wall.
    void fit_windows_to_walls(const std::vector<Tile>& tiles, const std::vector<SharedEdge>& edges, const std::vector<Door>& doors, const Level& level,
                              std::vector<FacadeBay>& bays) {
        std::vector<uint8_t> open(edges.size(), 0u);
        for (const auto& d : doors) {
            if (d.open) open[d.edge] = 1u;
        }
        auto hits = [&](const Bay& bay, BayType type) {
            const FacadeOpening o = facade_opening(widest_piece(bay, type, level), bay.width, fh_, b_.facade_material);
            std::vector<float> at;
            for (std::size_t i = 0; i < edges.size(); ++i) {
                float t = 0.0f;
                if (!open[i] && wall_meets_bay(edges[i], bay, t) && std::abs(t) < o.open_w * 0.5f + kCoreWallThicknessM * 0.5f + 0.02f) at.push_back(t);
            }
            std::sort(at.begin(), at.end());
            return at;
        };
        auto closed_space = [&](const Bay& bay) {
            const float x = (bay.a.x + bay.b.x) * 0.5f - bay.nx * (kWall + 0.3f), z = (bay.a.z + bay.b.z) * 0.5f - bay.nz * (kWall + 0.3f);
            for (const auto& t : tiles) {
                if (x < t.r.min_x || x > t.r.max_x || z < t.r.min_z || z > t.r.max_z) continue;
                return t.is_void || t.type == RoomType::Stairwell || t.type == RoomType::Elevator;
            }
            return false;
        };
        std::vector<FacadeBay> out;
        for (const auto& fb : bays) {
            if (fb.type != BayType::Window) {
                if (fb.type == BayType::Door) report_.window_conflicts += static_cast<uint32_t>(hits(fb.bay, fb.type).size());
                out.push_back(fb);
                continue;
            }
            // From a (t = width / 2) to b (t = -width / 2)
            const float half = fb.bay.width * 0.5f;
            std::vector<float> cuts{half};
            const std::vector<float> walls = hits(fb.bay, fb.type);
            for (auto it = walls.rbegin(); it != walls.rend(); ++it) {
                if (cuts.back() - *it > 0.3f && *it + half > 0.3f) cuts.push_back(*it);
            }
            cuts.push_back(-half);
            for (std::size_t k = 0; k + 1 < cuts.size(); ++k) {
                FacadeBay part = fb;
                const Vec3f d = fb.bay.b - fb.bay.a;
                part.bay.a = fb.bay.a + d * ((half - cuts[k]) / fb.bay.width);
                part.bay.b = fb.bay.a + d * ((half - cuts[k + 1]) / fb.bay.width);
                part.bay.width = cuts[k] - cuts[k + 1];
                if (k > 0) part.bay.miter_a = 0.0f;
                if (k + 2 < cuts.size()) part.bay.miter_b = 0.0f;
                if (part.bay.width < 1.1f || closed_space(part.bay) || !hits(part.bay, part.type).empty()) part.type = BayType::Solid;
                out.push_back(part);
            }
        }
        bays = std::move(out);
    }

    void place_facade(const TierShell& s, const Level& level, const std::vector<FacadeBay>& bays) {
        Rect bounds = bounds_of(s.tier.outline);
        for (const auto& fb : bays) {
            const Bay& bay = fb.bay;
            const char* piece = fb.type == BayType::Solid ? "wall_solid" : fb.type == BayType::Door ? "wall_door" : "wall_window";
            const float cx = (bay.a.x + bay.b.x) * 0.5f, cz = (bay.a.z + bay.b.z) * 0.5f;
            ModularPlacement pl{piece, b_.local_to_world({cx - bay.nx * kWall * 0.5f, level.y, cz - bay.nz * kWall * 0.5f}),
                                b_.yaw_rad + yaw_facing(bay.nx, bay.nz), {bay.width, fh_, kWall}, b_.id, level.floor_index, false, 0.0f, 0.0f};
            // Local +X of the module runs against the outline.
            pl.miter_start_m = bay.miter_b;
            pl.miter_end_m = bay.miter_a;
            b_.placements.push_back(pl);
            if (fb.type == BayType::Solid) continue;
            const FacadeOpening o = facade_opening(piece, bay.width, fh_, b_.facade_material);
            const bool on_x = std::abs(bay.nz) >= std::abs(bay.nx);
            OpeningSpec op;
            op.wall_side = static_cast<uint8_t>(on_x ? (bay.nz > 0.0f ? 0 : 2) : (bay.nx > 0.0f ? 1 : 3));
            op.offset_m = on_x ? cx - bounds.min_x : cz - bounds.min_z;
            op.width_m = o.open_w;
            op.height_m = o.open_h;
            op.floor_index = level.floor_index;
            op.is_door = fb.type == BayType::Door;
            b_.exterior_openings.push_back(op);
        }
    }

    void place_partitions(const std::vector<Tile>& tiles, const std::vector<SharedEdge>& edges, const std::vector<Door>& doors,
                          const TierShell& s, const Level& level) {
        auto is_core = [&](const SharedEdge& e) {
            for (const std::size_t k : {e.a, e.b}) {
                if (tiles[k].type == RoomType::Stairwell || tiles[k].type == RoomType::Elevator) return true;
            }
            return false;
        };
        std::vector<uint8_t> open(edges.size(), 0u);
        for (const auto& d : doors) {
            if (d.open) open[d.edge] = 1u;
        }
        auto touches_x_wall = [&](float x, float z) {
            for (std::size_t i = 0; i < edges.size(); ++i) {
                const SharedEdge& e = edges[i];
                if (e.along_x && !open[i] && std::abs(e.c - z) < 0.01f && x > e.lo - 0.02f && x < e.hi + 0.02f) return is_core(e) ? 2 : 1;
            }
            return 0;
        };
        auto on_facade = [&](float x, float z) {
            for (const auto& bay : s.bays) {
                const float gap = (x - bay.a.x) * -bay.nx + (z - bay.a.z) * -bay.nz;
                const float t = (x - bay.a.x) * -bay.nz + (z - bay.a.z) * bay.nx;
                if (std::abs(gap - kWall) < 0.05f && t < 0.35f && t > -bay.width - 0.35f) return true;
            }
            return false;
        };
        auto emit = [&](const char* piece, bool along_x, float c, float lo, float hi, float th) {
            if (hi - lo < 0.02f) return;
            const float mid = (lo + hi) * 0.5f;
            b_.placements.push_back({piece, b_.local_to_world({along_x ? mid : c, level.y, along_x ? c : mid}),
                                     b_.yaw_rad + (along_x ? 0.0f : kPi * 0.5f), {hi - lo, clear_h_, th}, b_.id, level.floor_index, true, 0.0f, 0.0f});
        };
        for (std::size_t i = 0; i < edges.size(); ++i) {
            if (open[i]) continue;
            const SharedEdge& e = edges[i];
            const bool core = is_core(e);
            const float th = core ? kCoreWallThicknessM : kPartitionThicknessM;
            float ends[2] = {e.lo, e.hi};
            for (int k = 0; k < 2; ++k) {
                const float out = k == 0 ? -1.0f : 1.0f;
                const float x = e.along_x ? ends[k] : e.c, z = e.along_x ? e.c : ends[k];
                if (on_facade(x, z)) {
                    if (s.clipped) ends[k] += out * 0.35f; // The outline of the walls cuts it
                    continue;
                }
                if (!e.along_x) {
                    const int crossing = touches_x_wall(x, z);
                    if (crossing) ends[k] -= out * (crossing == 2 ? kCoreWallThicknessM : kPartitionThicknessM) * 0.5f;
                    continue;
                }
                bool continues = false;
                for (std::size_t j = 0; j < edges.size() && !continues; ++j) {
                    if (j == i || open[j] || !edges[j].along_x || std::abs(edges[j].c - e.c) > 0.01f) continue;
                    continues = std::abs((k == 0 ? edges[j].hi : edges[j].lo) - ends[k]) < 0.02f;
                }
                if (!continues) ends[k] += out * kPartitionThicknessM * 0.5f;
            }
            float from = ends[0];
            std::vector<const Door*> cut;
            for (const auto& d : doors) {
                if (d.edge == i) cut.push_back(&d);
            }
            std::sort(cut.begin(), cut.end(), [](const Door* a, const Door* b) { return a->pos < b->pos; });
            const char* piece = core ? "core_wall" : "interior_partition";
            for (const Door* d : cut) {
                emit(piece, e.along_x, e.c, from, d->pos - d->width * 0.5f, th);
                emit("partition_door", e.along_x, e.c, d->pos - d->width * 0.5f, d->pos + d->width * 0.5f, th);
                from = d->pos + d->width * 0.5f;
            }
            emit(piece, e.along_x, e.c, from, ends[1], th);
        }
        if (level.basement) {
            // Earth side of the cellar under the rear wings
            for (std::size_t i = 1; i < s.tier.parts.size(); ++i) {
                const Rect& w = s.tier.parts[i];
                const float x0 = std::max(w.min_x, s.main.min_x), x1 = std::min(w.max_x, s.main.max_x);
                emit("core_wall", true, s.main.min_z - kWall * 0.5f, x0, x1, kWall);
            }
        }
    }

    RoomSpec make_room(const std::vector<Tile>& tiles, std::size_t i, const std::vector<uint32_t>& ids, const std::vector<Door>& doors,
                       const std::vector<FacadeBay>& bays, const std::vector<Obb>& windows,
                       const TierShell& s, const Level& level) {
        const Tile& t = tiles[i];
        RoomSpec room;
        room.id = ids[i];
        room.floor_index = level.floor_index;
        room.type = t.type;
        room.height_m = level.attic ? std::max(1.9f, roof_headroom_at(b_, mid_x(landing_zone_), mid_z(landing_zone_))) : clear_h_;
        room.apartment_id = t.apt;
        std::vector<Vec3f> shape = ring_of(t.r);
        if (s.clipped) {
            shape = clip_poly_to_convex_xz(shape, s.inner);
            room.polygon.reserve(shape.size());
            for (const auto& p : shape) {
                Vec3f w = b_.local_to_world(p);
                w.y = b_.center.y + level.y;
                room.polygon.push_back(w);
            }
        }
        const Rect r = bounds_of(shape);
        room.min_x = r.min_x;
        room.max_x = r.max_x;
        room.min_z = r.min_z;
        room.max_z = r.max_z;
        set_finishes(room, b_);

        // Free area: away from the partitions, which are centred on the limits of the tiles
        const Rect inner{t.r.min_x + 0.12f, t.r.max_x - 0.12f, t.r.min_z + 0.12f, t.r.max_z - 0.12f};
        std::vector<Vec3f> free = width_x(inner) > 0.2f && width_z(inner) > 0.2f ? ring_of(inner) : std::vector<Vec3f>{};
        if (s.clipped && !free.empty()) free = clip_poly_to_convex_xz(free, offset_polygon_xz(s.inner, 0.03f));

        struct Opening { float x, z, nx, nz, w; };
        std::vector<Opening> openings;
        for (const auto& d : doors) {
            if (d.a != i && d.b != i) continue;
            room.connected_rooms.push_back(ids[d.a == i ? d.b : d.a]);
            const float x = d.along_x ? d.pos : d.c, z = d.along_x ? d.c : d.pos;
            openings.push_back({x, z, d.along_x ? 0.0f : (t.r.max_x > d.c + 0.05f ? 1.0f : -1.0f),
                                d.along_x ? (t.r.max_z > d.c + 0.05f ? 1.0f : -1.0f) : 0.0f, d.width});
        }
        for (const auto& fb : bays) {
            if (fb.type != BayType::Door || fb.room != i) continue;
            const Bay& bay = fb.bay;
            openings.push_back({(bay.a.x + bay.b.x) * 0.5f - bay.nx * kWall, (bay.a.z + bay.b.z) * 0.5f - bay.nz * kWall, -bay.nx, -bay.nz,
                                bay.width * 0.52f});
        }

        Vec3f centre{0, 0, 0};
        const auto& mass = free.size() >= 3 ? free : shape;
        {
            double area = 0.0, cx = 0.0, cz = 0.0;
            for (std::size_t k = 1; k + 1 < mass.size(); ++k) {
                const Vec3f &a = mass[0], &b = mass[k], &c = mass[k + 1];
                const double w = static_cast<double>(b.x - a.x) * (c.z - a.z) - static_cast<double>(b.z - a.z) * (c.x - a.x);
                area += w;
                cx += w * (a.x + b.x + c.x) / 3.0;
                cz += w * (a.z + b.z + c.z) / 3.0;
            }
            if (area > 1e-6) centre = {static_cast<float>(cx / area), 0.0f, static_cast<float>(cz / area)};
            else centre = {mid_x(r), 0.0f, mid_z(r)};
        }
        std::vector<Obb> blocked;
        float door_depth = 1.0f; // Kept free in front of every door
        if (t.type == RoomType::Stairwell || level.attic) {
            centre = {mid_x(landing_zone_), 0.0f, mid_z(landing_zone_)};
            Obb o;
            o.cx = mid_x(stair_rect_);
            o.cz = mid_z(stair_rect_);
            o.hx = width_x(stair_rect_) * 0.5f + 0.2f;
            o.hz = width_z(stair_rect_) * 0.5f + 0.2f;
            blocked.push_back(o);
        } else if (openings.size() == 1 || (t.type == RoomType::Kitchen && !openings.empty())) {
            // A room with one door is free beyond the first step inside, a kitchen beyond its widest opening. In a
            // shallow one the spot leaves the depth of a worktop along the opposite wall.
            const Opening& o = *std::max_element(openings.begin(), openings.end(), [](const Opening& a, const Opening& b) { return a.w < b.w; });
            const float room_depth = (o.nx != 0.0f && std::abs(o.nx) > std::abs(o.nz) ? width_x(t.r) : width_z(t.r)) - 0.12f;
            const float reach = std::clamp(room_depth - 1.04f, 0.42f, 1.15f);
            door_depth = std::min(1.0f, reach + 0.36f);
            const Vec3f p{o.x + o.nx * reach, 0.0f, o.z + o.nz * reach};
            if (free.size() >= 3 && point_in_poly_xz(p.x, p.z, free)) centre = p;
        }
        room.nav_point = centre;
        for (const auto& o : openings) {
            Obb keep;
            keep.ux = -o.nz;
            keep.uz = o.nx;
            keep.cx = o.x + o.nx * door_depth * 0.5f;
            keep.cz = o.z + o.nz * door_depth * 0.5f;
            keep.hx = o.w * 0.5f + 0.05f;
            keep.hz = door_depth * 0.5f;
            blocked.push_back(keep);
            const float step = std::min(0.5f, door_depth * 0.5f);
            blocked.push_back(strip_between(o.x + o.nx * step, o.z + o.nz * step, centre.x, centre.z, 0.7f));
        }
        blocked.push_back(strip_between(centre.x - 0.3f, centre.z, centre.x + 0.3f, centre.z, 0.7f));

        bool kitchen = t.apt < 0, bedroom = t.apt < 0;
        for (const auto& other : tiles) {
            if (other.is_void || other.apt != t.apt) continue;
            kitchen = kitchen || other.type == RoomType::Kitchen;
            bedroom = bedroom || other.type == RoomType::Bedroom;
        }
        if (scheme_ == Scheme::House && b_.floors > 1) bedroom = true;
        RoomFurnisher f(room, std::move(free), std::move(blocked), windows, seed_ + level.floor_index * 131u);
        if (b_.civic_kind != CivicLandmarkKind::ConstructionSite && t.type != RoomType::Elevator) {
            if (!level.attic) f.ceiling_lights(clear_h_);
            furnish_room(f, b_, t.type, kitchen, bedroom);
        }
        return room;
    }

    // ---- Vertical links and slabs ---------------------------------------------------------------------------------

    RoomSpec* find_room(std::size_t level, uint32_t id) {
        for (auto& r : b_.floorplans[level].rooms) {
            if (r.id == id) return &r;
        }
        return nullptr;
    }

    void connect_levels() {
        auto link = [&](std::size_t lower, uint32_t a, uint32_t b) {
            RoomSpec* ra = find_room(lower, a);
            RoomSpec* rb = find_room(lower + 1, b);
            if (!ra || !rb) return;
            ra->connected_rooms.push_back(b);
            rb->connected_rooms.push_back(a);
        };
        for (std::size_t i = 0; i + 1 < levels_.size(); ++i) {
            if (stair_ids_[i] && stair_ids_[i + 1]) {
                link(i, stair_ids_[i], stair_ids_[i + 1]);
                b_.vertical_cores.push_back({levels_[i].floor_index, false, stair_rect_.min_x, stair_rect_.max_x, stair_rect_.min_z,
                                             stair_rect_.max_z, 2u * stair_steps_for_rise(fh_ * 0.5f)});
            }
            if (lift_ids_[i] && lift_ids_[i + 1]) {
                link(i, lift_ids_[i], lift_ids_[i + 1]);
                b_.vertical_cores.push_back({levels_[i].floor_index, true, lift_rect_.min_x, lift_rect_.max_x, lift_rect_.min_z,
                                             lift_rect_.max_z, 0u});
            }
        }
        // Lowest level first is convenient to solve; readers expect the ground floor first.
        std::stable_sort(b_.floorplans.begin(), b_.floorplans.end(), [](const FloorPlan& a, const FloorPlan& b) { return a.floor_index < b.floor_index; });
    }

    // Union of rectangles minus holes, as disjoint rectangles.
    static std::vector<Rect> decompose(const std::vector<Rect>& parts, const std::vector<Rect>& holes) {
        std::vector<float> xs, zs;
        for (const auto* list : {&parts, &holes}) {
            for (const auto& r : *list) {
                xs.push_back(r.min_x); xs.push_back(r.max_x);
                zs.push_back(r.min_z); zs.push_back(r.max_z);
            }
        }
        auto tidy = [](std::vector<float>& v) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end(), [](float a, float b) { return std::abs(a - b) < 1e-3f; }), v.end());
        };
        tidy(xs);
        tidy(zs);
        auto within = [](const std::vector<Rect>& list, float x, float z) {
            for (const auto& r : list) {
                if (x > r.min_x && x < r.max_x && z > r.min_z && z < r.max_z) return true;
            }
            return false;
        };
        std::vector<Rect> done, running;
        for (std::size_t j = 0; j + 1 < zs.size(); ++j) {
            const float z = (zs[j] + zs[j + 1]) * 0.5f;
            std::vector<Rect> row;
            for (std::size_t i = 0; i + 1 < xs.size(); ++i) {
                const float x = (xs[i] + xs[i + 1]) * 0.5f;
                if (!within(parts, x, z) || within(holes, x, z)) continue;
                if (!row.empty() && std::abs(row.back().max_x - xs[i]) < 1e-3f) row.back().max_x = xs[i + 1];
                else row.push_back({xs[i], xs[i + 1], zs[j], zs[j + 1]});
            }
            std::vector<Rect> next;
            for (auto& r : row) {
                for (auto it = running.begin(); it != running.end(); ++it) {
                    if (std::abs(it->min_x - r.min_x) < 1e-3f && std::abs(it->max_x - r.max_x) < 1e-3f) {
                        r.min_z = it->min_z;
                        running.erase(it);
                        break;
                    }
                }
                next.push_back(r);
            }
            done.insert(done.end(), running.begin(), running.end());
            running = std::move(next);
        }
        done.insert(done.end(), running.begin(), running.end());
        return done;
    }

    void place_slabs() {
        const std::size_t n = levels_.size();
        const std::size_t count = n + (b_.has_attic ? 0u : 1u); // Plus the flat top slab
        for (std::size_t i = 0; i < count; ++i) {
            const bool top = i == n;
            const float y = top ? static_cast<float>(b_.floors) * fh_ : levels_[i].y;
            const uint32_t index = top ? b_.floors : levels_[i].floor_index;
            const bool basement = !top && levels_[i].basement;
            // A slab rests on the walls of the storey below and covers all of it (terraces included).
            const TierShell& s = shells_[i == 0 || basement || levels_[i - 1].basement ? 0 : levels_[i - 1].tier];
            std::vector<Rect> parts{s.main}, holes;
            if (!basement) parts.insert(parts.end(), s.wings.begin(), s.wings.end());
            if (i > 0 && has_stair_ && !top) holes.push_back(stair_rect_);
            if (i > 0 && has_lift_ && !top && !levels_[i].attic) holes.push_back(lift_rect_);
            for (const auto& r : decompose(parts, holes)) {
                b_.placements.push_back({"floor_slab", b_.local_to_world({mid_x(r), y - kSlabThicknessM, mid_z(r)}), b_.yaw_rad,
                                         {width_x(r), kSlabThicknessM, width_z(r)}, b_.id, index, false, 0.0f, 0.0f});
            }
        }
    }

    void place_stairs() {
        if (!has_stair_) return;
        const float lane = width_x(stair_rect_) * 0.5f, rise = fh_ * 0.5f;
        const float z0 = stair_dir_ < 0.0f ? stair_rect_.max_z : stair_rect_.min_z;
        const float z_mid = z0 + stair_dir_ * stair_run_ * 0.5f;
        const float land_a = z0 + stair_dir_ * stair_run_, land_b = stair_dir_ < 0.0f ? stair_rect_.min_z : stair_rect_.max_z;
        const float away = b_.yaw_rad + yaw_facing(0.0f, stair_dir_), back = b_.yaw_rad + yaw_facing(0.0f, -stair_dir_);
        for (std::size_t i = 0; i + 1 < levels_.size(); ++i) {
            const float y = levels_[i].y;
            const uint32_t f = levels_[i].floor_index;
            b_.placements.push_back({"stair_flight", b_.local_to_world({stair_rect_.min_x + lane * 0.5f, y, z_mid}), away,
                                     {lane, rise, stair_run_}, b_.id, f, true, 0.0f, 0.0f});
            b_.placements.push_back({"stair_landing", b_.local_to_world({mid_x(stair_rect_), y + rise - kLandingThicknessM, (land_a + land_b) * 0.5f}),
                                     b_.yaw_rad, {lane * 2.0f, kLandingThicknessM, std::abs(land_b - land_a)}, b_.id, f, true, 0.0f, 0.0f});
            b_.placements.push_back({"stair_flight", b_.local_to_world({stair_rect_.max_x - lane * 0.5f, y + rise, z_mid}), back,
                                     {lane, rise, stair_run_}, b_.id, f, true, 0.0f, 0.0f});
        }
    }
};

} // namespace

float facade_bay_width(float grid_unit) { return grid_unit > 5.5f ? grid_unit * 0.5f : grid_unit; }

void prepare_building_shell(BuildingSpec& b, float grid_unit) {
    b.tiers.clear();
    b.floors = std::max(1u, b.floors);
    if (b.shape == BuildingFootprintShape::Polygonal && b.footprint_polygon.size() >= 3) {
        b.tiers = building_tiers(b);
        return;
    }
    if (b.shape == BuildingFootprintShape::Polygonal) b.shape = BuildingFootprintShape::Rectangular;
    b.footprint_polygon.clear();
    const int nx = std::max(2, static_cast<int>(std::round(b.width_m / grid_unit)));
    const int nz = std::max(2, static_cast<int>(std::round(b.depth_m / grid_unit)));
    b.width_m = static_cast<float>(nx) * grid_unit;
    b.depth_m = static_cast<float>(nz) * grid_unit;
    const float hw = b.width_m * 0.5f, hd = b.depth_m * 0.5f;

    BuildingTier full;
    full.floor_count = b.floors;
    full.parts = {{-hw, hw, -hd, hd}};
    full.outline = ring_of(full.parts[0]);

    // Street wing about 8 m deep, rear wings about 4 to 8 m wide
    const int bar = std::max(1, static_cast<int>(std::ceil(7.0f / grid_unit)));
    const int wing = std::max(1, static_cast<int>(std::round((b.width_m >= 15.0f ? 7.0f : 3.6f) / grid_unit)));
    const bool l_shape = b.shape == BuildingFootprintShape::LShape, u_shape = b.shape == BuildingFootprintShape::UShapeCourtyard;
    if ((l_shape && nz > bar && nx > wing) || (u_shape && nz > bar && nx > 2 * wing)) {
        const float zb = hd - static_cast<float>(bar) * grid_unit, ww = static_cast<float>(wing) * grid_unit;
        BuildingTier low = full;
        low.parts = {{-hw, hw, zb, hd}};
        if (u_shape) {
            low.parts.push_back({-hw, -hw + ww, -hd, zb});
            low.parts.push_back({hw - ww, hw, -hd, zb});
            low.outline = {{-hw, 0, -hd}, {-hw + ww, 0, -hd}, {-hw + ww, 0, zb}, {hw - ww, 0, zb},
                           {hw - ww, 0, -hd}, {hw, 0, -hd}, {hw, 0, hd}, {-hw, 0, hd}};
        } else {
            low.parts.push_back({hw - ww, hw, -hd, zb});
            low.outline = {{-hw, 0, zb}, {hw - ww, 0, zb}, {hw - ww, 0, -hd}, {hw, 0, -hd}, {hw, 0, hd}, {-hw, 0, hd}};
        }
        const uint32_t wing_floors = static_cast<uint32_t>(std::round(static_cast<float>(b.floors) * (u_shape ? 0.88f : 0.72f)));
        if (b.roof_style == RoofStyle::FlatParapet && wing_floors >= 1 && wing_floors < b.floors) {
            low.floor_count = wing_floors;
            BuildingTier high;
            high.first_floor = wing_floors;
            high.floor_count = b.floors - wing_floors;
            high.parts = {{-hw, hw, zb, hd}};
            high.outline = ring_of(high.parts[0]);
            b.tiers = {std::move(low), std::move(high)};
        } else {
            b.tiers = {std::move(low)};
        }
        return;
    }
    if (l_shape || u_shape) b.shape = BuildingFootprintShape::Rectangular;

    if (b.shape == BuildingFootprintShape::Cylindrical) {
        const float r = std::min(hw, hd);
        full.parts.clear();
        full.outline.clear();
        constexpr int kSides = 16;
        for (int i = 0; i < kSides; ++i) { // Edge 0 faces the street
            const float a = kPi * 0.5f + (static_cast<float>(i) - 0.5f) * 2.0f * kPi / static_cast<float>(kSides);
            full.outline.push_back({std::cos(a) * r, 0, std::sin(a) * r});
        }
        for (const auto& p : full.outline) {
            Vec3f w = b.local_to_world(p);
            w.y = b.center.y;
            b.footprint_polygon.push_back(w);
        }
        b.tiers = {std::move(full)};
        return;
    }
    const float side = std::min(1.8f, b.width_m * 0.12f);
    if (b.shape == BuildingFootprintShape::SteppedTower && b.setback_floors > 0 && b.floors > b.setback_floors + 1 &&
        b.width_m - 2.0f * side >= 9.0f && b.depth_m - 2.0f >= 9.8f) {
        full.floor_count = b.floors - b.setback_floors;
        BuildingTier high;
        high.first_floor = full.floor_count;
        high.floor_count = b.setback_floors;
        high.parts = {{-hw + side, hw - side, -hd, hd - 2.0f}};
        high.outline = ring_of(high.parts[0]);
        b.tiers = {std::move(full), std::move(high)};
        return;
    }
    b.tiers = {std::move(full)};
}

Vec3f street_door_position(const BuildingSpec& b, float grid_unit) {
    BuildingSpec copy = b;
    BuildingSolver(copy, grid_unit, 0u).find_entrance();
    return copy.entrance_world_pos;
}

BuildingSolveReport solve_building(BuildingSpec& b, float grid_unit, uint32_t seed) {
    prepare_building_shell(b, grid_unit);
    {
        BuildingSolver solver(b, grid_unit, seed);
        const BuildingSolveReport report = solver.run();
        if (solver.can_climb()) return report;
    }
    b.floors = 1u;
    prepare_building_shell(b, grid_unit);
    return BuildingSolver(b, grid_unit, seed).run();
}

void dress_building(BuildingSpec& b) {
    auto& pls = b.placements;
    pls.erase(std::remove_if(pls.begin(), pls.end(), [](const ModularPlacement& p) {
                  return p.piece_id == "balcony_slab" || p.piece_id == "pilaster" || p.piece_id == "corner_turret" || p.piece_id.rfind("roof_", 0) == 0;
              }), pls.end());
    if (b.tiers.empty()) return;
    const float fh = b.floor_height_m;
    const float c = std::cos(b.yaw_rad), s = std::sin(b.yaw_rad);
    auto local_of = [&](const Vec3f& w) {
        const float dx = w.x - b.center.x, dz = w.z - b.center.z;
        return Vec3f{dx * c + dz * s, w.y - b.center.y, -dx * s + dz * c};
    };
    auto facing = [&](const ModularPlacement& p) { return std::cos(p.yaw_rad - b.yaw_rad); };

    struct Front { float x0 = 1e9f, x1 = -1e9f, z = -1e9f; };
    std::vector<Front> fronts(b.floors);
    std::vector<ModularPlacement> extra;
    const std::size_t walls = pls.size();
    for (std::size_t i = 0; i < walls; ++i) {
        ModularPlacement& p = pls[i];
        if (p.piece_id.rfind("wall_", 0) != 0 || p.floor_index >= b.floors || facing(p) < 0.9f) continue;
        const Vec3f l = local_of(p.world_pos);
        Front& f = fronts[p.floor_index];
        f.x0 = std::min(f.x0, l.x - p.scale.x * 0.5f);
        f.x1 = std::max(f.x1, l.x + p.scale.x * 0.5f);
        f.z = std::max(f.z, l.z + p.scale.z * 0.5f);
        if (p.floor_index == 0) {
            if (b.has_ground_arcades && p.piece_id == "wall_window") p.piece_id = "wall_arcade";
            if (!b.has_ground_arcades && p.piece_id == "wall_arcade") p.piece_id = "wall_window";
        }
    }
    if (b.has_ground_arcades && fronts[0].x1 > fronts[0].x0) {
        const float pw = 0.36f, pd = 0.24f;
        const Front& f = fronts[0];
        std::vector<float> xs{f.x0 + pw * 0.5f, f.x1 - pw * 0.5f};
        for (std::size_t i = 0; i < walls; ++i) {
            const ModularPlacement& p = pls[i];
            if (p.floor_index != 0 || p.piece_id.rfind("wall_", 0) != 0 || facing(p) < 0.9f) continue;
            const float x = local_of(p.world_pos).x + p.scale.x * 0.5f;
            if (x < f.x1 - 0.5f && x > f.x0 + 0.5f) xs.push_back(x);
        }
        for (const float x : xs) {
            extra.push_back({"pilaster", b.local_to_world({x, 0.0f, f.z + pd * 0.5f}), b.yaw_rad, {pw, fh, pd}, b.id, 0u, false, 0.0f, 0.0f});
        }
    }
    if (b.has_balconies) {
        for (uint32_t f = 1; f + 1 < b.floors; ++f) {
            const Front& r = fronts[f];
            if (r.x1 - r.x0 < 2.0f) continue;
            extra.push_back({"balcony_slab", b.local_to_world({(r.x0 + r.x1) * 0.5f, static_cast<float>(f) * fh - 0.15f, r.z + 0.55f}), b.yaw_rad,
                             {(r.x1 - r.x0) * 0.72f, 1.15f, 1.1f}, b.id, f, false, 0.0f, 0.0f});
        }
    }
    const BuildingTier& top = b.tiers.back();
    const Rect tb = bounds_of(top.outline);
    const float ty = static_cast<float>(b.floors) * fh;
    const uint32_t top_floor = b.floors - 1u;
    const float short_side = std::min(width_x(tb), width_z(tb));
    const char* piece = "roof_slab";
    float rh = 0.9f;
    switch (b.roof_style) {
        case RoofStyle::Gable:
        case RoofStyle::Hip: piece = "roof_pitched"; rh = top.parts.empty() ? 2.6f : short_side * 0.35f + 0.27f; break;
        case RoofStyle::Mansard: piece = "roof_mansard"; rh = 3.2f; break;
        case RoofStyle::Sawtooth: piece = "roof_sawtooth"; rh = 2.2f; break;
        case RoofStyle::DomeCrown: piece = "roof_dome"; rh = short_side * 0.27f; break;
        default: break;
    }
    extra.push_back({piece, b.local_to_world({mid_x(tb), ty, mid_z(tb)}), b.yaw_rad, {width_x(tb), rh, width_z(tb)}, b.id, top_floor, false, 0.0f, 0.0f});
    if (b.has_dormers && b.roof_style == RoofStyle::Mansard) {
        for (std::size_t i = 0; i < walls; ++i) {
            const ModularPlacement& p = pls[i];
            if (p.floor_index != top_floor || p.piece_id != "wall_window" || std::abs(facing(p)) < 0.9f || p.scale.x < 2.6f) continue;
            const float out = kWall * 0.5f, pc = std::cos(p.yaw_rad), ps = std::sin(p.yaw_rad);
            extra.push_back({"roof_dormer", {p.world_pos.x - ps * out, b.center.y + ty, p.world_pos.z + pc * out}, p.yaw_rad, {1.3f, 1.6f, 1.2f},
                             b.id, top_floor, false, 0.0f, 0.0f});
        }
    }
    const auto& base = b.tiers.front().outline;
    if (b.has_corner_turret && b.floors >= 3 && b.corner_vertex >= 0 && static_cast<std::size_t>(b.corner_vertex) < base.size()) {
        const std::size_t v = static_cast<std::size_t>(b.corner_vertex), n = base.size();
        const Vec3f &p = base[(v + n - 1) % n], &q = base[v], &r = base[(v + 1) % n];
        auto unit = [](Vec3f d) {
            const float l = std::max(1e-4f, std::sqrt(d.x * d.x + d.z * d.z));
            return Vec3f{d.x / l, 0.0f, d.z / l};
        };
        const Vec3f out = unit(unit(q - p) + unit(q - r));
        const float radius = 1.2f;
        extra.push_back({"corner_turret", b.local_to_world({q.x + out.x * radius * 0.75f, fh, q.z + out.z * radius * 0.75f}), b.yaw_rad,
                         {radius * 2.0f, static_cast<float>(b.floors - 1u) * fh, radius * 2.0f}, b.id, 1u, false, 0.0f, 0.0f});
    }
    pls.insert(pls.end(), extra.begin(), extra.end());
}

} // namespace sx::ops
