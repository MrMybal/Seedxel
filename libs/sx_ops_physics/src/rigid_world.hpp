#pragma once

#include "fracture_core.hpp"

#include "sx/graph/graph.hpp"

#include <memory>
#include <string>

namespace sx::ops::detail {

// The 'height' layer of a heightfield sampled bilinearly, or a horizontal plane.
struct Ground {
    std::shared_ptr<const Heightfield> field;
    FloatColumnPtr heights;
    float plane_y = 0.0f;

    bool has_field() const { return heights != nullptr; }
    float sample(float x, float z) const;
};

// Without a heightfield the ground is the plane y = plane_y. Returns false with `error` when the layer is unusable.
bool resolve_ground(const GeometryContainer* input, const graph::EvalContext& ctx, float plane_y, Ground& out,
                    uint64_t* downloaded_bytes, std::string* error);

struct RigidState {
    Vec3f pos{0, 0, 0};
    Vec3f rot{0, 0, 0}; // Angles of rotate_euler_xyz
    Vec3f vel{0, 0, 0};
};

struct RigidShape {
    const ConvexPoly3D* poly = nullptr; // Relative to the centre of mass; null = box
    Vec3f half_extents{0.5f, 0.5f, 0.5f};
    float mass_kg = 1.0f;
};

// Rigid bodies over the ground, in Seedxel units and axes. CyPhys solves contacts between bodies; the built-in
// fallback integrates each body on its own against the ground.
class RigidWorld {
public:
    // The bounds are the area where bodies can move; the ground is built for it with a margin.
    RigidWorld(const Ground& ground, float min_x, float max_x, float min_z, float max_z, float margin);
    ~RigidWorld();
    RigidWorld(const RigidWorld&) = delete;
    RigidWorld& operator=(const RigidWorld&) = delete;

    static bool has_contacts();

    std::size_t add(const RigidShape& shape, const Vec3f& pos, bool dynamic, const Vec3f& vel = {}, const Vec3f& spin = {});
    void release(std::size_t body, float mass_kg, const Vec3f& vel, const Vec3f& spin);
    void set_velocity(std::size_t body, const Vec3f& vel);
    void place(std::size_t body, const Vec3f& pos, const Vec3f& vel);
    void step(float dt);
    RigidState state(std::size_t body) const;
    bool sleeping(std::size_t body) const;
    // Replaces `body` by two bodies with its orientation and spin; the second one is appended and returned.
    std::size_t split(std::size_t body, const RigidShape& a, const Vec3f& pos_a, const Vec3f& vel_a,
                      const RigidShape& b, const Vec3f& pos_b, const Vec3f& vel_b);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace sx::ops::detail
