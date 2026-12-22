#include "rigid_world.hpp"

#include "sx/core/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#ifdef SEEDXEL_HAS_CYPHYS
#include <cyphys/collision/ConvexHullShape.h>
#include <cyphys/collision/HeightFieldShape.h>
#include <cyphys/collision/Primitives.h>
#include <cyphys/world/PhysicsWorld.h>
#endif

namespace sx::ops::detail {

float Ground::sample(float x, float z) const {
    if (!heights || !std::isfinite(x) || !std::isfinite(z)) return plane_y;
    const Heightfield& hf = *field;
    const uint32_t w = hf.width, h = hf.height;
    const float fx = hf.world_size_x > 0.0f ? std::clamp(x / hf.world_size_x, 0.0f, 1.0f) * static_cast<float>(w - 1u) : 0.0f;
    const float fz = hf.world_size_z > 0.0f ? std::clamp(z / hf.world_size_z, 0.0f, 1.0f) * static_cast<float>(h - 1u) : 0.0f;
    const uint32_t x0 = std::min(static_cast<uint32_t>(fx), w - 1u), z0 = std::min(static_cast<uint32_t>(fz), h - 1u);
    const uint32_t x1 = std::min(x0 + 1u, w - 1u), z1 = std::min(z0 + 1u, h - 1u);
    const float tx = fx - static_cast<float>(x0), tz = fz - static_cast<float>(z0);
    const auto at = [&](uint32_t ix, uint32_t iz) { return (*heights)[static_cast<std::size_t>(iz) * w + ix]; };
    const float a = at(x0, z0) + (at(x1, z0) - at(x0, z0)) * tx;
    const float b = at(x0, z1) + (at(x1, z1) - at(x0, z1)) * tx;
    return a + (b - a) * tz;
}

bool resolve_ground(const GeometryContainer* input, const graph::EvalContext& ctx, float plane_y, Ground& out,
                    uint64_t* downloaded_bytes, std::string* error) {
    out = Ground{};
    out.plane_y = plane_y;
    if (!input || !input->heightfield || input->heightfield->empty()) return true;
    std::string err;
    auto heights = graph::resolve_heightfield_cpu(*input->heightfield, "height", ctx, downloaded_bytes, &err);
    if (!heights || heights->size() < static_cast<std::size_t>(input->heightfield->width) * input->heightfield->height) {
        if (error) *error = "could not resolve the 'height' layer of the input heightfield" + (err.empty() ? "" : ": " + err);
        return false;
    }
    out.field = input->heightfield;
    out.heights = std::move(heights);
    return true;
}

#ifdef SEEDXEL_HAS_CYPHYS

namespace {

// ============================================================================
// Seedxel (Y-up, metres) <-> CyPhys / CySkalyr (Z-up, centimetres) adapter
// ============================================================================
// The two frames differ by the swap of Y and Z, which is a reflection M (det = -1). Points and linear
// velocities map through M. Rotations do not: R_sx = M * R_cy * M is the rotation of the same angle about
// the axis -M*a, so a quaternion (v, w) maps to (-M*v, w) and an angular velocity w to -M*w (both ways).
cyskalyr::DVec3 to_cy_pos(const Vec3f& p) {
    return cyskalyr::DVec3{static_cast<double>(p.x) * 100.0, static_cast<double>(p.z) * 100.0, static_cast<double>(p.y) * 100.0};
}
Vec3f from_cy_pos(const cyskalyr::DVec3& p) {
    return {static_cast<float>(p.x * 0.01), static_cast<float>(p.z * 0.01), static_cast<float>(p.y * 0.01)};
}
cyskalyr::Vec3 to_cy_vec(const Vec3f& v) {
    return cyskalyr::Vec3{v.x * 100.0f, v.z * 100.0f, v.y * 100.0f};
}
Vec3f from_cy_vec(const cyskalyr::Vec3& v) {
    return {v.x * 0.01f, v.z * 0.01f, v.y * 0.01f};
}
cyskalyr::Vec3 to_cy_angular(const Vec3f& w) {
    return cyskalyr::Vec3{-w.x, -w.z, -w.y};
}
// CyPhys rotation -> Euler angles of rotate_euler_xyz (R = Rz * Ry * Rx in the Seedxel frame).
Vec3f cy_quat_to_euler_sx(const cyskalyr::Quat& q) {
    const float x = -q.x, y = -q.z, z = -q.y, w = q.w;
    const float rx = std::atan2(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
    const float ry = std::asin(std::clamp(2.0f * (w * y - z * x), -1.0f, 1.0f));
    const float rz = std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
    return {rx, ry, rz};
}

// Collision proxies are the convex cells themselves, shrunk about their centre of mass so that neighbours,
// which share a face exactly, start separated instead of touching or overlapping (the solver then has
// nothing to push apart at frame 0, and the blast velocities are left alone).
constexpr float kHullShrink = 0.95f;

std::shared_ptr<const cyphys::Shape> make_cy_box_shape(const Vec3f& he) {
    return std::make_shared<cyphys::BoxShape>(cyskalyr::Vec3{
        std::max(4.0f, he.x * 100.0f * kHullShrink),
        std::max(4.0f, he.z * 100.0f * kHullShrink),
        std::max(4.0f, he.y * 100.0f * kHullShrink),
    });
}

// `poly` is relative to the centre of mass of the piece (the body origin), in the Seedxel frame.
std::shared_ptr<const cyphys::Shape> make_cy_piece_shape(const ConvexPoly3D& poly, const Vec3f& he) {
    // 1. Weld the per-face vertex lists into one indexed closed surface.
    std::vector<Vec3f> verts;
    std::vector<std::vector<uint32_t>> loops;
    std::vector<Vec3f> loop_normals;
    const float weld2 = 1e-3f * 1e-3f;
    for (const auto& f : poly.faces) {
        if (f.verts.size() < 3) continue;
        std::vector<uint32_t> loop;
        loop.reserve(f.verts.size());
        for (const auto& v : f.verts) {
            uint32_t id = static_cast<uint32_t>(verts.size());
            for (std::size_t k = 0; k < verts.size(); ++k) {
                const Vec3f d = verts[k] - v;
                if (dot3(d, d) < weld2) { id = static_cast<uint32_t>(k); break; }
            }
            if (static_cast<std::size_t>(id) == verts.size()) verts.push_back(v);
            if (loop.empty() || loop.back() != id) loop.push_back(id);
        }
        if (loop.size() >= 2 && loop.front() == loop.back()) loop.pop_back();
        if (loop.size() < 3) continue; // A sliver that welded away: its neighbours still close the surface
        for (std::size_t a = 0; a < loop.size(); ++a) {
            for (std::size_t b = a + 1; b < loop.size(); ++b) {
                // A face that touches itself cannot be described as a hull face: use the box instead.
                if (loop[a] == loop[b]) return make_cy_box_shape(he);
            }
        }
        loops.push_back(std::move(loop));
        loop_normals.push_back(f.normal);
    }
    if (verts.size() < 4 || loops.size() < 4) return make_cy_box_shape(he);

    // 2. To the CyPhys frame (Y/Z swap, cm), shrunk about the centre of mass.
    std::vector<cyskalyr::Vec3> cv;
    cv.reserve(verts.size());
    const float k_cm = 100.0f * kHullShrink;
    for (const auto& v : verts) cv.push_back(cyskalyr::Vec3{v.x * k_cm, v.z * k_cm, v.y * k_cm});

    // 3. Faces (outward normal, vertices ordered so that the Newell normal agrees with it: the swap of Y and
    //    Z mirrors the winding, so the Seedxel order is reversed) and exact mass properties by signed
    //    tetrahedra about the origin, at unit density.
    std::vector<cyphys::ConvexFace> faces;
    std::vector<uint32_t> face_idx;
    double vol6 = 0.0;
    double wsum[3] = {0.0, 0.0, 0.0};
    double cov[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    auto accumulate = [&](const cyskalyr::Vec3& a, const cyskalyr::Vec3& b, const cyskalyr::Vec3& c) {
        const double p0[3] = {static_cast<double>(a.x), static_cast<double>(a.y), static_cast<double>(a.z)};
        const double p1[3] = {static_cast<double>(b.x), static_cast<double>(b.y), static_cast<double>(b.z)};
        const double p2[3] = {static_cast<double>(c.x), static_cast<double>(c.y), static_cast<double>(c.z)};
        const double det = p0[0] * (p1[1] * p2[2] - p1[2] * p2[1]) +
                           p0[1] * (p1[2] * p2[0] - p1[0] * p2[2]) +
                           p0[2] * (p1[0] * p2[1] - p1[1] * p2[0]); // 6 * signed volume
        vol6 += det;
        for (int i = 0; i < 3; ++i) wsum[i] += (p0[i] + p1[i] + p2[i]) * det * 0.25;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                cov[i][j] += det * (2.0 * (p0[i] * p0[j] + p1[i] * p1[j] + p2[i] * p2[j]) +
                                    (p0[i] * p1[j] + p1[i] * p0[j]) +
                                    (p0[i] * p2[j] + p2[i] * p0[j]) +
                                    (p1[i] * p2[j] + p2[i] * p1[j])) / 120.0;
            }
        }
    };
    for (std::size_t li = 0; li < loops.size(); ++li) {
        const Vec3f& ns = loop_normals[li];
        const float nl = len3(ns);
        if (!(nl > 0.5f)) continue;
        const cyskalyr::Vec3 n{ns.x / nl, ns.z / nl, ns.y / nl};
        std::vector<uint32_t> order(loops[li].rbegin(), loops[li].rend());
        auto newell_dot = [&](const std::vector<uint32_t>& o) -> float {
            float acc = 0.0f;
            for (std::size_t a = 0; a < o.size(); ++a) {
                const cyskalyr::Vec3& p = cv[o[a]];
                const cyskalyr::Vec3& q = cv[o[(a + 1) % o.size()]];
                acc += (p.y * q.z - p.z * q.y) * n.x + (p.z * q.x - p.x * q.z) * n.y + (p.x * q.y - p.y * q.x) * n.z;
            }
            return acc;
        };
        if (!(newell_dot(order) > 0.0f)) {
            std::reverse(order.begin(), order.end());
            if (!(newell_dot(order) > 0.0f)) continue; // Degenerate face
        }
        float dist = -std::numeric_limits<float>::max();
        for (uint32_t id : order) dist = std::max(dist, cv[id].x * n.x + cv[id].y * n.y + cv[id].z * n.z);
        cyphys::ConvexFace cf{};
        cf.normal = n;
        cf.distance = dist;
        cf.firstIndex = static_cast<uint32_t>(face_idx.size());
        cf.indexCount = static_cast<uint32_t>(order.size());
        for (uint32_t id : order) face_idx.push_back(id);
        faces.push_back(cf);
        for (std::size_t a = 1; a + 1 < order.size(); ++a) {
            accumulate(cv[order[0]], cv[order[a]], cv[order[a + 1]]);
        }
    }
    const double vol = vol6 / 6.0;
    if (faces.size() < 4 || !(vol > 1.0) || !std::isfinite(vol)) return make_cy_box_shape(he);

    const double com[3] = {wsum[0] / vol6, wsum[1] / vol6, wsum[2] / vol6};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) cov[i][j] -= vol * com[i] * com[j];
    }
    const double floor_i = vol * 1e-6;
    const float ixx = static_cast<float>(std::max(cov[1][1] + cov[2][2], floor_i));
    const float iyy = static_cast<float>(std::max(cov[0][0] + cov[2][2], floor_i));
    const float izz = static_cast<float>(std::max(cov[0][0] + cov[1][1], floor_i));
    const float ixy = static_cast<float>(-cov[0][1]);
    const float iyz = static_cast<float>(-cov[1][2]);
    const float izx = static_cast<float>(-cov[2][0]);
    if (!std::isfinite(ixx) || !std::isfinite(iyy) || !std::isfinite(izz) ||
        !std::isfinite(ixy) || !std::isfinite(iyz) || !std::isfinite(izx)) {
        return make_cy_box_shape(he);
    }
    const cyskalyr::Mat3 inertia{
        cyskalyr::Vec3{ixx, ixy, izx},
        cyskalyr::Vec3{ixy, iyy, iyz},
        cyskalyr::Vec3{izx, iyz, izz},
    };
    return std::make_shared<cyphys::ConvexHullShape>(
        std::move(cv), std::move(faces), std::move(face_idx), static_cast<float>(vol),
        cyskalyr::Vec3{static_cast<float>(com[0]), static_cast<float>(com[1]), static_cast<float>(com[2])},
        cyphys::InertiaTensor{inertia});
}

RigidState cy_state(const cyphys::PhysicsWorld& world, cyphys::BodyId id) {
    const auto tf = world.getBodyTransform(id);
    return {from_cy_pos(tf.translation), cy_quat_to_euler_sx(tf.rotation), from_cy_vec(world.getBodyLinearVelocity(id))};
}

void create_ground(cyphys::PhysicsWorld& world, const Ground& ground, float min_x, float max_x, float min_z, float max_z, float margin) {
    cyphys::BodyDesc desc;
    desc.motionType = cyphys::MotionType::Static;
    desc.material.friction = 0.8f;
    desc.material.restitution = 0.1f;
    const Heightfield* hf = ground.has_field() ? ground.field.get() : nullptr;
    if (hf && hf->width >= 2u && hf->height >= 2u && hf->world_size_x > 0.0f && hf->world_size_z > 0.0f) {
        const float csx = hf->cell_size_x(), csz = hf->cell_size_z();
        const float last_x = static_cast<float>(hf->width - 1u), last_z = static_cast<float>(hf->height - 1u);
        auto cell = [](float v, float last) { return static_cast<uint32_t>(std::clamp(v, 0.0f, last)); };
        uint32_t gx0 = cell(std::floor((min_x - margin) / csx) - 2.0f, last_x), gx1 = cell(std::ceil((max_x + margin) / csx) + 2.0f, last_x);
        uint32_t gz0 = cell(std::floor((min_z - margin) / csz) - 2.0f, last_z), gz1 = cell(std::ceil((max_z + margin) / csz) + 2.0f, last_z);
        if (gx1 <= gx0) { if (gx0 > 0u) --gx0; else gx1 = gx0 + 1u; }
        if (gz1 <= gz0) { if (gz0 > 0u) --gz0; else gz1 = gz0 + 1u; }
        // At most about 1M samples: coarser cells beyond that. The last row and column always reuse the last sample.
        uint32_t stride = 1u;
        auto count = [&](uint32_t span) { return (span + stride - 1u) / stride + 1u; };
        while (static_cast<uint64_t>(count(gx1 - gx0)) * count(gz1 - gz0) > 1048576ull) ++stride;
        const uint32_t nx = count(gx1 - gx0), nz = count(gz1 - gz0);
        std::vector<float> samples(static_cast<std::size_t>(nx) * nz);
        for (uint32_t iz = 0; iz < nz; ++iz) {
            const uint32_t sz = std::min(gz0 + iz * stride, gz1);
            for (uint32_t ix = 0; ix < nx; ++ix) {
                const uint32_t sx = std::min(gx0 + ix * stride, gx1);
                const float h = (*ground.heights)[static_cast<std::size_t>(sz) * hf->width + sx];
                samples[static_cast<std::size_t>(iz) * nx + ix] = std::isfinite(h) ? h * 100.0f : 0.0f;
            }
        }
        // CyPhys heightfield: grid in its local XY plane (Seedxel X and Z), heights along +Z (Seedxel Y).
        desc.shape = std::make_shared<cyphys::HeightFieldShape>(nx, nz, csx * static_cast<float>(stride) * 100.0f,
                                                                csz * static_cast<float>(stride) * 100.0f, std::move(samples));
        desc.transform = cyskalyr::WorldRigidTransform(
            cyskalyr::DVec3{static_cast<double>(gx0) * static_cast<double>(csx) * 100.0,
                            static_cast<double>(gz0) * static_cast<double>(csz) * 100.0, 0.0},
            cyskalyr::Quat::identity());
    } else {
        const float cx = 0.5f * (min_x + max_x), cz = 0.5f * (min_z + max_z);
        const float half = 0.5f * std::max(max_x - min_x, max_z - min_z) + margin + 100.0f;
        desc.shape = std::make_shared<cyphys::BoxShape>(cyskalyr::Vec3{half * 100.0f, half * 100.0f, 500.0f});
        desc.transform = cyskalyr::WorldRigidTransform(to_cy_pos({cx, ground.sample(cx, cz) - 5.0f, cz}), cyskalyr::Quat::identity());
    }
    (void)world.createBody(desc);
}

} // namespace

struct RigidWorld::Impl {
    static cyphys::PhysicsWorldConfig config() {
        cyphys::PhysicsWorldConfig cfg;
        cfg.workerThreads = std::min<std::size_t>(parallel_thread_count(), 6u);
        return cfg;
    }
    cyphys::PhysicsWorld world{config()};
    std::vector<cyphys::BodyId> ids;

    cyphys::BodyId create(const RigidShape& shape, const Vec3f& pos, bool dynamic, const Vec3f& vel,
                          const cyskalyr::Quat& rotation, const cyskalyr::Vec3& spin) {
        cyphys::BodyDesc d;
        d.motionType = dynamic ? cyphys::MotionType::Dynamic : cyphys::MotionType::Static;
        d.shape = shape.poly && !shape.poly->empty() ? make_cy_piece_shape(*shape.poly, shape.half_extents) : make_cy_box_shape(shape.half_extents);
        d.transform = cyskalyr::WorldRigidTransform(to_cy_pos(pos), rotation);
        d.massOverride = shape.mass_kg;
        d.linearVelocity = dynamic ? to_cy_vec(vel) : cyskalyr::Vec3::zero();
        d.angularVelocity = dynamic ? spin : cyskalyr::Vec3::zero();
        d.material.friction = 0.68f;
        d.material.restitution = 0.16f;
        d.linearDamping = 0.04f;
        d.angularDamping = 0.08f;
        return world.createBody(d);
    }
};

RigidWorld::RigidWorld(const Ground& ground, float min_x, float max_x, float min_z, float max_z, float margin)
    : impl_(std::make_unique<Impl>()) {
    create_ground(impl_->world, ground, min_x, max_x, min_z, max_z, margin);
}
bool RigidWorld::has_contacts() { return true; }
std::size_t RigidWorld::add(const RigidShape& shape, const Vec3f& pos, bool dynamic, const Vec3f& vel, const Vec3f& spin) {
    impl_->ids.push_back(impl_->create(shape, pos, dynamic, vel, cyskalyr::Quat::identity(), to_cy_angular(spin)));
    return impl_->ids.size() - 1;
}
void RigidWorld::release(std::size_t i, float mass_kg, const Vec3f& vel, const Vec3f& spin) {
    impl_->world.setBodyMotionType(impl_->ids[i], cyphys::MotionType::Dynamic, mass_kg);
    impl_->world.setBodyLinearVelocity(impl_->ids[i], to_cy_vec(vel));
    impl_->world.setBodyAngularVelocity(impl_->ids[i], to_cy_angular(spin));
    impl_->world.wakeBody(impl_->ids[i]);
}
void RigidWorld::set_velocity(std::size_t i, const Vec3f& vel) {
    impl_->world.setBodyLinearVelocity(impl_->ids[i], to_cy_vec(vel));
    impl_->world.wakeBody(impl_->ids[i]);
}
void RigidWorld::place(std::size_t i, const Vec3f& pos, const Vec3f& vel) {
    auto tf = impl_->world.getBodyTransform(impl_->ids[i]);
    tf.translation = to_cy_pos(pos);
    impl_->world.setBodyTransform(impl_->ids[i], tf);
    set_velocity(i, vel);
}
void RigidWorld::step(float dt) { impl_->world.step(dt); }
RigidState RigidWorld::state(std::size_t i) const { return cy_state(impl_->world, impl_->ids[i]); }
bool RigidWorld::sleeping(std::size_t i) const { return impl_->world.isBodySleeping(impl_->ids[i]); }
std::size_t RigidWorld::split(std::size_t i, const RigidShape& a, const Vec3f& pos_a, const Vec3f& vel_a,
                              const RigidShape& b, const Vec3f& pos_b, const Vec3f& vel_b) {
    const cyskalyr::Quat q = impl_->world.getBodyTransform(impl_->ids[i]).rotation;
    const cyskalyr::Vec3 w = impl_->world.getBodyAngularVelocity(impl_->ids[i]);
    (void)impl_->world.destroyBody(impl_->ids[i]);
    impl_->ids[i] = impl_->create(a, pos_a, true, vel_a, q, w);
    impl_->ids.push_back(impl_->create(b, pos_b, true, vel_b, q, w));
    return impl_->ids.size() - 1;
}

#else

struct RigidWorld::Impl {
    struct Body {
        std::vector<Vec3f> hull;
        RigidState s;
        Vec3f spin;
        bool dynamic = false;
    };
    Ground ground;
    std::vector<Body> bodies;

    static std::vector<Vec3f> hull_of(const RigidShape& shape) {
        std::vector<Vec3f> pts;
        if (shape.poly) for (const auto& f : shape.poly->faces) pts.insert(pts.end(), f.verts.begin(), f.verts.end());
        if (pts.empty()) {
            const Vec3f& h = shape.half_extents;
            for (int k = 0; k < 8; ++k) pts.push_back({k & 1 ? h.x : -h.x, k & 2 ? h.y : -h.y, k & 4 ? h.z : -h.z});
        }
        return pts;
    }
};

RigidWorld::RigidWorld(const Ground& ground, float, float, float, float, float) : impl_(std::make_unique<Impl>()) { impl_->ground = ground; }
bool RigidWorld::has_contacts() { return false; }
std::size_t RigidWorld::add(const RigidShape& shape, const Vec3f& pos, bool dynamic, const Vec3f& vel, const Vec3f& spin) {
    impl_->bodies.push_back({Impl::hull_of(shape), {pos, {}, vel}, spin, dynamic});
    return impl_->bodies.size() - 1;
}
void RigidWorld::release(std::size_t i, float, const Vec3f& vel, const Vec3f& spin) {
    auto& b = impl_->bodies[i];
    b.dynamic = true;
    b.s.vel = vel;
    b.spin = spin;
}
void RigidWorld::set_velocity(std::size_t i, const Vec3f& vel) { impl_->bodies[i].s.vel = vel; }
void RigidWorld::place(std::size_t i, const Vec3f& pos, const Vec3f& vel) {
    impl_->bodies[i].s.pos = pos;
    impl_->bodies[i].s.vel = vel;
}
void RigidWorld::step(float dt) {
    for (auto& b : impl_->bodies) {
        if (!b.dynamic) continue;
        b.s.vel.y -= 9.81f * dt;
        b.s.pos = b.s.pos + b.s.vel * dt;
        b.s.rot = b.s.rot + b.spin * dt;
        float penetration = 0.0f;
        for (const auto& h : b.hull) {
            const Vec3f p = b.s.pos + rotate_euler_xyz(h, b.s.rot);
            penetration = std::max(penetration, impl_->ground.sample(p.x, p.z) - p.y);
        }
        if (penetration > 0.0f) {
            b.s.pos.y += penetration;
            if (b.s.vel.y < 0.0f) b.s.vel.y = -b.s.vel.y * 0.22f;
            b.s.vel.x *= 0.72f;
            b.s.vel.z *= 0.72f;
            b.spin = b.spin * 0.65f;
        }
    }
}
RigidState RigidWorld::state(std::size_t i) const { return impl_->bodies[i].s; }
bool RigidWorld::sleeping(std::size_t i) const { return !impl_->bodies[i].dynamic; }
std::size_t RigidWorld::split(std::size_t i, const RigidShape& a, const Vec3f& pos_a, const Vec3f& vel_a,
                              const RigidShape& b, const Vec3f& pos_b, const Vec3f& vel_b) {
    const Impl::Body parent = impl_->bodies[i];
    impl_->bodies[i] = {Impl::hull_of(a), {pos_a, parent.s.rot, vel_a}, parent.spin, true};
    impl_->bodies.push_back({Impl::hull_of(b), {pos_b, parent.s.rot, vel_b}, parent.spin, true});
    return impl_->bodies.size() - 1;
}

#endif

RigidWorld::~RigidWorld() = default;

} // namespace sx::ops::detail
