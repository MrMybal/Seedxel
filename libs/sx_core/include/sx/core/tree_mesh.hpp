#pragma once

#include "sx/core/geometry.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace sx {

struct TreeMeshParams {
    std::string species = "oak"; // "oak", "pine", "autumn_maple", "cypress", "birch", "bush"
    float height_m = 12.0f;
    float crown_radius_m = 4.0f;
    uint32_t seed = 1;
    uint32_t lod = 0;            // 0 = full detail, 3 = lightest
    bool dead = false;           // Bare, broken branches and no leaves
    bool stump = false;          // Cut or snapped trunk only
};

// Deterministic tree geometry in metres: base at the origin, +Y up, per-vertex colours for bark and leaves.
std::shared_ptr<const PolyMesh> build_tree_mesh(const TreeMeshParams& params);

} // namespace sx
