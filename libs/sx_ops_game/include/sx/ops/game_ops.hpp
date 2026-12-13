#pragma once

#include "sx/graph/graph.hpp"

namespace sx::ops {

// Registers optional Phase 4 game-runtime segmentation & Unreal Engine 5.5+ export operators:
//   - game.segment_world        (Optional L0->L4 spatial streaming segmentation + simplified colliders + budget analyzer)
//   - game.export_ue5_package   (Exports World Partition package for MIT SeedxelUE plugin or custom game engine)
//   - unreal.export_pcg         (Optional Unreal PCG Graph JSON + optional Slang->HLSL transpilation)
void register_game_operators(graph::OperatorRegistry& registry);

} // namespace sx::ops
