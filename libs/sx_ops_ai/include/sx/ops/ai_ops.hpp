#pragma once

#include "sx/graph/graph.hpp"

namespace sx::ops {

// Registers Phase 5 AI-Native operators:
//   - ai.generate_dataset          (Headless Data Factory / Wedge Batch Runner exporting EXR pairs + ML patches)
//   - ai.neural_infer              (Native C++20 / CyNNL-ready neural surrogate inference node for .sxnn.json)
//   - ai.generative_prompt_terrain (Prompt-conditioned terrain generator with optional external worker hook)
void register_ai_operators(graph::OperatorRegistry& registry);

} // namespace sx::ops
