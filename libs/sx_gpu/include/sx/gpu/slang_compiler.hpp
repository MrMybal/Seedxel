#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sx::gpu {

struct SlangCompileResult {
    bool ok = false;
    std::vector<uint32_t> spirv;
    std::string diagnostics;
    bool from_cache = false;
};

struct SlangHlslResult {
    bool ok = false;
    std::string hlsl;
    std::string diagnostics;
};

// Compiles Slang source code into SPIR-V (Vulkan) or optional HLSL (Unreal PCG GPU Compute).
class SlangCompiler {
public:
    explicit SlangCompiler(std::string slangc_path = {}, std::string cache_dir = {});

    SlangCompileResult compile_source_to_spirv(const std::string& source,
                                               const std::string& entry_point = "computeMain",
                                               const std::string& profile = "spirv_1_5") const;

    SlangHlslResult compile_source_to_hlsl(const std::string& source,
                                           const std::string& entry_point = "computeMain",
                                           const std::string& profile = "cs_6_0") const;

    static bool load_spirv_file(const std::string& path,
                                std::vector<uint32_t>& out_spirv,
                                std::string* error_out = nullptr);

    const std::string& slangc_path() const { return slangc_path_; }
    static std::string default_shader_dir();

private:
    std::string slangc_path_;
    std::string cache_dir_;
};

} // namespace sx::gpu
