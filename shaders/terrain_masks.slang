// Seedxel Phase 1 GPU Terrain Mask Extraction (Slope + Curvature in VRAM)

struct MaskParams
{
    uint width;
    uint height;
    float cellSize;
    float minHeight;
    float maxHeight;
    float _pad0;
    float _pad1;
    float _pad2;
};

[[vk::push_constant]]
ConstantBuffer<MaskParams> gParams;

[[vk::binding(0, 0)]]
StructuredBuffer<float> gHeightIn;

[[vk::binding(1, 0)]]
RWStructuredBuffer<float> gSlopeOut;

[[vk::binding(2, 0)]]
RWStructuredBuffer<float> gCurvatureOut;

float sampleH(int x, int y)
{
    int cx = clamp(x, 0, int(gParams.width) - 1);
    int cy = clamp(y, 0, int(gParams.height) - 1);
    return gHeightIn[uint(cy) * gParams.width + uint(cx)];
}

[shader("compute")]
[numthreads(16, 16, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gParams.width || tid.y >= gParams.height)
        return;

    int x = int(tid.x);
    int y = int(tid.y);
    uint idx = tid.y * gParams.width + tid.x;

    float hC = sampleH(x, y);
    float hL = sampleH(x - 1, y);
    float hR = sampleH(x + 1, y);
    float hD = sampleH(x, y - 1);
    float hU = sampleH(x, y + 1);

    float cs = max(1e-4, gParams.cellSize);
    float dx = (hR - hL) / (2.0 * cs);
    float dy = (hU - hD) / (2.0 * cs);
    float3 n = normalize(float3(-dx, 1.0, -dy));

    // Slope normalized to [0, 1]: 0 = horizontal flat, 1 = vertical 90 deg cliff
    float slope = acos(clamp(n.y, 0.0, 1.0)) / 1.5707963;

    // Mean curvature (convex ridges > 0, concave valleys < 0)
    float lap = ((hL + hR + hD + hU) * 0.25 - hC) / cs;
    float curvature = clamp(-lap * 1.5, -1.0, 1.0);

    gSlopeOut[idx] = clamp(slope, 0.0, 1.0);
    gCurvatureOut[idx] = curvature;
}
