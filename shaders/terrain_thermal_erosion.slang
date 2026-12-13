// Seedxel Phase 1 GPU Thermal Erosion (8-Neighbor Talus Relaxation in VRAM)

struct ThermalParams
{
    uint width;
    uint height;
    float cellSize;
    float talusTan;
    float rate;
    uint iteration;
    float _pad0;
    float _pad1;
};

[[vk::push_constant]]
ConstantBuffer<ThermalParams> gParams;

[[vk::binding(0, 0)]]
StructuredBuffer<float> gHeightIn;

[[vk::binding(1, 0)]]
RWStructuredBuffer<float> gHeightOut;

[[vk::binding(2, 0)]]
RWStructuredBuffer<float> gFlowAccum;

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
    float h = gHeightIn[idx];

    static const int2 kOffsets[8] = {
        int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
        int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)
    };
    static const float kDist[8] = {
        1.0, 1.0, 1.0, 1.0,
        1.41421356, 1.41421356, 1.41421356, 1.41421356
    };

    float delta = 0.0;
    float talusBase = gParams.talusTan * gParams.cellSize;
    float transport = 0.0;

    for (int i = 0; i < 8; ++i)
    {
        float nh = sampleH(x + kOffsets[i].x, y + kOffsets[i].y);
        float diff = h - nh;
        float thresh = talusBase * kDist[i];

        if (diff > thresh)
        {
            float amt = (diff - thresh) * (gParams.rate * 0.125);
            delta -= amt;
            transport += amt;
        }
        else if (-diff > thresh)
        {
            float amt = (-diff - thresh) * (gParams.rate * 0.125);
            delta += amt;
        }
    }

    gHeightOut[idx] = h + delta;
    gFlowAccum[idx] = gFlowAccum[idx] + transport * 0.25;
}
