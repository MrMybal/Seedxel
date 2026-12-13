// Seedxel Phase 1 GPU Hydraulic Channel Erosion & Flow Accumulation (VRAM Ping-Pong)

struct HydraulicParams
{
    uint width;
    uint height;
    float cellSize;
    float rainRate;
    float evaporation;
    float sedimentCapacity;
    float dissolveRate;
    float depositRate;
};

[[vk::push_constant]]
ConstantBuffer<HydraulicParams> gParams;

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

    static const int2 kOff[8] = {
        int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
        int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)
    };
    static const float kDist[8] = {
        1.0, 1.0, 1.0, 1.0,
        1.41421356, 1.41421356, 1.41421356, 1.41421356
    };

    float maxSlope = 0.0;
    float avgNeighbor = 0.0;
    float inflow = 0.0;
    float outflow = 0.0;

    for (int i = 0; i < 8; ++i)
    {
        float nh = sampleH(x + kOff[i].x, y + kOff[i].y);
        avgNeighbor += nh;
        float diff = h - nh;
        float slope = diff / max(1e-4, gParams.cellSize * kDist[i]);
        if (slope > maxSlope) maxSlope = slope;
        if (diff > 0.0) outflow += diff / kDist[i];
        else inflow += (-diff) / kDist[i];
    }
    avgNeighbor *= 0.125;

    // Local curvature & drainage concentration: gullies carve faster, flat basins deposit sediment
    float laplacian = avgNeighbor - h;
    float prevFlow = gFlowAccum[idx];
    float flow = prevFlow * (1.0 - gParams.evaporation) + gParams.rainRate + inflow * 0.08;

    float streamPower = min(2.5, flow * maxSlope * gParams.sedimentCapacity);
    float carve = streamPower * gParams.dissolveRate * 0.15;
    float deposit = max(0.0, laplacian) * gParams.depositRate * 0.35;

    // Smooth gullies while preserving steep ridges
    float newH = h - carve + deposit;
    gHeightOut[idx] = newH;
    gFlowAccum[idx] = min(10.0, flow);
}
