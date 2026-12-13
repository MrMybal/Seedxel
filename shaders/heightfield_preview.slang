// Seedxel Phase 1 GPU Heightfield Multi-Mode Preview (Shaded / Height / Slope / Flow / Curvature)

struct PreviewParams
{
    uint width;
    uint height;
    float minHeight;
    float maxHeight;
    float cellSize;
    float sunAzimuth;
    float sunElevation;
    uint vizMode; // 0=shaded, 1=height, 2=slope, 3=flow, 4=curvature
};

[[vk::push_constant]]
ConstantBuffer<PreviewParams> gParams;

[[vk::binding(0, 0)]]
StructuredBuffer<float> gDataIn;

[[vk::binding(1, 0)]]
RWStructuredBuffer<uint> gRgbaOut;

float sampleVal(int x, int y)
{
    int cx = clamp(x, 0, int(gParams.width) - 1);
    int cy = clamp(y, 0, int(gParams.height) - 1);
    return gDataIn[uint(cy) * gParams.width + uint(cx)];
}

float3 elevationPalette(float t)
{
    float3 water = float3(0.09, 0.24, 0.42);
    float3 valley = float3(0.20, 0.42, 0.22);
    float3 highland = float3(0.45, 0.43, 0.32);
    float3 rock = float3(0.52, 0.50, 0.49);
    float3 snow = float3(0.93, 0.95, 0.98);

    if (t < 0.15) return lerp(water, valley, t / 0.15);
    if (t < 0.45) return lerp(valley, highland, (t - 0.15) / 0.30);
    if (t < 0.78) return lerp(highland, rock, (t - 0.45) / 0.33);
    return lerp(rock, snow, clamp((t - 0.78) / 0.22, 0.0, 1.0));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gParams.width || tid.y >= gParams.height)
        return;

    int x = int(tid.x);
    int y = int(tid.y);
    float vC = sampleVal(x, y);
    float range = max(1e-4, gParams.maxHeight - gParams.minHeight);
    float normV = clamp((vC - gParams.minHeight) / range, 0.0, 1.0);

    float3 col = float3(0.0, 0.0, 0.0);

    if (gParams.vizMode == 0u)
    {
        float hL = sampleVal(x - 1, y);
        float hR = sampleVal(x + 1, y);
        float hD = sampleVal(x, y - 1);
        float hU = sampleVal(x, y + 1);
        float dx = (hR - hL) / max(1e-4, 2.0 * gParams.cellSize);
        float dy = (hU - hD) / max(1e-4, 2.0 * gParams.cellSize);
        float3 n = normalize(float3(-dx, 1.0, -dy));

        float3 sunDir = normalize(float3(
            cos(gParams.sunAzimuth) * cos(gParams.sunElevation),
            sin(gParams.sunElevation),
            sin(gParams.sunAzimuth) * cos(gParams.sunElevation)));

        float ndl = clamp(dot(n, sunDir), 0.0, 1.0);
        float light = 0.22 + 0.78 * ndl;
        col = elevationPalette(normV) * light;

        float contour = abs(frac(normV * 16.0) - 0.5);
        if (contour < 0.025)
            col *= 0.87;
    }
    else if (gParams.vizMode == 1u)
    {
        col = float3(normV, normV, normV);
    }
    else if (gParams.vizMode == 2u)
    {
        // Slope heatmap: flat emerald -> amber -> steep cliff crimson
        float3 flatC = float3(0.14, 0.52, 0.28);
        float3 midC = float3(0.92, 0.68, 0.16);
        float3 steepC = float3(0.86, 0.16, 0.18);
        col = normV < 0.5 ? lerp(flatC, midC, normV * 2.0) : lerp(midC, steepC, (normV - 0.5) * 2.0);
    }
    else if (gParams.vizMode == 3u)
    {
        // Flow accumulation: dark slate -> bright aqua channels
        float f = pow(normV, 0.6);
        col = lerp(float3(0.08, 0.10, 0.14), float3(0.12, 0.82, 0.96), f);
    }
    else
    {
        // Curvature: concave valleys blue, flat neutral, convex ridges warm orange
        float c = clamp(vC, -1.0, 1.0);
        if (c < 0.0) col = lerp(float3(0.18, 0.20, 0.24), float3(0.15, 0.45, 0.95), -c);
        else col = lerp(float3(0.18, 0.20, 0.24), float3(0.95, 0.52, 0.14), c);
    }

    uint r = uint(clamp(col.r, 0.0, 1.0) * 255.0 + 0.5);
    uint g = uint(clamp(col.g, 0.0, 1.0) * 255.0 + 0.5);
    uint b = uint(clamp(col.b, 0.0, 1.0) * 255.0 + 0.5);
    gRgbaOut[tid.y * gParams.width + tid.x] = r | (g << 8) | (b << 16) | (255u << 24);
}
