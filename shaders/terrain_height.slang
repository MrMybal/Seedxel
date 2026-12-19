// Seedxel Phase 1 Organic Multi-Fractal Terrain Generator (Gradient Noise + Octave Rotation + Domain Warping)

struct TerrainParams
{
    uint width;
    uint height;
    uint seed;
    uint octaves;
    float frequency;
    float amplitude;
    float lacunarity;
    float gain;
    float ridgeWeight;
    float warpStrength;
    float worldSize;
    float refWorldSize;
    float originX;
    float originZ;
    int originCellX;   // integer lattice offset of column 0, in cells (tiled worlds)
    int originCellZ;
};

[[vk::push_constant]]
ConstantBuffer<TerrainParams> gParams;

[[vk::binding(0, 0)]]
RWStructuredBuffer<float> gHeightOut;

uint hashU32(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float2 grad2D(int2 p, uint seed)
{
    uint h = hashU32(uint(p.x) * 374761393u ^ uint(p.y) * 668265263u ^ seed * 2246822519u);
    float angle = float(h & 0x00FFFFFFu) * (6.28318530718 / 16777216.0);
    return float2(cos(angle), sin(angle));
}

float gradientNoise(float2 p, uint seed)
{
    int2 i = int2(floor(p));
    float2 f = frac(p);
    // Quintic Hermite fade (C2 continuous, zero grid seams)
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    float n00 = dot(grad2D(i + int2(0, 0), seed), f - float2(0.0, 0.0));
    float n10 = dot(grad2D(i + int2(1, 0), seed), f - float2(1.0, 0.0));
    float n01 = dot(grad2D(i + int2(0, 1), seed), f - float2(0.0, 1.0));
    float n11 = dot(grad2D(i + int2(1, 1), seed), f - float2(1.0, 1.0));

    float nx0 = lerp(n00, n10, u.x);
    float nx1 = lerp(n01, n11, u.x);
    return lerp(nx0, nx1, u.y) * 0.5 + 0.5;
}

float2 rotOctave(float2 p)
{
    return float2(0.80 * p.x - 0.60 * p.y, 0.60 * p.x + 0.80 * p.y);
}

float fbmSimple(float2 p, uint seed, uint octs)
{
    float s = 0.0;
    float a = 0.5;
    float norm = 0.0;
    for (uint i = 0u; i < octs; ++i)
    {
        s += gradientNoise(p, seed + i * 7919u) * a;
        norm += a;
        p = rotOctave(p * 2.02) + float2(17.3, 31.7);
        a *= 0.5;
    }
    return norm > 0.0 ? (s / norm) : 0.0;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gParams.width || tid.y >= gParams.height)
        return;

    // Sample positions sit on a world lattice: (integer cell index) * cell size. Two tiles that overlap
    // address the same lattice nodes with the same integers, so they compute bit-identical heights there.
    float2 cellSize = float2(
        gParams.worldSize / max(1.0, float(gParams.width - 1)),
        gParams.worldSize / max(1.0, float(gParams.height - 1))
    );
    float2 lattice = float2(
        float(int(tid.x) + gParams.originCellX),
        float(int(tid.y) + gParams.originCellZ)
    );

    float refSpan = gParams.refWorldSize > 1e-3 ? gParams.refWorldSize : max(1.0, gParams.worldSize);
    float2 worldP = float2(gParams.originX, gParams.originZ) + lattice * cellSize;
    float2 p = (worldP / refSpan) * gParams.frequency;

    // Domain warping for natural geological mountain chains and folded ridges
    if (gParams.warpStrength > 1e-4)
    {
        float wx = fbmSimple(p * 0.75 + float2(5.2, 1.3), gParams.seed + 31337u, 3u) * 2.0 - 1.0;
        float wy = fbmSimple(p * 0.75 + float2(9.7, 8.4), gParams.seed + 65521u, 3u) * 2.0 - 1.0;
        p += float2(wx, wy) * gParams.warpStrength;
    }

    float sum = 0.0;
    float amp = 1.0;
    float norm = 0.0;
    float weight = 1.0;

    uint octs = max(1u, min(gParams.octaves, 12u));
    float rw = clamp(gParams.ridgeWeight, 0.0, 1.0);

    for (uint o = 0u; o < octs; ++o)
    {
        float n = gradientNoise(p, gParams.seed + o * 1013u);
        float ridge = 1.0 - abs(n * 2.0 - 1.0);
        ridge = ridge * ridge * weight;
        weight = clamp(ridge * 1.4, 0.25, 1.0);

        float sampleVal = lerp(n, ridge, rw);
        sum += sampleVal * amp;
        norm += amp;

        p = rotOctave(p * gParams.lacunarity) + float2(13.1, 7.9);
        amp *= gParams.gain;
    }

    float h = (norm > 0.0 ? (sum / norm) : 0.0) * gParams.amplitude;
    gHeightOut[tid.y * gParams.width + tid.x] = h;
}
