// Seedxel GPU Compute Post-FX Pipeline:
// Hardware-Depth SSAO Contact Shadows + Sub-Pixel FXAA + Dual-Radius HDR Gaussian Bloom
// + Atmospheric Rain Streaks + Sunset Glow + Cinematic Vignette + ACES Filmic -> RGBA8

struct PostUniforms
{
    uint  width;
    uint  height;
    uint  mode;         // 0 = Lit HDR Post-FX, 1/2 = Debug Pass-through
    uint  timeOfDay;    // 0 = Day, 1 = Sunset, 2 = Night
    float bloomThresh;
    float bloomStrength;
    float exposure;
    float rainWetness;
    float nearPlane;
    float farPlane;
    float pad0;
    float pad1;
};

[[vk::binding(0, 0)]] Sampler2D gHdrImage;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gOutRgba8;
[[vk::binding(2, 0)]] ConstantBuffer<PostUniforms> gPost;
[[vk::binding(3, 0)]] Sampler2D gDepthImage;

float hash21(float2 p)
{
    p = frac(p * float2(127.1, 311.7));
    p += dot(p, p + 34.53);
    return frac(p.x * p.y);
}

float linearizeDepth(float d)
{
    float n = gPost.nearPlane;
    float f = gPost.farPlane;
    return (n * f) / max(1e-4, f - d * (f - n));
}

float3 softThreshold(float3 c, float thresh)
{
    float lum = dot(c, float3(0.2126, 0.7152, 0.0722));
    float soft = max(0.0, lum - thresh);
    float contrib = soft / max(1e-4, lum);
    return c * contrib;
}

float3 acesToneMap(float3 col, float exposure)
{
    col *= exposure;
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    return pow(clamp(col, 0.0, 1.0), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
}

float luma(float3 c)
{
    return dot(c, float3(0.299, 0.587, 0.114));
}

// Hardware-Depth Screen-Space Ambient Occlusion (Contact Shadows at Building Bases, Curbs, Cars & Cliffs!)
float computeSSAO(float2 uv, float2 invRes, float centerDepthRaw)
{
    if (centerDepthRaw >= 0.9998)
        return 1.0;

    float centerZ = linearizeDepth(centerDepthRaw);
    float randAng = hash21(uv * float2(float(gPost.width), float(gPost.height))) * 6.2831853;
    float occ = 0.0;
    const int kTaps = 12;
    float maxRange = clamp(centerZ * 0.045, 0.45, 16.0);

    [unroll]
    for (int i = 0; i < kTaps; ++i)
    {
        float fracR = (float(i) + 0.5) / float(kTaps);
        float radPx = lerp(2.0, 11.5, sqrt(fracR));
        float ang = randAng + float(i) * 2.3999632; // Golden angle
        float2 suv = clamp(uv + float2(cos(ang), sin(ang)) * radPx * invRes, float2(0.001, 0.001), float2(0.999, 0.999));
        float sd = gDepthImage.SampleLevel(suv, 0.0).r;
        if (sd >= 0.9998) continue;

        float sz = linearizeDepth(sd);
        float dz = centerZ - sz; // Positive when neighbor is CLOSER to camera (occluding crevice!)
        float bias = max(0.08, centerZ * 0.0025);
        if (dz > bias && dz < maxRange)
        {
            float falloff = 1.0 - smoothstep(maxRange * 0.25, maxRange, dz);
            occ += falloff;
        }
    }
    occ = clamp((occ / float(kTaps)) * 1.45, 0.0, 0.58);
    return 1.0 - occ;
}

// Fast FXAA 3.11 Sub-Pixel Anti-Aliasing on Tone-Mapped HDR (eliminates skyline/spire/wire jaggies!)
float3 sampleToneFXAA(float2 uv, float2 invRes, float3 centerHDR, float ssao, float3 bloomAdd)
{
    float3 cM  = acesToneMap(centerHDR * ssao + bloomAdd, gPost.exposure);
    float3 cNW = acesToneMap(gHdrImage.SampleLevel(uv + float2(-1, -1) * invRes, 0.0).rgb * ssao + bloomAdd, gPost.exposure);
    float3 cNE = acesToneMap(gHdrImage.SampleLevel(uv + float2( 1, -1) * invRes, 0.0).rgb * ssao + bloomAdd, gPost.exposure);
    float3 cSW = acesToneMap(gHdrImage.SampleLevel(uv + float2(-1,  1) * invRes, 0.0).rgb * ssao + bloomAdd, gPost.exposure);
    float3 cSE = acesToneMap(gHdrImage.SampleLevel(uv + float2( 1,  1) * invRes, 0.0).rgb * ssao + bloomAdd, gPost.exposure);

    float lM = luma(cM), lNW = luma(cNW), lNE = luma(cNE), lSW = luma(cSW), lSE = luma(cSE);
    float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
    float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
    float contrast = lMax - lMin;
    if (contrast < max(0.045, lMax * 0.09))
        return cM;

    float2 dir;
    dir.x = -((lNW + lNE) - (lSW + lSE));
    dir.y =  ((lNW + lSW) - (lNE + lSE));
    float dirReduce = max((lNW + lNE + lSW + lSE) * 0.03125, 1.0 / 128.0);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, float2(-5.0, -5.0), float2(5.0, 5.0)) * invRes;

    float3 rA = 0.5 * (
        acesToneMap(gHdrImage.SampleLevel(uv + dir * (1.0 / 3.0 - 0.5), 0.0).rgb * ssao + bloomAdd, gPost.exposure) +
        acesToneMap(gHdrImage.SampleLevel(uv + dir * (2.0 / 3.0 - 0.5), 0.0).rgb * ssao + bloomAdd, gPost.exposure));
    float3 rB = rA * 0.5 + 0.25 * (
        acesToneMap(gHdrImage.SampleLevel(uv + dir * -0.5, 0.0).rgb * ssao + bloomAdd, gPost.exposure) +
        acesToneMap(gHdrImage.SampleLevel(uv + dir *  0.5, 0.0).rgb * ssao + bloomAdd, gPost.exposure));

    float lB = luma(rB);
    return (lB < lMin || lB > lMax) ? rA : rB;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gPost.width || tid.y >= gPost.height)
        return;

    float2 invRes = float2(1.0 / float(gPost.width), 1.0 / float(gPost.height));
    float2 uv = (float2(tid.xy) + 0.5) * invRes;
    float4 src = gHdrImage.SampleLevel(uv, 0.0);

    float3 col = src.rgb;
    if (gPost.mode == 0u)
    {
        float rawDepth = gDepthImage.SampleLevel(uv, 0.0).r;
        float ssao = computeSSAO(uv, invRes, rawDepth);

        // Continuous 5x5 multi-radius Gaussian optical HDR bloom (silky smooth glow halos!)
        float3 bloom = float3(0.0, 0.0, 0.0);
        float wSum = 0.0;
        [unroll]
        for (int dy = -2; dy <= 2; ++dy)
        {
            [unroll]
            for (int dx = -2; dx <= 2; ++dx)
            {
                float d2 = float(dx * dx + dy * dy);
                float w = exp(-d2 * 0.28);
                float2 off1 = float2(float(dx), float(dy)) * 1.35 * invRes;
                float2 off2 = float2(float(dx), float(dy)) * 3.10 * invRes;
                float3 s1 = gHdrImage.SampleLevel(clamp(uv + off1, float2(0.001, 0.001), float2(0.999, 0.999)), 0.0).rgb;
                float3 s2 = gHdrImage.SampleLevel(clamp(uv + off2, float2(0.001, 0.001), float2(0.999, 0.999)), 0.0).rgb;
                bloom += (softThreshold(s1, gPost.bloomThresh) * 0.65 + softThreshold(s2, gPost.bloomThresh) * 0.35) * w;
                wSum += w;
            }
        }
        bloom /= max(1e-4, wSum);
        float3 bloomAdd = bloom * (gPost.bloomStrength * 1.15);

        // Subtle warm crepuscular horizon atmospheric glow at Sunset
        if (gPost.timeOfDay == 1u)
        {
            float2 sunScreen = float2(0.76, 0.28);
            float dSun = length((uv - sunScreen) * float2(1.6, 1.0));
            bloomAdd += float3(0.22, 0.09, 0.025) * exp(-dSun * 2.8);
        }

        // FXAA 3.11 edge-smoothed ACES filmic + sRGB color
        col = sampleToneFXAA(uv, invRes, src.rgb, ssao, bloomAdd);

        // Cinematic slanted falling rain streaks when rainWetness > 0.20!
        if (gPost.rainWetness > 0.20)
        {
            float rainK = clamp((gPost.rainWetness - 0.20) / 0.80, 0.0, 1.0);
            float2 rp = float2(uv.x * 165.0 + uv.y * 24.0, uv.y * 26.0);
            float colRand = hash21(floor(rp));
            float2 f = frac(rp);
            float streak = smoothstep(0.46, 0.50, f.x) * (1.0 - smoothstep(0.50, 0.54, f.x)) *
                           smoothstep(0.08, 0.45, f.y) * (1.0 - smoothstep(0.55, 0.92, f.y)) *
                           step(0.925, colRand);
            float3 rainCol = (gPost.timeOfDay == 2u) ? float3(0.58, 0.68, 0.88) : float3(0.82, 0.86, 0.92);
            col = lerp(col, rainCol, streak * rainK * 0.34);
        }

        // Subtle optical lens vignette
        float2 p = uv * 2.0 - 1.0;
        float vig = 1.0 - dot(p, p) * 0.10;
        col *= clamp(vig, 0.80, 1.0);
    }
    else
    {
        col = clamp(col, 0.0, 1.0);
    }

    uint r8 = uint(clamp(col.r, 0.0, 1.0) * 255.0 + 0.5);
    uint g8 = uint(clamp(col.g, 0.0, 1.0) * 255.0 + 0.5);
    uint b8 = uint(clamp(col.b, 0.0, 1.0) * 255.0 + 0.5);
    uint a8 = 255u;
    gOutRgba8[tid.y * gPost.width + tid.x] = r8 | (g8 << 8u) | (b8 << 16u) | (a8 << 24u);
}
