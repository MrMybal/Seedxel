// Seedxel Physical Rayleigh/Mie Atmospheric Sky Dome Shader (Day / Golden Sunset / Starry Night + Storm Rain)

struct SceneUniforms
{
    float4x4 viewProj;
    float4x4 lightViewProj;
    float4x4 invViewProj;
    float4   sunDirAndMode; // xyz = normalized sun/moon dir, w = mode (0=Lit, 1=Normal, 2=Depth)
    float4   camPosAndFog;  // xyz = camera world pos, w = fog distance
    float4   shadowParams;  // x = enabled, y = bias, z = texelSize, w = strength
    float4   envParams;     // x = time_of_day (0=Day, 1=Sunset, 2=Night), y = rain_wetness (0..1), z = exposure
    float4x4 lightViewProj0;
    float4x4 lightViewProj1;
    float4   wind; // xy = direction in (x, z) times strength, z = time in seconds
};

[[vk::binding(2, 0)]] ConstantBuffer<SceneUniforms> gScene;

struct SkyVSOut
{
    float4 pos : SV_Position;
    float2 ndc : TEXCOORD0;
};

float hash21(float2 p)
{
    p = frac(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return frac(p.x * p.y);
}

float vnoise(float2 p)
{
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(hash21(i), hash21(i + float2(1, 0)), u.x),
                lerp(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), u.x), u.y);
}

float fbmClouds(float2 p)
{
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 5; ++i)
    {
        v += a * vnoise(p);
        p = float2(p.x * 0.80 - p.y * 0.60, p.x * 0.60 + p.y * 0.80) * 2.04 + float2(13.1, 7.7);
        a *= 0.5;
    }
    return v;
}

[shader("vertex")]
SkyVSOut vertexMain(uint vid : SV_VertexID)
{
    float2 verts[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    SkyVSOut o;
    o.ndc = verts[vid];
    o.pos = float4(verts[vid], 0.99999, 1.0);
    return o;
}

[shader("fragment")]
float4 fragmentMain(SkyVSOut input) : SV_Target0
{
    int mode = int(gScene.sunDirAndMode.w + 0.5);
    if (mode != 0)
    {
        return float4(0.11, 0.12, 0.15, 1.0);
    }

    int tod = int(gScene.envParams.x + 0.5);
    float rain = clamp(gScene.envParams.y, 0.0, 1.0);

    float4 worldFar = mul(gScene.invViewProj, float4(input.ndc, 1.0, 1.0));
    float3 rd = normalize(worldFar.xyz / max(1e-5, abs(worldFar.w)) - gScene.camPosAndFog.xyz);
    float3 sunDir = normalize(gScene.sunDirAndMode.xyz);

    float screenUp = clamp(-input.ndc.y * 0.5 + 0.5, 0.0, 1.0);
    float physElev = clamp(rd.y, 0.0, 1.0);
    float elev = clamp(max(physElev, pow(screenUp, 1.35) * 0.72), 0.0, 1.0);

    float3 zenithCol, midSkyCol, horizonCol, glowCol, discCol;
    if (tod == 1)
    {
        // GOLDEN HOUR / DRAMATIC SUNSET
        zenithCol  = float3(0.05, 0.08, 0.24);
        midSkyCol  = float3(0.32, 0.18, 0.36);
        horizonCol = float3(1.15, 0.46, 0.18);
        glowCol    = float3(1.55, 0.62, 0.18);
        discCol    = float3(3.6, 1.9, 0.8);
    }
    else if (tod == 2)
    {
        // STARRY NIGHT CITY TWILIGHT
        zenithCol  = float3(0.005, 0.010, 0.032);
        midSkyCol  = float3(0.015, 0.030, 0.082);
        horizonCol = float3(0.055, 0.068, 0.125); // Subtle urban skyglow on horizon
        glowCol    = float3(0.22, 0.32, 0.52);    // Silver-blue moon halo
        discCol    = float3(1.4, 1.5, 1.7);
    }
    else
    {
        // CRISP ALPINE DAYLIGHT
        zenithCol  = float3(0.035, 0.14, 0.44);
        midSkyCol  = float3(0.15, 0.39, 0.78);
        horizonCol = float3(0.68, 0.78, 0.89);
        glowCol    = float3(1.05, 0.82, 0.54);
        discCol    = float3(2.4, 2.05, 1.5);
    }

    // Rain storm overcast sky desaturation
    if (rain > 0.01)
    {
        float3 stormZen = (tod == 2) ? float3(0.008, 0.014, 0.028) : float3(0.12, 0.16, 0.22);
        float3 stormHor = (tod == 2) ? float3(0.045, 0.055, 0.085) : float3(0.34, 0.39, 0.46);
        zenithCol = lerp(zenithCol, stormZen, rain * 0.72);
        midSkyCol = lerp(midSkyCol, lerp(stormHor, stormZen, 0.5), rain * 0.68);
        horizonCol = lerp(horizonCol, stormHor, rain * 0.65);
    }

    float3 sky = lerp(horizonCol, midSkyCol, pow(elev, 0.48));
    sky = lerp(sky, zenithCol, pow(elev, 1.15));

    // Warm city light-pollution horizon bounce at Night!
    if (tod == 2)
    {
        float cityGlow = pow(1.0 - smoothstep(0.0, 0.42, elev), 2.2);
        sky += float3(0.14, 0.09, 0.05) * cityGlow * (0.75 + 0.5 * rain);
    }

    float3 skyRay = normalize(float3(rd.x, max(rd.y, elev * 0.55), rd.z));
    float sunCos = max(dot(skyRay, sunDir), 0.0);
    float horizonWarmth = (1.0 - smoothstep(0.0, 0.58, elev)) * pow(sunCos, 1.8) * (tod == 1 ? 0.85 : 0.42);
    float mieHalo = pow(sunCos, 6.0) * (tod == 1 ? 0.55 : 0.28) + pow(sunCos, 42.0) * 0.45;
    float sunDisc = smoothstep(0.9985, 0.9996, sunCos) * (1.0 - rain * 0.85) * 4.0;
    sky += glowCol * (horizonWarmth + mieHalo) * (1.0 - rain * 0.65) + discCol * sunDisc;

    // Crisp Starfield at Night (when sky is clear enough)
    if (tod == 2 && rain < 0.75 && elev > 0.14)
    {
        float2 starUV = floor(float2(atan2(skyRay.x, skyRay.z) * 180.0, elev * 180.0));
        float st = hash21(starUV);
        float starBright = smoothstep(0.992, 0.9995, st) * smoothstep(0.14, 0.45, elev) * (1.0 - rain);
        sky += float3(0.85, 0.92, 1.0) * starBright * 1.4;
    }

    // Domain-warped sunlit / storm clouds
    if (elev > 0.08)
    {
        float2 cloudUV = float2(atan2(skyRay.x, skyRay.z) * 2.2, elev * 4.2) + float2(1.7, -0.4);
        float2 warp = float2(fbmClouds(cloudUV * 0.85), fbmClouds(cloudUV * 0.85 + float2(5.2, 1.3)));
        float c1 = fbmClouds(cloudUV + warp * 0.85);
        float c2 = fbmClouds(cloudUV * 2.1 + warp * 0.55 + float2(4.2, 9.1));
        float cloudThresh = lerp(0.50, 0.34, rain);
        float cloudDensity = smoothstep(cloudThresh, 0.80, c1 * 0.72 + c2 * 0.28);
        float cloudMask = cloudDensity * smoothstep(0.08, 0.34, elev) * (1.0 - smoothstep(0.82, 0.99, elev)) * lerp(0.56, 0.82, rain);

        float3 cloudShadow, cloudLit;
        if (tod == 1)
        {
            cloudShadow = float3(0.24, 0.16, 0.26);
            cloudLit    = lerp(float3(1.15, 0.52, 0.26), float3(1.95, 0.95, 0.42), pow(sunCos, 1.6));
        }
        else if (tod == 2)
        {
            cloudShadow = float3(0.015, 0.022, 0.045);
            cloudLit    = float3(0.09, 0.11, 0.17);
        }
        else
        {
            cloudShadow = lerp(float3(0.58, 0.69, 0.85), float3(0.22, 0.26, 0.32), rain);
            cloudLit    = lerp(float3(1.08, 1.07, 1.05), float3(1.36, 1.12, 0.84), pow(sunCos, 2.0));
            cloudLit    = lerp(cloudLit, float3(0.42, 0.46, 0.52), rain * 0.75);
        }
        float3 cloudCol = lerp(cloudShadow, cloudLit, smoothstep(0.42, 0.76, c1));
        sky = lerp(sky, cloudCol, cloudMask);
    }

    // Output linear HDR straight to RGBA16F (bloom + ACES filmic + sRGB handled in bloom_post.comp!)
    return float4(max(sky, float3(0.0, 0.0, 0.0)), 1.0);
}
