// Seedxel PBR Procedural Material 3D Vulkan Shader (Day/Sunset/Night, Rain Wetness Puddles, GGX, 5x5 PCF Shadows)

struct InstanceData
{
    float4 posYaw;   // xyz = world position, w = yaw radians
    float3 scale;    // local, applied before the tilt
    uint   prototype;
    float3 color;    // multiplies the vertex colour
    float  sway;     // 0 = rigid, 1 = bends fully in the wind
    float4 tilt;     // x = lean about local X, y = lean about local Z (radians)
};

struct SceneUniforms
{
    float4x4 viewProj;
    float4x4 lightViewProj;
    float4x4 invViewProj;
    float4   sunDirAndMode; // xyz = normalized sun/moon dir, w = mode (0=Lit, 1=Normal, 2=Depth)
    float4   camPosAndFog;  // xyz = camera world pos, w = fog distance
    float4   shadowParams;  // x = enabled (0/1), y = bias, z = texelSize, w = strength
    float4   envParams;     // x = time_of_day (0=Day, 1=Sunset, 2=Night), y = rain_wetness (0..1), z = exposure
    float4x4 lightViewProj0; // CSM Cascade 0 (Close)
    float4x4 lightViewProj1; // CSM Cascade 1 (Mid)
    float4   wind; // xy = direction in (x, z) times strength, z = time in seconds
};

[[vk::binding(0, 0)]] Sampler2D gShadowMap;
[[vk::binding(1, 0)]] StructuredBuffer<InstanceData> gInstances;
[[vk::binding(2, 0)]] ConstantBuffer<SceneUniforms> gScene;
[[vk::binding(3, 0)]] StructuredBuffer<uint> gVisible;

struct DrawPC
{
    uint cascadeIndex;
    uint firstVisible; // start of this draw's range in gVisible
};
[[vk::push_constant]] ConstantBuffer<DrawPC> gDraw;

float3 rotateInstance(InstanceData inst, float3 v)
{
    float cx = cos(inst.tilt.x), sx = sin(inst.tilt.x);
    v = float3(v.x, v.y * cx - v.z * sx, v.y * sx + v.z * cx);
    float cz = cos(inst.tilt.y), sz = sin(inst.tilt.y);
    v = float3(v.x * cz - v.y * sz, v.x * sz + v.y * cz, v.z);
    float cy = cos(inst.posYaw.w), sy = sin(inst.posYaw.w);
    return float3(v.x * cy - v.z * sy, v.y, v.x * sy + v.z * cy);
}

// The trunk base stays still and the top moves the most; every plant has its own phase.
float3 windOffset(InstanceData inst, float3 p)
{
    float strength = length(gScene.wind.xy) * inst.sway;
    if (strength < 1e-4)
        return float3(0.0, 0.0, 0.0);
    float2 dir = normalize(gScene.wind.xy);
    float t = gScene.wind.z;
    float h = max(0.0, p.y);
    float phase = dot(inst.posYaw.xz, float2(0.131, 0.173));
    float bend = min(strength * (0.65 + 0.35 * sin(t * 1.3 + phase)) * 0.06 * h * h / (h + 4.0), 0.45 * h);
    float flutter = strength * 0.05 * min(1.0, h * 0.25) * sin(t * 7.0 + phase * 3.0 + p.x * 2.1 + p.z * 2.7);
    float2 side = float2(-dir.y, dir.x);
    float2 xz = dir * bend + side * flutter;
    return float3(xz.x, -0.5 * bend * bend / max(1.0, h), xz.y);
}

float3 instanceWorldPos(InstanceData inst, float3 local)
{
    float3 p = rotateInstance(inst, local * inst.scale);
    return inst.posYaw.xyz + p + windOffset(inst, p);
}

struct VSInput
{
    [[vk::location(0)]] float3 pos    : POSITION;
    [[vk::location(1)]] float3 normal : NORMAL;
    [[vk::location(2)]] float3 color  : COLOR0;
    [[vk::location(3)]] float3 uvMat  : TEXCOORD0; // xy = material UV, z = matId
};

struct VSOutput
{
    float4 clipPos  : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 normal   : TEXCOORD1;
    float3 color    : TEXCOORD2;
    float4 lightPos : TEXCOORD3;
    float3 uvMat    : TEXCOORD4;
};

[shader("vertex")]
VSOutput vertexMain(VSInput input)
{
    VSOutput o;
    float4 wp = float4(input.pos, 1.0);
    o.clipPos = mul(gScene.viewProj, wp);
    o.worldPos = input.pos;
    o.normal = input.normal;
    o.color = input.color;
    o.lightPos = mul(gScene.lightViewProj, wp);
    o.uvMat = input.uvMat;
    return o;
}

[shader("vertex")]
VSOutput vertexInstancedMain(VSInput input)
{
    // Read directly: SV_InstanceID needs the DrawParameters capability and SV_VulkanInstanceID a recent slangc.
    uint instId = spirv_asm { result:$$uint = OpLoad builtin(InstanceIndex:uint) };
    InstanceData inst = gInstances[gVisible[gDraw.firstVisible + instId]];
    float3 wp3 = instanceWorldPos(inst, input.pos);
    float4 wp = float4(wp3, 1.0);

    VSOutput o;
    o.clipPos = mul(gScene.viewProj, wp);
    o.worldPos = wp3;
    o.normal = normalize(rotateInstance(inst, input.normal / max(abs(inst.scale), float3(1e-6, 1e-6, 1e-6))));
    o.color = input.color * inst.color;
    o.lightPos = mul(gScene.lightViewProj, wp);
    o.uvMat = input.uvMat;
    return o;
}

// --- Fast Procedural Noise Primitives ---
float hash21(float2 p)
{
    p = frac(p * float2(127.1, 311.7));
    p += dot(p, p + 34.53);
    return frac(p.x * p.y);
}

float vnoise2(float2 p)
{
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(hash21(i), hash21(i + float2(1, 0)), u.x),
                lerp(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), u.x), u.y);
}

float fbm2(float2 p)
{
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; ++i)
    {
        v += a * vnoise2(p);
        p = p * 2.03 + float2(17.1, 31.7);
        a *= 0.5;
    }
    return v;
}

float3 evalSkyEnv(float3 rd, float3 sunDir, int tod, float rain)
{
    float elev = clamp(rd.y, 0.0, 1.0);
    float3 zenith, midSky, horizon;
    if (tod == 1)
    {
        zenith  = float3(0.06, 0.09, 0.26);
        midSky  = float3(0.38, 0.20, 0.36);
        horizon = float3(1.05, 0.45, 0.18);
    }
    else if (tod == 2)
    {
        zenith  = float3(0.012, 0.022, 0.065);
        midSky  = float3(0.035, 0.065, 0.16);
        // Rich urban neon + golden streetlight sky reflection in wet roads & skyscraper glass at night!
        float neonHue = sin(rd.x * 5.0 + rd.z * 3.0) * 0.5 + 0.5;
        horizon = lerp(float3(0.55, 0.34, 0.14), float3(0.16, 0.42, 0.65), neonHue);
    }
    else
    {
        zenith  = float3(0.04, 0.15, 0.45);
        midSky  = float3(0.16, 0.40, 0.78);
        horizon = float3(0.56, 0.68, 0.82);
    }
    if (rain > 0.01 && tod != 2)
    {
        horizon = lerp(horizon, float3(0.34, 0.39, 0.46), rain * 0.55);
        midSky  = lerp(midSky,  float3(0.22, 0.26, 0.34), rain * 0.55);
    }
    float3 c = lerp(horizon, midSky, pow(elev, 0.42));
    c = lerp(c, zenith, pow(elev, 1.1));
    if (rd.y < 0.0)
        c = lerp(horizon * 0.55, float3(0.08, 0.10, 0.12), clamp(-rd.y * 3.0, 0.0, 1.0));
    float sc = max(dot(rd, sunDir), 0.0);
    float3 sunTint = (tod == 1) ? float3(1.6, 0.65, 0.22) : ((tod == 2) ? float3(0.28, 0.40, 0.65) : float3(1.2, 0.88, 0.52));
    c += sunTint * (pow(sc, 8.0) * 0.25 + pow(sc, 64.0) * 0.85) * (1.0 - rain * 0.6);
    return c;
}

// Roughness-Convolved Physical Atmospheric Sky IBL (Rayleigh + Mie Solar Aureole + Cloud Bounce)
float3 evalSkyIBL(float3 rd, float3 sunDir, float roughness, int tod, float rain)
{
    float3 base = evalSkyEnv(rd, sunDir, tod, rain);
    // Add subtle sunlit cloud scatter band in upper hemisphere for realistic glass & water reflections
    if (rd.y > 0.04)
    {
        float2 cuv = rd.xz / max(0.14, rd.y + 0.12) * 1.15;
        float cl = smoothstep(0.46, 0.78, fbm2(cuv)) * (1.0 - roughness * 0.85);
        float3 clCol = (tod == 1) ? float3(1.15, 0.56, 0.30) : ((tod == 2) ? float3(0.08, 0.11, 0.20) : float3(0.95, 0.97, 1.02));
        base = lerp(base, clCol, cl * 0.42 * (1.0 - rain * 0.4));
    }
    // Convolve specular lobe energy smoothly with surface roughness
    float3 hemiAvg = evalSkyEnv(normalize(float3(rd.x * 0.25, max(0.35, rd.y), rd.z * 0.25)), sunDir, tod, rain);
    return lerp(base, hemiAvg, roughness * roughness * 0.82);
}

// 3-Cascade CSM Atlas (4096x4096 -> 3x 2048x2048 Quadrants) + 5x5 Soft PCF Filter!
float sampleShadowQuadrant(float3 proj, float2 quadOffset, float ndl, float biasScale)
{
    float2 uvLocal = clamp(proj.xy * 0.5 + 0.5, float2(0.004, 0.004), float2(0.996, 0.996));
    float2 uvAtlas = quadOffset + uvLocal * 0.5;
    float2 qMin = quadOffset + float2(0.002, 0.002);
    float2 qMax = quadOffset + float2(0.498, 0.498);

    float bias = max(gScene.shadowParams.y * biasScale * (1.0 - ndl), gScene.shadowParams.y * biasScale * 0.26);
    float texel = gScene.shadowParams.z;
    float lit = 0.0;

    [unroll]
    for (int dy = -2; dy <= 2; ++dy)
    {
        [unroll]
        for (int dx = -2; dx <= 2; ++dx)
        {
            float2 suv = clamp(uvAtlas + float2(dx, dy) * texel * 1.12, qMin, qMax);
            float mapD = gShadowMap.Sample(suv).r;
            lit += (proj.z - bias <= mapD) ? 1.0 : 0.0;
        }
    }
    lit *= (1.0 / 25.0);
    return lerp(1.0 - gScene.shadowParams.w, 1.0, lit);
}

float sampleShadowCSM(float3 worldPos, float ndl)
{
    if (gScene.shadowParams.x < 0.5)
        return 1.0;

    float4 wp = float4(worldPos, 1.0);
    // Cascade 0: Razor-sharp Close City Core (top-left quadrant [0..0.5, 0..0.5])
    float4 lp0 = mul(gScene.lightViewProj0, wp);
    float3 p0 = lp0.xyz / max(1e-5, lp0.w);
    if (abs(p0.x) < 0.94 && abs(p0.y) < 0.94 && p0.z > 0.0 && p0.z < 1.0)
        return sampleShadowQuadrant(p0, float2(0.0, 0.0), ndl, 0.72);

    // Cascade 1: Mid Metropolis (top-right quadrant [0.5..1.0, 0..0.5])
    float4 lp1 = mul(gScene.lightViewProj1, wp);
    float3 p1 = lp1.xyz / max(1e-5, lp1.w);
    if (abs(p1.x) < 0.94 && abs(p1.y) < 0.94 && p1.z > 0.0 && p1.z < 1.0)
        return sampleShadowQuadrant(p1, float2(0.5, 0.0), ndl, 1.05);

    // Cascade 2: Wide Full-World Terrain & Mountains (bottom-left quadrant [0..0.5, 0.5..1.0])
    float4 lp2 = mul(gScene.lightViewProj, wp);
    float3 p2 = lp2.xyz / max(1e-5, lp2.w);
    if (abs(p2.x) < 0.98 && abs(p2.y) < 0.98 && p2.z > 0.0 && p2.z < 1.0)
        return sampleShadowQuadrant(p2, float2(0.0, 0.5), ndl, 1.45);

    return 1.0;
}

// GGX Microfacet Specular BRDF
float3 evalGGXSpec(float3 N, float3 V, float3 L, float roughness, float3 F0)
{
    float3 H = normalize(L + V);
    float ndh = max(dot(N, H), 0.0);
    float ndv = max(dot(N, V), 0.001);
    float ndl = max(dot(N, L), 0.001);
    float vdh = max(dot(V, H), 0.0);

    float a = max(0.04, roughness * roughness);
    float a2 = a * a;
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * denom * denom + 1e-5);
    float k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
    float3 F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
    return (D * G * F) / (4.0 * ndv * ndl + 1e-4);
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target0
{
    float3 N = normalize(input.normal);
    int mode = int(gScene.sunDirAndMode.w + 0.5);
    if (mode == 1)
        return float4(N * 0.5 + 0.5, 1.0);

    float3 camPos = gScene.camPosAndFog.xyz;
    float fogDist = max(20.0, gScene.camPosAndFog.w);
    float dist = length(input.worldPos - camPos);
    if (mode == 2)
    {
        float d = clamp(dist / fogDist, 0.0, 1.0);
        return float4(1.0 - d, 1.0 - d * 0.85, 1.0 - d * 0.4, 1.0);
    }

    int tod = int(gScene.envParams.x + 0.5);
    float rain = clamp(gScene.envParams.y, 0.0, 1.0);
    float isNight = (tod == 2) ? 1.0 : 0.0;
    float isSunset = (tod == 1) ? 1.0 : 0.0;

    float3 L = normalize(gScene.sunDirAndMode.xyz);
    float3 V = normalize(camPos - input.worldPos);
    int matId = int(input.uvMat.z + 0.5);
    float2 uv = input.uvMat.xy;

    float3 albedo = pow(clamp(input.color, 0.0, 1.0), float3(2.2, 2.2, 2.2));
    float roughness = 0.84;
    float metallic = 0.0;
    float3 emissive = float3(0.0, 0.0, 0.0);
    float ao = 1.0;
    float envReflStrength = 0.03;
    float sssWrap = 0.0;

    // =========================================================================
    // Material-Specific Procedural PBR Surface Synthesis
    // =========================================================================
    if (matId == 0)
    {
        // TERRAIN: Geological rock strata, granite cliffs, meadow/soil & sparkling alpine snow
        float macro = fbm2(input.worldPos.xz * 0.016);
        float micro = fbm2(input.worldPos.xz * 0.16);
        float strata = sin(input.worldPos.y * 0.65 + macro * 6.0) * 0.5 + 0.5;
        float cliff = smoothstep(0.84, 0.50, N.y);

        float3 granite = lerp(float3(0.055, 0.058, 0.065), float3(0.16, 0.15, 0.14), strata * 0.60 + micro * 0.40);
        albedo = lerp(albedo * (0.76 + 0.44 * macro) * (0.86 + 0.28 * micro), granite, cliff * 0.92);

        float nx = (fbm2(input.worldPos.xz * 0.25 + float2(0.5, 0.0)) - 0.5) * (0.14 + 0.34 * cliff);
        float nz = (fbm2(input.worldPos.xz * 0.25 + float2(0.0, 0.5)) - 0.5) * (0.14 + 0.34 * cliff);
        N = normalize(N + float3(nx, 0.0, nz));

        float snowDetect = smoothstep(0.52, 0.78, dot(albedo, float3(0.33, 0.33, 0.33)));
        float sparkle = pow(hash21(floor(input.worldPos.xz * 2.4)), 14.0) * snowDetect * (1.0 - isNight * 0.7);
        roughness = lerp(0.90, 0.28, snowDetect);
        envReflStrength = lerp(0.03, 0.14, snowDetect);
        emissive = float3(0.85, 0.92, 1.0) * (sparkle * 0.45);
        ao = lerp(0.72, 1.0, clamp(N.y * 0.82 + micro * 0.32, 0.0, 1.0));
    }
    else if (matId == 1)
    {
        // 3D PAVED ASPHALT ROAD + RAIN WET PUDDLE MIRROR REFLECTIONS!
        float grain = fbm2(input.worldPos.xz * 1.6);
        float wear = fbm2(input.worldPos.xz * 0.09);
        float tireTrack = exp(-pow((abs(uv.x - 0.5) - 0.22) * 8.0, 2.0));
        albedo = float3(0.026, 0.029, 0.036) * (0.76 + 0.48 * grain) * (0.88 + 0.24 * wear) * (1.0 - 0.18 * tireTrack);
        roughness = 0.72 - 0.18 * tireTrack;

        float distCenter = abs(uv.x - 0.5);
        float dash = step(0.42, frac(uv.y * 0.15));
        float centerLine = (1.0 - smoothstep(0.011, 0.020, distCenter)) * dash;
        float edgeLines = smoothstep(0.415, 0.432, distCenter) * (1.0 - smoothstep(0.452, 0.470, distCenter));
        albedo = lerp(albedo, float3(0.76, 0.62, 0.16), centerLine * 0.88);
        albedo = lerp(albedo, float3(0.74, 0.75, 0.78), edgeLines * 0.82);

        // Night warm streetlight glow pools along asphalt boulevards!
        if (isNight > 0.5)
        {
            float lampPool = pow(0.5 + 0.5 * sin(uv.y * 0.35), 4.0) * (0.55 + 0.45 * rain);
            emissive += float3(0.22, 0.15, 0.06) * lampPool;
        }
    }
    else if (matId == 2)
    {
        // CONCRETE SIDEWALK, PLAZA PAVERS & RETAINING WALLS
        float grain = fbm2(input.worldPos.xz * 0.85);
        float2 slab = abs(frac(uv * 0.42) - 0.5);
        float joint = smoothstep(0.44, 0.492, max(slab.x, slab.y));
        albedo = albedo * (0.84 + 0.30 * grain) * (1.0 - 0.38 * joint);
        roughness = 0.85;
        ao = lerp(0.78, 1.0, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
        if (isNight > 0.5)
        {
            emissive += float3(0.04, 0.032, 0.022) * (0.5 + 0.5 * rain);
        }
    }
    else if (matId == 3 || matId == 4)
    {
        // ARCHITECTURAL BUILDING FACADES (3 = Limestone/Brick/Haussmann, 4 = Modern Glass Skyscraper)
        float isGlassTower = (matId == 4) ? 1.0 : 0.0;
        float floorH = 3.2;
        float bayW = isGlassTower > 0.5 ? 2.2 : 3.2;

        float floorIdx = floor(uv.y / floorH);
        float bayIdx = floor(uv.x / bayW);
        float fy = frac(uv.y / floorH);
        float fx = frac(uv.x / bayW);

        float bldgHash = hash21(floor(input.worldPos.xz * 0.04));
        float cellRand = hash21(float2(bayIdx * 13.7 + bldgHash * 97.0, floorIdx * 7.3 + bldgHash * 53.0));
        float tempRand = hash21(float2(bayIdx * 3.1 + floorIdx * 11.7, bldgHash * 41.0));
        float grain = fbm2(uv * 1.9);

        // Multi-temperature interior office / apartment lights (warm gold, cozy amber, cool daylight office!)
        float3 litTint = (tempRand > 0.65) ? float3(0.85, 0.94, 1.12)
                       : ((tempRand > 0.25) ? float3(1.15, 0.82, 0.42) : float3(1.25, 0.62, 0.24));

        // Procedural Interior Room Depth (ceiling light strip + Venetian blinds + lower furniture silhouette!)
        float roomDepth = lerp(0.42, 1.18, smoothstep(0.24, 0.78, fy)) * lerp(0.74, 1.12, fx);
        float hasBlinds = step(0.58, tempRand);
        float blindSlats = lerp(1.0, 0.55 + 0.45 * step(0.42, frac(fy * 11.0)), hasBlinds * smoothstep(0.42, 0.85, fy));
        float roomDetail = roomDepth * blindSlats;

        if (isGlassTower > 0.5)
        {
            float isMullionX = step(0.89, fx) + step(fx, 0.07);
            float isSpandrel = step(fy, 0.20) + step(0.95, fy);
            float isFrame = clamp(isMullionX + isSpandrel, 0.0, 1.0);

            float3 deepGlass = albedo * lerp(float3(0.08, 0.14, 0.22), float3(0.18, 0.26, 0.34), cellRand);
            float3 frameCol = float3(0.05, 0.055, 0.068) * (0.85 + 0.3 * grain);
            albedo = lerp(deepGlass, frameCol, isFrame);
            roughness = lerp(0.07, 0.48, isFrame);
            metallic = lerp(0.25, 0.72, isFrame);
            envReflStrength = lerp(0.58, 0.12, isFrame);

            float litThresh = (isNight > 0.5) ? 0.40 : ((isSunset > 0.5) ? 0.56 : 0.72);
            float litPower  = (isNight > 0.5) ? 1.85 : ((isSunset > 0.5) ? 0.88 : 0.30);
            float litOffice = step(litThresh, cellRand) * (1.0 - isFrame) * smoothstep(0.20, 0.68, fy);
            emissive = litTint * (litOffice * litPower * roomDetail);
        }
        else
        {
            float isGround = step(uv.y, floorH * 1.02);
            float winMarginX = isGround > 0.5 ? 0.13 : 0.21;
            float winBot = isGround > 0.5 ? 0.10 : 0.26;
            float winTop = isGround > 0.5 ? 0.85 : 0.82;
            float inWin = step(winMarginX, fx) * step(fx, 1.0 - winMarginX) * step(winBot, fy) * step(fy, winTop);
            float winFrame = (step(winMarginX - 0.05, fx) * step(fx, 1.0 - winMarginX + 0.05) *
                              step(winBot - 0.05, fy) * step(fy, winTop + 0.05)) * (1.0 - inWin);
            float isCornice = step(0.91, fy);

            float courses = 0.92 + 0.08 * sin(uv.y * 16.0);
            float3 wallCol = albedo * (0.84 + 0.28 * grain) * courses;
            if (isGround > 0.5) wallCol *= 0.62;
            if (isCornice > 0.5) wallCol *= 1.18;
            wallCol = lerp(wallCol, wallCol * 0.58, winFrame);

            float3 winInterior = lerp(float3(0.02, 0.035, 0.06), float3(0.09, 0.11, 0.14), cellRand);
            albedo = lerp(wallCol, winInterior, inWin);
            roughness = lerp(0.84, 0.09, inWin);
            envReflStrength = lerp(0.03, 0.48, inWin);

            float litThresh = (isNight > 0.5) ? (isGround > 0.5 ? 0.24 : 0.46) : ((isSunset > 0.5) ? 0.58 : 0.74);
            float litPower  = (isNight > 0.5) ? (isGround > 0.5 ? 2.45 : 1.55) : ((isSunset > 0.5) ? 0.80 : (isGround > 0.5 ? 0.42 : 0.22));
            float warmWindow = step(litThresh, cellRand) * inWin;
            emissive = litTint * (warmWindow * litPower * roomDetail);
        }
        ao = lerp(0.62, 1.0, smoothstep(0.0, 5.0, uv.y));
    }
    else if (matId == 5)
    {
        float tileRow = sin(uv.y * 14.0) * 0.5 + 0.5;
        float tileCol = sin(uv.x * 10.0) * 0.5 + 0.5;
        float grain = fbm2(input.worldPos.xz * 0.9);
        albedo = albedo * (0.78 + 0.26 * tileRow * tileCol) * (0.85 + 0.28 * grain);
        roughness = 0.74;
    }
    else if (matId == 6)
    {
        // 3D ALPINE WATER / FOUNTAIN SURFACE
        float2 wp = input.worldPos.xz;
        float w1 = fbm2(wp * 0.32);
        float w2 = fbm2(wp * 0.74 + float2(11.3, 5.7));
        float wx = (w1 - 0.5) * 0.075 + (w2 - 0.5) * 0.045;
        float wz = (fbm2(wp * 0.35 + float2(4.2, 9.1)) - 0.5) * 0.075;
        N = normalize(float3(wx, 1.0, wz));

        float waterDepth = clamp(uv.x, 0.0, 1.0);
        float3 shallowCol = float3(0.025, 0.22, 0.26);
        float3 deepCol = float3(0.010, 0.055, 0.14);
        albedo = lerp(shallowCol, deepCol, pow(waterDepth, 0.55));

        float foam = (1.0 - smoothstep(0.02, 0.16, waterDepth)) * smoothstep(0.38, 0.70, w2);
        albedo = lerp(albedo, float3(0.80, 0.88, 0.94), foam * 0.78);
        roughness = lerp(0.04, 0.52, foam);
        envReflStrength = lerp(0.84, 0.12, foam);
    }
    else if (matId == 7)
    {
        float leaf = fbm2(input.worldPos.xz * 0.9 + input.worldPos.y * 0.6);
        albedo *= (0.68 + 0.58 * leaf);
        roughness = 0.84;
        sssWrap = 0.40;
        ao = lerp(0.58, 1.0, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
    }
    else if (matId == 9)
    {
        // WARM STREETLAMP LANTERN / HEADLIGHT / FOUNTAIN SPOTLIGHT EMISSIVE
        float boost = (isNight > 0.5) ? 2.4 : ((isSunset > 0.5) ? 1.5 : 1.0);
        albedo = float3(1.0, 0.88, 0.62);
        emissive = float3(3.0, 2.2, 1.15) * boost;
        roughness = 0.2;
    }
    else if (matId == 10)
    {
        float grain = fbm2(input.worldPos.xz * 1.6);
        float wear = fbm2(input.worldPos.xz * 0.10);
        albedo = albedo * (0.78 + 0.42 * grain) * (0.88 + 0.24 * wear);
        roughness = 0.70;
    }
    else if (matId == 11)
    {
        roughness = 0.20;
        metallic = 0.52;
        envReflStrength = 0.48;
    }
    else if (matId == 12)
    {
        float boost = (isNight > 0.5) ? 2.6 : ((isSunset > 0.5) ? 1.6 : 1.0);
        emissive = albedo * (2.8 * boost);
        roughness = 0.25;
    }
    else if (matId == 13)
    {
        // INTERIOR SURFACES: uv.x = light received from the lamp of the room
        float grain = fbm2(input.worldPos.xz * 2.3 + input.worldPos.y);
        albedo *= 0.92 + 0.14 * grain;
        roughness = 0.80;
        float lampPower = (isNight > 0.5) ? 2.6 : ((isSunset > 0.5) ? 1.1 : 0.22);
        emissive = albedo * float3(1.18, 0.86, 0.52) * (uv.x * lampPower);
    }
    else if (matId == 14)
    {
        roughness = 0.62;
    }
    else
    {
        // SDF CLIFF ARCH / RUINS (matId = 8)
        float nXY = fbm2(input.worldPos.xy * 0.26);
        float nZY = fbm2(input.worldPos.zy * 0.26 + float2(7.3, 2.1));
        float nXZ = fbm2(input.worldPos.xz * 0.30);
        float3 wBlend = abs(N);
        wBlend /= max(1e-4, wBlend.x + wBlend.y + wBlend.z);
        float tri = nZY * wBlend.x + nXZ * wBlend.y + nXY * wBlend.z;
        float fine = fbm2(input.worldPos.xz * 1.35 + input.worldPos.y * 0.85);
        float strata1 = fbm2(float2(input.worldPos.y * 0.55 + tri * 2.4, tri * 1.5));
        float strata2 = sin(input.worldPos.y * 1.15 + tri * 4.5) * 0.5 + 0.5;
        float rockVar = strata1 * 0.58 + strata2 * 0.22 + fine * 0.20;

        float3 darkRock = albedo * float3(0.64, 0.58, 0.52);
        float3 lightRock = albedo * float3(1.14, 1.06, 0.96);
        albedo = lerp(darkRock, lightRock, smoothstep(0.24, 0.78, rockVar));

        float mossMask = smoothstep(0.72, 0.90, N.y) * smoothstep(0.42, 0.72, nXZ);
        albedo = lerp(albedo, float3(0.11, 0.19, 0.08), mossMask * 0.65);

        float3 bump = float3(nZY - 0.5, (strata1 - 0.5) * 0.7, nXY - 0.5) * 0.32;
        N = normalize(N + bump);
        roughness = 0.88;
        ao = lerp(0.62, 1.0, rockVar * 0.65 + 0.35);
    }

    // =========================================================================
    // Rain Wetness & Mirror Puddle Reflections (Strictly on Urban Paved Surfaces!)
    // =========================================================================
    bool isImperviousPaved = (matId == 1 || matId == 2 || matId == 5 || matId == 10);
    if (rain > 0.01 && N.y > 0.65 && isImperviousPaved)
    {
        float puddleNoise = fbm2(input.worldPos.xz * 0.09);
        float puddle = smoothstep(0.56 - rain * 0.32, 0.72 - rain * 0.24, puddleNoise) * rain;
        float damp = rain * 0.65;
        albedo *= lerp(1.0, 0.52, max(damp * 0.6, puddle));
        roughness = lerp(roughness, 0.05, max(damp * 0.55, puddle));
        envReflStrength = max(envReflStrength, lerp(0.26 * rain, 0.86, puddle));
        if (puddle > 0.25)
        {
            N = normalize(lerp(N, float3(0.0, 1.0, 0.0), puddle * 0.85));
        }
    }
    else if (rain > 0.01 && matId == 0)
    {
        // Grass & soil hills simply darken naturally with moisture (no mirror sky sheen!)
        albedo *= lerp(1.0, 0.72, rain);
    }

    // =========================================================================
    // Physically-Based Lighting (Day / Golden Sunset / Starry Night + 5x5 PCF)
    // =========================================================================
    float ndl = max(dot(N, L), 0.0);
    float ndv = max(dot(N, V), 0.001);
    float shadow = sampleShadowCSM(input.worldPos, ndl);

    float3 sunColor, skyUp, groundBounce, fogCol;
    if (tod == 1)
    {
        // DRAMATIC GOLDEN HOUR / SUNSET
        sunColor     = float3(3.35, 1.52, 0.62) * (1.0 - rain * 0.45);
        skyUp        = float3(0.28, 0.22, 0.44);
        groundBounce = float3(0.18, 0.11, 0.08);
        fogCol       = float3(0.88, 0.48, 0.28);
    }
    else if (tod == 2)
    {
        // STARRY NIGHT CITY (Cool silver moonlight + warm urban sky bounce)
        sunColor     = float3(0.24, 0.36, 0.62) * (1.0 - rain * 0.35);
        skyUp        = float3(0.045, 0.075, 0.18);
        groundBounce = float3(0.075, 0.055, 0.035);
        fogCol       = float3(0.038, 0.048, 0.095);
    }
    else
    {
        // CRISP ALPINE DAYLIGHT
        sunColor     = float3(2.85, 2.34, 1.72) * (1.0 - rain * 0.42);
        skyUp        = lerp(float3(0.20, 0.44, 0.84), float3(0.26, 0.30, 0.38), rain * 0.65);
        groundBounce = float3(0.13, 0.12, 0.10);
        fogCol       = lerp(float3(0.56, 0.69, 0.85), float3(0.32, 0.37, 0.44), rain * 0.72);
    }

    float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    float3 diffuseCol = albedo * (1.0 - metallic);
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);

    float3 ambient = diffuseCol * lerp(groundBounce, skyUp, hemi) * (0.38 * ao);
    float3 directDiff = diffuseCol * sunColor * (ndl * 0.96 * shadow);
    float3 backScatter = diffuseCol * sunColor * (max(0.0, dot(-N, L)) * sssWrap * 0.50 * shadow);
    float3 directSpec = evalGGXSpec(N, V, L, roughness, F0) * sunColor * (ndl * shadow);

    float3 R = reflect(-V, N);
    float fresnel = pow(1.0 - ndv, 4.0);
    float3 envRefl = evalSkyIBL(R, L, roughness, tod, rain) * lerp(envReflStrength * 0.32, envReflStrength, fresnel);
    float3 iblIrr = evalSkyIBL(N, L, 0.92, tod, rain);
    ambient = lerp(ambient, diffuseCol * iblIrr * (0.34 * ao), 0.35);

    float3 lit = ambient + directDiff + backScatter + directSpec + envRefl + emissive;

    // Far-distance atmospheric perspective
    float fogStart = fogDist * (0.45 - rain * 0.18);
    float fogRange = max(120.0, fogDist * (2.6 - rain * 0.85));
    float fogRaw = clamp((dist - fogStart) / fogRange, 0.0, 1.0);
    float fogFactor = clamp(pow(fogRaw, 1.45) * (0.44 + rain * 0.20), 0.0, 0.62);
    float3 finalCol = lerp(lit, fogCol, fogFactor);

    // Output raw linear HDR to RGBA16F (bloom + cinematic vignette + ACES + sRGB handled in bloom_post.comp!)
    return float4(max(finalCol, float3(0.0, 0.0, 0.0)), 1.0);
}
