// Seedxel Phase 7 3D Vulkan Viewport Shader (PCF Directional Shadows + GPU-Indirect Instancing)

struct InstanceData
{
    float4 posScale;  // xyz = world position, w = uniform scale
    float4 colorYaw;  // rgb = sRGB tint, w = yaw radians
};

struct SceneUniforms
{
    float4x4 viewProj;
    float4x4 lightViewProj;
    float4   sunDirAndMode; // xyz = normalized sun dir, w = mode (0=Lit, 1=Normal, 2=Depth)
    float4   camPosAndFog;  // xyz = camera world pos, w = fog distance
    float4   shadowParams;  // x = enabled (0/1), y = bias, z = texelSize, w = strength
};

[[vk::binding(0, 0)]] Sampler2D gShadowMap;
[[vk::binding(1, 0)]] StructuredBuffer<InstanceData> gInstances;
[[vk::binding(2, 0)]] ConstantBuffer<SceneUniforms> gScene;

struct VSInput
{
    [[vk::location(0)]] float3 pos    : POSITION;
    [[vk::location(1)]] float3 normal : NORMAL;
    [[vk::location(2)]] float3 color  : COLOR0;
};

struct VSOutput
{
    float4 clipPos  : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 normal   : TEXCOORD1;
    float3 color    : TEXCOORD2;
    float4 lightPos : TEXCOORD3;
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
    return o;
}

[shader("vertex")]
VSOutput vertexInstancedMain(VSInput input, uint instId : SV_InstanceID)
{
    InstanceData inst = gInstances[instId];
    float s = inst.posScale.w;
    float c = cos(inst.colorYaw.w);
    float sn = sin(inst.colorYaw.w);

    float3 lp = input.pos * s;
    float3 wp3 = inst.posScale.xyz + float3(lp.x * c - lp.z * sn, lp.y, lp.x * sn + lp.z * c);
    float3 wn = normalize(float3(input.normal.x * c - input.normal.z * sn, input.normal.y, input.normal.x * sn + input.normal.z * c));

    VSOutput o;
    float4 wp = float4(wp3, 1.0);
    o.clipPos = mul(gScene.viewProj, wp);
    o.worldPos = wp3;
    o.normal = wn;
    o.color = input.color * inst.colorYaw.rgb;
    o.lightPos = mul(gScene.lightViewProj, wp);
    return o;
}

float sampleShadowPCF(float4 lightPos, float ndl)
{
    if (gScene.shadowParams.x < 0.5)
        return 1.0;

    float3 proj = lightPos.xyz / max(1e-5, lightPos.w);
    float2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || proj.z < 0.0 || proj.z > 1.0)
        return 1.0;

    float bias = max(gScene.shadowParams.y * (1.0 - ndl), gScene.shadowParams.y * 0.35);
    float texel = gScene.shadowParams.z;
    float lit = 0.0;

    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            float mapD = gShadowMap.Sample(uv + float2(dx, dy) * texel).r;
            lit += (proj.z - bias <= mapD) ? 1.0 : 0.0;
        }
    }
    lit *= (1.0 / 9.0);
    return lerp(1.0 - gScene.shadowParams.w, 1.0, lit);
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target0
{
    float3 N = normalize(input.normal);
    int mode = int(gScene.sunDirAndMode.w + 0.5);

    if (mode == 1)
    {
        return float4(N * 0.5 + 0.5, 1.0);
    }

    float3 camPos = gScene.camPosAndFog.xyz;
    float fogDist = max(10.0, gScene.camPosAndFog.w);
    float dist = length(input.worldPos - camPos);

    if (mode == 2)
    {
        float d = clamp(dist / fogDist, 0.0, 1.0);
        return float4(1.0 - d, 1.0 - d * 0.85, 1.0 - d * 0.4, 1.0);
    }

    float3 L = normalize(gScene.sunDirAndMode.xyz);
    float3 V = normalize(camPos - input.worldPos);
    float3 H = normalize(L + V);

    float ndl = max(dot(N, L), 0.0);
    float ndh = max(dot(N, H), 0.0);
    float shadow = sampleShadowPCF(input.lightPos, ndl);

    // Convert sRGB vertex albedo to linear space before physically-motivated lighting
    float3 albedo = pow(clamp(input.color, 0.0, 1.0), float3(2.2, 2.2, 2.2));

    // Hemisphere sky/ground GI + warm sunlight modulated by 3x3 PCF shadow map
    float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    float3 skyColor = float3(0.28, 0.48, 0.82);
    float3 groundColor = float3(0.14, 0.12, 0.10);
    float3 sunColor = float3(1.75, 1.58, 1.34);

    float3 ambient = lerp(groundColor, skyColor, hemi) * 0.36;
    float3 diffuse = sunColor * (ndl * 0.96 * shadow);
    float3 spec = sunColor * (pow(ndh, 40.0) * 0.08 * ndl * shadow);

    float3 lit = albedo * (ambient + diffuse) + spec;

    // Gentle atmospheric distance fog
    float fogFactor = clamp(1.0 - exp(-pow(dist / (fogDist * 1.45), 1.8)), 0.0, 0.52);
    float3 fogColor = float3(0.26, 0.44, 0.70);
    float3 finalCol = lerp(lit, fogColor, fogFactor);

    // ACES filmic curve + single sRGB gamma encode
    finalCol = (finalCol * (2.51 * finalCol + 0.03)) / (finalCol * (2.43 * finalCol + 0.59) + 0.14);
    finalCol = pow(clamp(finalCol, 0.0, 1.0), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
    return float4(finalCol, 1.0);
}
