// Seedxel Phase 7 Directional Sun Shadow Map Shader (Static + GPU-Instanced)

struct InstanceData
{
    float4 posScale;  // xyz = world position, w = uniform scale
    float4 colorYaw;  // rgb = sRGB tint, w = yaw radians
};

struct SceneUniforms
{
    float4x4 viewProj;
    float4x4 lightViewProj;
    float4   sunDirAndMode;
    float4   camPosAndFog;
    float4   shadowParams; // x = enabled (0/1), y = bias, z = texelSize, w = strength
};

[[vk::binding(1, 0)]] StructuredBuffer<InstanceData> gInstances;
[[vk::binding(2, 0)]] ConstantBuffer<SceneUniforms> gScene;

struct VSInput
{
    [[vk::location(0)]] float3 pos    : POSITION;
    [[vk::location(1)]] float3 normal : NORMAL;
    [[vk::location(2)]] float3 color  : COLOR0;
};

[shader("vertex")]
float4 vertexMain(VSInput input) : SV_Position
{
    return mul(gScene.lightViewProj, float4(input.pos, 1.0));
}

[shader("vertex")]
float4 vertexInstancedMain(VSInput input, uint instId : SV_InstanceID) : SV_Position
{
    InstanceData inst = gInstances[instId];
    float s = inst.posScale.w;
    float c = cos(inst.colorYaw.w);
    float sn = sin(inst.colorYaw.w);
    float3 lp = input.pos * s;
    float3 wp = inst.posScale.xyz + float3(lp.x * c - lp.z * sn, lp.y, lp.x * sn + lp.z * c);
    return mul(gScene.lightViewProj, float4(wp, 1.0));
}
