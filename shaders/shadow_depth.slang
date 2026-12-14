// Seedxel 3-Cascade CSM Directional Sun Shadow Map Shader (Static + GPU-Instanced)

struct InstanceData
{
    float4 posScale;  // xyz = world position, w = uniform scale
    float4 colorYaw;  // rgb = sRGB tint, w = yaw radians
};

struct SceneUniforms
{
    float4x4 viewProj;
    float4x4 lightViewProj;
    float4x4 invViewProj;
    float4   sunDirAndMode;
    float4   camPosAndFog;
    float4   shadowParams;
    float4   envParams; // x = time_of_day (0=Day,1=Sunset,2=Night), y = rain_wetness, z = exposure, w = reserved
    float4x4 lightViewProj0; // CSM Cascade 0 (Close City Core)
    float4x4 lightViewProj1; // CSM Cascade 1 (Mid Metropolis)
};

struct ShadowPC
{
    uint cascadeIndex;
};

[[vk::push_constant]] ConstantBuffer<ShadowPC> gShadowPC;
[[vk::binding(1, 0)]] StructuredBuffer<InstanceData> gInstances;
[[vk::binding(2, 0)]] ConstantBuffer<SceneUniforms> gScene;

struct VSInput
{
    [[vk::location(0)]] float3 pos   : POSITION;
    [[vk::location(1)]] float3 nrm   : NORMAL;
    [[vk::location(2)]] float3 color : COLOR0;
    [[vk::location(3)]] float3 uvMat : TEXCOORD0;
};

float4x4 activeLightVP()
{
    if (gShadowPC.cascadeIndex == 0) return gScene.lightViewProj0;
    if (gShadowPC.cascadeIndex == 1) return gScene.lightViewProj1;
    return gScene.lightViewProj;
}

[shader("vertex")]
float4 vertexMain(VSInput input) : SV_Position
{
    return mul(activeLightVP(), float4(input.pos, 1.0));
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
    return mul(activeLightVP(), float4(wp, 1.0));
}
