// Seedxel 3-Cascade CSM Directional Sun Shadow Map Shader (Static + GPU-Instanced)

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
    float4   sunDirAndMode;
    float4   camPosAndFog;
    float4   shadowParams;
    float4   envParams; // x = time_of_day (0=Day,1=Sunset,2=Night), y = rain_wetness, z = exposure, w = reserved
    float4x4 lightViewProj0; // CSM Cascade 0 (Close City Core)
    float4x4 lightViewProj1; // CSM Cascade 1 (Mid Metropolis)
    float4   wind; // xy = direction in (x, z) times strength, z = time in seconds
};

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
    [[vk::location(0)]] float3 pos   : POSITION;
    [[vk::location(1)]] float3 nrm   : NORMAL;
    [[vk::location(2)]] float3 color : COLOR0;
    [[vk::location(3)]] float3 uvMat : TEXCOORD0;
};

float4x4 activeLightVP()
{
    if (gDraw.cascadeIndex == 0) return gScene.lightViewProj0;
    if (gDraw.cascadeIndex == 1) return gScene.lightViewProj1;
    return gScene.lightViewProj;
}

[shader("vertex")]
float4 vertexMain(VSInput input) : SV_Position
{
    return mul(activeLightVP(), float4(input.pos, 1.0));
}

[shader("vertex")]
float4 vertexInstancedMain(VSInput input) : SV_Position
{
    // Read directly: SV_InstanceID needs the DrawParameters capability and SV_VulkanInstanceID a recent slangc.
    uint instId = spirv_asm { result:$$uint = OpLoad builtin(InstanceIndex:uint) };
    InstanceData inst = gInstances[gVisible[gDraw.firstVisible + instId]];
    return mul(activeLightVP(), float4(instanceWorldPos(inst, input.pos), 1.0));
}
