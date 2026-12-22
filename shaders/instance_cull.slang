// Seedxel GPU instance culling: one pass sorts every instance into the visible list of each view (camera and
// shadow cascades) and level of detail, and counts them in VkDrawIndexedIndirectCommand records.

struct InstanceData
{
    float4 posYaw;   // xyz = world position, w = yaw radians
    float3 scale;    // local, applied before the tilt
    uint   prototype;
    float3 color;    // multiplies the vertex colour
    float  sway;     // 0 = rigid, 1 = bends fully in the wind
    float4 tilt;     // x = lean about local X, y = lean about local Z (radians)
};

struct Prototype
{
    float4 centerRadius;  // bounding sphere in local space
    uint   firstInstance;
    uint   lodCount;
    uint2  pad;
};

struct DrawIndexedIndirectCmd
{
    uint indexCount;
    uint instanceCount;
    uint firstIndex;
    int  vertexOffset;
    uint firstInstance;
};

static const uint kLods = 3;

struct CullUniforms
{
    float4 planes[24];     // 6 inward planes per view: camera, then the three cascades
    float4 camPosAndScale; // xyz = camera position, w = pixels covered by 1 m at a distance of 1 m
    uint   totalInstances;
    uint   prototypeCount;
    uint   viewCount;
    float  windReach;      // extra radius, as a fraction, for plants bent by the wind
};

[[vk::binding(0, 0)]] StructuredBuffer<InstanceData> inInstances;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> outVisible;
[[vk::binding(2, 0)]] RWStructuredBuffer<DrawIndexedIndirectCmd> outDraws;
[[vk::binding(3, 0)]] ConstantBuffer<CullUniforms> gCull;
[[vk::binding(4, 0)]] StructuredBuffer<Prototype> gPrototypes;

float3 rotateInstance(InstanceData inst, float3 v)
{
    float cx = cos(inst.tilt.x), sx = sin(inst.tilt.x);
    v = float3(v.x, v.y * cx - v.z * sx, v.y * sx + v.z * cx);
    float cz = cos(inst.tilt.y), sz = sin(inst.tilt.y);
    v = float3(v.x * cz - v.y * sz, v.x * sz + v.y * cz, v.z);
    float cy = cos(inst.posYaw.w), sy = sin(inst.posYaw.w);
    return float3(v.x * cy - v.z * sy, v.y, v.x * sy + v.z * cy);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * (65535u * 64u); // a dispatch is limited to 65535 groups per axis
    if (idx >= gCull.totalInstances)
        return;

    InstanceData inst = inInstances[idx];
    Prototype proto = gPrototypes[inst.prototype];
    float3 absScale = abs(inst.scale);
    float radius = proto.centerRadius.w * max(absScale.x, max(absScale.y, absScale.z)) * (1.0 + gCull.windReach * inst.sway);
    float3 center = inst.posYaw.xyz + rotateInstance(inst, proto.centerRadius.xyz * inst.scale);

    // The same level is used in every view, so that a plant and its shadow match.
    float pixels = radius * gCull.camPosAndScale.w / max(0.1, length(center - gCull.camPosAndScale.xyz));
    uint lod = (pixels > 90.0) ? 0u : ((pixels > 26.0) ? 1u : 2u);
    lod = min(lod, proto.lodCount - 1u);

    for (uint view = 0u; view < gCull.viewCount; ++view)
    {
        bool inside = true;
        for (uint p = 0u; p < 6u; ++p)
        {
            float4 plane = gCull.planes[view * 6u + p];
            if (dot(plane.xyz, center) + plane.w < -radius)
                inside = false;
        }
        if (!inside)
            continue;
        uint slot = (view * gCull.prototypeCount + inst.prototype) * kLods + lod;
        uint at = 0;
        InterlockedAdd(outDraws[slot].instanceCount, 1u, at);
        outVisible[(view * kLods + lod) * gCull.totalInstances + proto.firstInstance + at] = idx;
    }
}
