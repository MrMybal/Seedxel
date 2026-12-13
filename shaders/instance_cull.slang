// Seedxel Phase 7 GPU Compute Frustum Culling -> VkDrawIndexedIndirectCommand

struct InstanceData
{
    float4 posScale;  // xyz = world position, w = uniform scale
    float4 colorYaw;  // rgb = sRGB tint, w = yaw radians
};

struct DrawIndexedIndirectCmd
{
    uint indexCount;
    uint instanceCount;
    uint firstIndex;
    int  vertexOffset;
    uint firstInstance;
};

struct CullUniforms
{
    float4 planes[6];    // Normalized inward-pointing frustum planes (ax+by+cz+d >= 0 inside)
    float4 camPosAndMax; // xyz = camera world pos, w = max draw distance
    uint   totalInstances;
    uint   meshIndexCount;
    float  boundingRadius;
    uint   pad0;
};

[[vk::binding(0, 0)]] StructuredBuffer<InstanceData> inInstances;
[[vk::binding(1, 0)]] RWStructuredBuffer<InstanceData> outVisibleInstances;
[[vk::binding(2, 0)]] RWStructuredBuffer<DrawIndexedIndirectCmd> outDrawCmd;
[[vk::binding(3, 0)]] ConstantBuffer<CullUniforms> gCull;

[shader("compute")]
[numthreads(64, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= gCull.totalInstances)
        return;

    InstanceData inst = inInstances[idx];
    float3 center = inst.posScale.xyz + float3(0.0, gCull.boundingRadius * inst.posScale.w * 0.5, 0.0);
    float radius = max(1.0, gCull.boundingRadius * inst.posScale.w);

    // Distance cull
    float dist = length(center - gCull.camPosAndMax.xyz);
    if (dist > gCull.camPosAndMax.w + radius)
        return;

    // 6-plane frustum sphere test
    [unroll]
    for (int p = 0; p < 6; ++p)
    {
        float d = dot(gCull.planes[p].xyz, center) + gCull.planes[p].w;
        if (d < -radius)
            return;
    }

    uint dstSlot = 0;
    InterlockedAdd(outDrawCmd[0].instanceCount, 1u, dstSlot);
    outVisibleInstances[dstSlot] = inst;
}
