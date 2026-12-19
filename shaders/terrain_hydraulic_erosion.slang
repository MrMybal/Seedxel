// Seedxel GPU hydraulic erosion: multiple-flow-direction discharge routing with sediment transport.
//
// The ping-pong state buffers hold three planes of width*height floats:
//   plane 0  bed height (m)
//   plane 1  water discharge passing through the cell this pass (rain units)
//   plane 2  suspended sediment carried by that water (m of bed material per cell)
//
// Every pass is a pure gather from the previous state (Jacobi), so the result does not depend on
// thread scheduling. A cell hands its discharge and its sediment to its lower neighbours in
// proportion to the slope towards each of them; what a cell erodes goes into the sediment plane and
// what it deposits comes out of it, so bed + suspended material is conserved (the map border is a
// wall). The discharge of a cell converges, one cell of travel per pass, to the rain collected by
// everything upstream of it: it is a real drainage measure, written to the 'flow' layer.

struct HydraulicParams
{
    uint width;
    uint height;
    float cellSize;
    float rainRate;
    float evaporation;       // fraction of the routed water lost per cell travelled
    float sedimentCapacity;  // stream power multiplier
    float dissolveRate;      // fraction of the capacity deficit eroded per pass
    float depositRate;       // fraction of the capacity excess deposited per pass
    uint settle;             // 1: final pass, drop all suspended sediment where it is
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<HydraulicParams> gParams;

[[vk::binding(0, 0)]]
StructuredBuffer<float> gStateIn;

[[vk::binding(1, 0)]]
RWStructuredBuffer<float> gStateOut;

[[vk::binding(2, 0)]]
RWStructuredBuffer<float> gFlowOut;

static const int2 kOff[8] = {
    int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
    int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)
};
static const float kInvDist[8] = {
    1.0, 1.0, 1.0, 1.0,
    0.70710678, 0.70710678, 0.70710678, 0.70710678
};

// Rain rate the 'flow' layer and the stream power are normalised by: with the default rain the
// normalised discharge of a cell is the number of cells draining through it.
static const float kReferenceRain = 0.018;
// Converts sedimentCapacity * sqrt(discharge) * slope into metres of carried material.
static const float kCapacityScale = 0.02;

bool inBounds(int x, int y)
{
    return x >= 0 && y >= 0 && x < int(gParams.width) && y < int(gParams.height);
}

uint cellIndex(int x, int y)
{
    return uint(y) * gParams.width + uint(x);
}

// Sum of the downhill slopes (in height per cell step) from a cell to its in-bounds neighbours.
float downhillSum(int x, int y, float hc)
{
    float sum = 0.0;
    for (int i = 0; i < 8; ++i)
    {
        int nx = x + kOff[i].x;
        int ny = y + kOff[i].y;
        if (!inBounds(nx, ny))
            continue;
        float d = hc - gStateIn[cellIndex(nx, ny)];
        if (d > 0.0)
            sum += d * kInvDist[i];
    }
    return sum;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gParams.width || tid.y >= gParams.height)
        return;

    int x = int(tid.x);
    int y = int(tid.y);
    uint cells = gParams.width * gParams.height;
    uint idx = tid.y * gParams.width + tid.x;
    float h = gStateIn[idx];

    float waterIn = 0.0;
    float sedimentIn = 0.0;
    float ownSum = 0.0;
    float steepest = 0.0;
    float lowest = h;

    for (int i = 0; i < 8; ++i)
    {
        int nx = x + kOff[i].x;
        int ny = y + kOff[i].y;
        if (!inBounds(nx, ny))
            continue;
        uint nidx = cellIndex(nx, ny);
        float nh = gStateIn[nidx];
        float d = h - nh;
        if (d > 0.0)
        {
            ownSum += d * kInvDist[i];
            steepest = max(steepest, d * kInvDist[i]);
            lowest = min(lowest, nh);
        }
        else if (d < 0.0)
        {
            // The neighbour is higher: take the share of its discharge and sediment that it sends here.
            float nSum = downhillSum(nx, ny, nh);
            if (nSum > 0.0)
            {
                float frac = (-d * kInvDist[i]) / nSum;
                waterIn += frac * gStateIn[cells + nidx];
                sedimentIn += frac * gStateIn[2u * cells + nidx];
            }
        }
    }

    float discharge = gParams.rainRate + waterIn * (1.0 - gParams.evaporation);
    float qNorm = discharge / kReferenceRain;

    float newH = h;
    float newSediment = 0.0;
    if (ownSum <= 0.0 || gParams.settle != 0u)
    {
        // Nothing leaves a pit (or this is the final pass): everything arriving settles here. A pit also
        // keeps what it was carrying itself, since no neighbour gathers it; the load of a draining cell
        // is gathered by the cells below it.
        float carried = (ownSum <= 0.0) ? gStateIn[2u * cells + idx] : 0.0;
        newH = h + sedimentIn + carried;
    }
    else
    {
        float slope = steepest / max(1e-4, gParams.cellSize);
        float capacity = gParams.sedimentCapacity * kCapacityScale * sqrt(max(0.0, qNorm)) * slope;
        if (sedimentIn < capacity)
        {
            // Erode towards capacity, but never below the lowest neighbour: carving must not dig pits.
            float erode = min(gParams.dissolveRate * (capacity - sedimentIn), 0.5 * (h - lowest));
            erode = max(0.0, erode);
            newH = h - erode;
            newSediment = sedimentIn + erode;
        }
        else
        {
            float deposit = clamp(gParams.depositRate, 0.0, 1.0) * (sedimentIn - capacity);
            newH = h + deposit;
            newSediment = sedimentIn - deposit;
        }
    }

    gStateOut[idx] = newH;
    gStateOut[cells + idx] = discharge;
    gStateOut[2u * cells + idx] = newSediment;

    // Compressed drainage for the 'flow' layer: about 0.08 on a ridge, 0.5 with 8 cells upstream,
    // 1.6 with 64, 2.2 with about 160, capped at 10. The scale is set by the readers of this layer:
    // roads bridge above 2.2, foliage moisture saturates at 2.2 and waterfalls start near 2.3, so
    // those values must mean "an established stream" (about the top 1 % of cells), not a rivulet.
    gFlowOut[idx] = min(10.0, 0.5 * log2(1.0 + qNorm * 0.125));
}
