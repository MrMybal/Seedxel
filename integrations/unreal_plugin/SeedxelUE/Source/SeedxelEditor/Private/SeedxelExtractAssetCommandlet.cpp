// Copyright (c) 2026 Seedxel Contributors — MIT License
#include "SeedxelExtractAssetCommandlet.h"

#include "Engine/StaticMesh.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "StaticMeshResources.h"

USeedxelExtractAssetCommandlet::USeedxelExtractAssetCommandlet()
{
    IsClient = false;
    IsEditor = true;
    IsServer = false;
    LogToConsole = true;
}

int32 USeedxelExtractAssetCommandlet::Main(const FString& Params)
{
    FString AssetPath;
    FString OutPath;
    if (!FParse::Value(*Params, TEXT("Asset="), AssetPath) || !FParse::Value(*Params, TEXT("Out="), OutPath))
    {
        UE_LOG(LogTemp, Error, TEXT("[SeedxelUE] Usage: -run=SeedxelExtractAsset -Asset=/Game/... -Out=mesh.obj"));
        return 1;
    }

    UStaticMesh* Mesh = LoadObject<UStaticMesh>(nullptr, *AssetPath);
    if (!Mesh || !Mesh->GetRenderData() || Mesh->GetRenderData()->LODResources.Num() == 0)
    {
        UE_LOG(LogTemp, Error, TEXT("[SeedxelUE] Failed to load UStaticMesh: %s"), *AssetPath);
        return 2;
    }

    const FStaticMeshLODResources& LOD = Mesh->GetRenderData()->LODResources[0];
    const FPositionVertexBuffer& PosBuf = LOD.VertexBuffers.PositionVertexBuffer;
    const FStaticMeshVertexBuffer& AttrBuf = LOD.VertexBuffers.StaticMeshVertexBuffer;
    const bool bHasUv = AttrBuf.GetNumTexCoords() > 0;
    const FIndexArrayView Indices = LOD.IndexBuffer.GetArrayView();

    FString Obj;
    Obj.Reserve(PosBuf.GetNumVertices() * 128);
    Obj += FString::Printf(TEXT("# Exported by SeedxelUE (MIT) from %s (cm Z-up -> m Y-up)\n"), *AssetPath);

    for (uint32 i = 0; i < PosBuf.GetNumVertices(); ++i)
    {
        const FVector3f P = PosBuf.VertexPosition(i);
        const FVector4f N = AttrBuf.VertexTangentZ(i);
        const FVector2f Uv = bHasUv ? AttrBuf.GetVertexUV(i, 0) : FVector2f::ZeroVector;
        // Convert Unreal (Z-up, cm) -> Seedxel (Y-up, m); OBJ puts the texture origin at the bottom
        Obj += FString::Printf(TEXT("v %.9g %.9g %.9g\nvt %.9g %.9g\nvn %.6g %.6g %.6g\n"),
            P.X * 0.01, P.Z * 0.01, P.Y * 0.01, Uv.X, 1.0 - Uv.Y, N.X, N.Z, N.Y);
    }
    for (int32 i = 0; i + 2 < Indices.Num(); i += 3)
    {
        // Same order: the change of handedness turns the clockwise front faces of Unreal into counter-clockwise ones
        const uint32 A = Indices[i] + 1, B = Indices[i + 1] + 1, C = Indices[i + 2] + 1;
        Obj += FString::Printf(TEXT("f %u/%u/%u %u/%u/%u %u/%u/%u\n"), A, A, A, B, B, B, C, C, C);
    }

    if (!FFileHelper::SaveStringToFile(Obj, *OutPath))
    {
        UE_LOG(LogTemp, Error, TEXT("[SeedxelUE] Failed to write output OBJ: %s"), *OutPath);
        return 3;
    }

    UE_LOG(LogTemp, Display, TEXT("[SeedxelUE] Extracted %u verts, %d tris -> %s"),
           PosBuf.GetNumVertices(), Indices.Num() / 3, *OutPath);
    return 0;
}
