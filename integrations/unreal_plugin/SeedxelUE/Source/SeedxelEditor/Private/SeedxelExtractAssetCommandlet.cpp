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
    const FIndexArrayView Indices = LOD.IndexBuffer.GetArrayView();

    FString Obj;
    Obj.Reserve(PosBuf.GetNumVertices() * 48);
    Obj += FString::Printf(TEXT("# Exported by SeedxelUE (MIT) from %s (cm Z-up -> m Y-up)\n"), *AssetPath);

    for (uint32 i = 0; i < PosBuf.GetNumVertices(); ++i)
    {
        const FVector3f P = PosBuf.VertexPosition(i);
        // Convert Unreal (Z-up, cm) -> Seedxel (Y-up, m)
        Obj += FString::Printf(TEXT("v %.6f %.6f %.6f\n"), P.X * 0.01f, P.Z * 0.01f, P.Y * 0.01f);
    }
    for (int32 i = 0; i + 2 < Indices.Num(); i += 3)
    {
        Obj += FString::Printf(TEXT("f %u %u %u\n"), Indices[i] + 1, Indices[i + 2] + 1, Indices[i + 1] + 1);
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
