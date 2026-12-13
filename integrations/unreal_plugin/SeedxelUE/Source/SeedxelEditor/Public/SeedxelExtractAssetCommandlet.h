// Copyright (c) 2026 Seedxel Contributors — MIT License
#pragma once

#include "CoreMinimal.h"
#include "Commandlets/Commandlet.h"
#include "SeedxelExtractAssetCommandlet.generated.h"

/**
 * Out-of-process Unreal Engine 5.5+ Commandlet allowing Seedxel to convert any .uasset/.uobject
 * (UStaticMesh / USkeletalMesh) into a cached glTF/OBJ file without linking GPL code into UE.
 *
 * Usage:
 *   UnrealEditor-Cmd.exe MyProject.uproject -run=SeedxelExtractAsset -Asset=/Game/Props/SM_Wall.SM_Wall -Out=C:/cache/SM_Wall.obj
 */
UCLASS()
class SEEDXELEDITOR_API USeedxelExtractAssetCommandlet : public UCommandlet
{
    GENERATED_BODY()
public:
    USeedxelExtractAssetCommandlet();
    virtual int32 Main(const FString& Params) override;
};
