// Copyright (c) 2026 Seedxel / MrMybal. Licensed under MIT.

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "SeedxelPackageImporter.generated.h"

class ASeedxelWorldActor;

UCLASS()
class SEEDXELEDITOR_API USeedxelPackageImporter : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()

public:
    // Imports a SeedxelWorldPackage (seedxel_world.sxworld.json) onto TargetActor:
    // - Spawns size-segmented HISM components (L1 Canopy, L2 Near) with cull distances
    // - Spawns simplified building Box Colliders
    // - Populates Exterior vs Interior tagged modular placements (World Partition / Data Layer ready)
    // - Imports ZoneGraph/NPC Smart Objects
    UFUNCTION(BlueprintCallable, Category = "Seedxel|Editor")
    static bool ImportPackageToActor(ASeedxelWorldActor* TargetActor, FString& OutSummary);

    // Inspects a Seedxel multi-material PBR glTF 2.0 (.glb) export and returns its named PBR material slots
    // (Terrain, AsphaltRoad, GlassSkyscraper, MasonryFacade, VehicleClearcoat, NeonSignage, etc.) for UE 5.5+ Interchange import.
    UFUNCTION(BlueprintCallable, Category = "Seedxel|Editor")
    static bool InspectMultiMaterialGLB(const FString& GlbPath, TArray<FString>& OutMaterialSlots, FString& OutSummary);
};
