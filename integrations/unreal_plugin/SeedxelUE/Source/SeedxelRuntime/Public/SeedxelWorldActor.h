// Copyright (c) 2026 Seedxel / MrMybal. Licensed under MIT.
// Standalone UE 5.5+ runtime actor — zero GPL linking (invokes seedxel-cli out-of-process).

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "SeedxelWorldActor.generated.h"

class UBoxComponent;
class UHierarchicalInstancedStaticMeshComponent;
class UStaticMesh;

USTRUCT(BlueprintType)
struct SEEDXELRUNTIME_API FSeedxelSmartObjectPoint
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Seedxel|Navigation")
    FString Kind;

    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Seedxel|Navigation")
    FVector LocationCm = FVector::ZeroVector;

    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Seedxel|Navigation")
    FVector Forward = FVector::ForwardVector;

    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Seedxel|Navigation")
    int32 BuildingId = 0;
};

UCLASS(Blueprintable)
class SEEDXELRUNTIME_API ASeedxelWorldActor : public AActor
{
    GENERATED_BODY()

public:
    ASeedxelWorldActor();

    // Path to seedxel-cli executable (executed out-of-process so Unreal never crashes).
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Seedxel|Process")
    FString SeedxelCliPath = TEXT("seedxel-cli.exe");

    // Path to .sxg procedural graph file.
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Seedxel|Process")
    FString GraphFilePath;

    // Directory containing seedxel_world.sxworld.json (output of game.export_ue5_package).
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Seedxel|Package")
    FString WorldPackageDir;

    // Optional mesh mapping: Seedxel prototype or modular piece_id -> UE StaticMesh (Nanite-ready).
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Seedxel|Assets")
    TMap<FString, TObjectPtr<UStaticMesh>> PieceMeshMap;

    // Populated automatically when importing navigation/zonegraph_nav.json.
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Seedxel|Navigation")
    TArray<FSeedxelSmartObjectPoint> ImportedSmartObjects;

    // Converts Seedxel Right-Handed Y-Up (meters) to Unreal Left-Handed Z-Up (centimeters).
    UFUNCTION(BlueprintPure, Category = "Seedxel|Math")
    static FVector SeedxelMetersToUnrealCm(double X, double Y, double Z)
    {
        return FVector(X * 100.0, Z * 100.0, Y * 100.0);
    }

    // Launches seedxel-cli out-of-process to recook GraphFilePath into WorldPackageDir.
    UFUNCTION(CallInEditor, BlueprintCallable, Category = "Seedxel")
    bool RecookOutOfProcess(FString& OutLog);

    // Clears previously spawned Seedxel HISM / Collider components.
    UFUNCTION(CallInEditor, BlueprintCallable, Category = "Seedxel")
    void ClearGeneratedComponents();
};
