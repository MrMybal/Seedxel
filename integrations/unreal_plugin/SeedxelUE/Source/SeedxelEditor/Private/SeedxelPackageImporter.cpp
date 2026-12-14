// Copyright (c) 2026 Seedxel / MrMybal. Licensed under MIT.

#include "SeedxelPackageImporter.h"
#include "SeedxelWorldActor.h"

#include "Components/BoxComponent.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Dom/JsonObject.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, SeedxelEditor)

namespace
{
bool LoadJsonFile(const FString& Path, TSharedPtr<FJsonObject>& OutObj)
{
    FString Text;
    if (!FFileHelper::LoadFileToString(Text, *Path))
    {
        return false;
    }
    TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Text);
    return FJsonSerializer::Deserialize(Reader, OutObj) && OutObj.IsValid();
}

void SpawnHismFile(ASeedxelWorldActor* Actor,
                   const FString& FilePath,
                   const FName DataLayerTag,
                   int32& OutCellsSpawned,
                   int32& OutInstancesSpawned)
{
    TSharedPtr<FJsonObject> Root;
    if (!LoadJsonFile(FilePath, Root)) return;

    const double CullMeters = Root->GetNumberField(TEXT("cull_distance_m"));
    const int32 CullCm = FMath::RoundToInt(CullMeters * 100.0);

    TMap<int32, FString> ProtoNames;
    for (const TSharedPtr<FJsonValue>& Val : Root->GetArrayField(TEXT("prototypes")))
    {
        const TSharedPtr<FJsonObject> PObj = Val->AsObject();
        if (PObj.IsValid())
        {
            ProtoNames.Add(PObj->GetIntegerField(TEXT("id")), PObj->GetStringField(TEXT("name")));
        }
    }

    const TSharedPtr<FJsonObject>* CellsObj = nullptr;
    if (!Root->TryGetObjectField(TEXT("cells"), CellsObj)) return;

    for (const auto& CellPair : (*CellsObj)->Values)
    {
        const TArray<TSharedPtr<FJsonValue>>* Items = nullptr;
        if (!CellPair.Value->TryGetArray(Items) || !Items) continue;

        TMap<int32, TArray<FTransform>> ByProto;
        for (const TSharedPtr<FJsonValue>& ItemVal : *Items)
        {
            const TArray<TSharedPtr<FJsonValue>>* Arr = nullptr;
            if (!ItemVal->TryGetArray(Arr) || !Arr || Arr->Num() < 6) continue;

            const FVector Loc = ASeedxelWorldActor::SeedxelMetersToUnrealCm(
                (*Arr)[0]->AsNumber(), (*Arr)[1]->AsNumber(), (*Arr)[2]->AsNumber());
            const double YawDeg = FMath::RadiansToDegrees((*Arr)[3]->AsNumber());
            const double Scale = (*Arr)[4]->AsNumber();
            const int32 ProtoId = static_cast<int32>((*Arr)[5]->AsNumber());

            ByProto.FindOrAdd(ProtoId).Add(
                FTransform(FRotator(0.0, YawDeg, 0.0), Loc, FVector(Scale)));
        }

        for (const auto& ProtoPair : ByProto)
        {
            const FString* ProtoName = ProtoNames.Find(ProtoPair.Key);
            auto* Hism = NewObject<UHierarchicalInstancedStaticMeshComponent>(Actor);
            Hism->ComponentTags.Add(TEXT("SeedxelGenerated"));
            Hism->ComponentTags.Add(DataLayerTag);
            Hism->ComponentTags.Add(FName(*FString::Printf(TEXT("Cell_%s"), *CellPair.Key)));
            Hism->SetCullDistances(0, CullCm);
            if (ProtoName)
            {
                if (TObjectPtr<UStaticMesh>* MeshPtr = Actor->PieceMeshMap.Find(*ProtoName))
                {
                    Hism->SetStaticMesh(MeshPtr->Get());
                }
            }
            Hism->RegisterComponent();
            Hism->AttachToComponent(Actor->GetRootComponent(), FAttachmentTransformRules::KeepRelativeTransform);
            Hism->AddInstances(ProtoPair.Value, false);

            ++OutCellsSpawned;
            OutInstancesSpawned += ProtoPair.Value.Num();
        }
    }
}
} // namespace

bool USeedxelPackageImporter::ImportPackageToActor(ASeedxelWorldActor* TargetActor, FString& OutSummary)
{
    if (!TargetActor || TargetActor->WorldPackageDir.IsEmpty())
    {
        OutSummary = TEXT("TargetActor or WorldPackageDir is empty.");
        return false;
    }

    const FString ManifestPath = FPaths::Combine(TargetActor->WorldPackageDir, TEXT("seedxel_world.sxworld.json"));
    TSharedPtr<FJsonObject> Manifest;
    if (!LoadJsonFile(ManifestPath, Manifest))
    {
        OutSummary = FString::Printf(TEXT("Failed to read manifest: %s"), *ManifestPath);
        return false;
    }

    TargetActor->ClearGeneratedComponents();

    int32 CollidersSpawned = 0;
    int32 HismCellsSpawned = 0;
    int32 InstancesSpawned = 0;

    // 1. Spawn simplified merged physics Box Colliders per building
    const TSharedPtr<FJsonObject>* StreamingObj = nullptr;
    if (Manifest->TryGetObjectField(TEXT("streaming"), StreamingObj))
    {
        const TArray<TSharedPtr<FJsonValue>>* Colliders = nullptr;
        if ((*StreamingObj)->TryGetArrayField(TEXT("simplified_colliders"), Colliders))
        {
            for (const TSharedPtr<FJsonValue>& CVal : *Colliders)
            {
                const TSharedPtr<FJsonObject> CObj = CVal->AsObject();
                if (!CObj.IsValid()) continue;
                const auto& CenterArr = CObj->GetArrayField(TEXT("center_m"));
                const auto& ExtArr = CObj->GetArrayField(TEXT("half_extents_m"));
                if (CenterArr.Num() != 3 || ExtArr.Num() != 3) continue;

                auto* Box = NewObject<UBoxComponent>(TargetActor);
                Box->ComponentTags.Add(TEXT("SeedxelGenerated"));
                Box->ComponentTags.Add(TEXT("SeedxelSimplifiedCollider"));
                Box->SetBoxExtent(FVector(
                    ExtArr[0]->AsNumber() * 100.0,
                    ExtArr[2]->AsNumber() * 100.0,
                    ExtArr[1]->AsNumber() * 100.0));
                Box->SetRelativeLocation(ASeedxelWorldActor::SeedxelMetersToUnrealCm(
                    CenterArr[0]->AsNumber(), CenterArr[1]->AsNumber(), CenterArr[2]->AsNumber()));
                Box->SetRelativeRotation(FRotator(0.0, FMath::RadiansToDegrees(CObj->GetNumberField(TEXT("yaw_rad"))), 0.0));
                Box->SetCollisionProfileName(TEXT("BlockAll"));
                Box->RegisterComponent();
                Box->AttachToComponent(TargetActor->GetRootComponent(), FAttachmentTransformRules::KeepRelativeTransform);
                ++CollidersSpawned;
            }
        }
    }

    // 2. Spawn partitioned HISM foliage cells (L1 Canopy + L2 Near)
    const TSharedPtr<FJsonObject>* FoliageObj = nullptr;
    if (Manifest->TryGetObjectField(TEXT("foliage"), FoliageObj))
    {
        FString L1Rel, L2Rel;
        if ((*FoliageObj)->TryGetStringField(TEXT("hism_L1_file"), L1Rel))
        {
            SpawnHismFile(TargetActor, FPaths::Combine(TargetActor->WorldPackageDir, L1Rel),
                          TEXT("DL_Foliage_Canopy"), HismCellsSpawned, InstancesSpawned);
        }
        if ((*FoliageObj)->TryGetStringField(TEXT("hism_L2_file"), L2Rel))
        {
            SpawnHismFile(TargetActor, FPaths::Combine(TargetActor->WorldPackageDir, L2Rel),
                          TEXT("DL_Foliage_Near"), HismCellsSpawned, InstancesSpawned);
        }
    }

    // 3. Import ZoneGraph / NPC Smart Objects
    const TSharedPtr<FJsonObject>* NavObj = nullptr;
    if (Manifest->TryGetObjectField(TEXT("navigation"), NavObj))
    {
        FString NavRel;
        if ((*NavObj)->TryGetStringField(TEXT("file"), NavRel))
        {
            TSharedPtr<FJsonObject> NavRoot;
            if (LoadJsonFile(FPaths::Combine(TargetActor->WorldPackageDir, NavRel), NavRoot))
            {
                for (const TSharedPtr<FJsonValue>& SVal : NavRoot->GetArrayField(TEXT("smart_objects")))
                {
                    const TSharedPtr<FJsonObject> SObj = SVal->AsObject();
                    if (!SObj.IsValid()) continue;
                    const auto& P = SObj->GetArrayField(TEXT("pos_m"));
                    const auto& F = SObj->GetArrayField(TEXT("fwd"));
                    if (P.Num() != 3 || F.Num() != 3) continue;

                    FSeedxelSmartObjectPoint Pt;
                    Pt.Kind = SObj->GetStringField(TEXT("kind"));
                    Pt.LocationCm = ASeedxelWorldActor::SeedxelMetersToUnrealCm(
                        P[0]->AsNumber(), P[1]->AsNumber(), P[2]->AsNumber());
                    Pt.Forward = FVector(F[0]->AsNumber(), F[2]->AsNumber(), F[1]->AsNumber()).GetSafeNormal();
                    Pt.BuildingId = SObj->GetIntegerField(TEXT("building_id"));
                    TargetActor->ImportedSmartObjects.Add(Pt);
                }
            }
        }
    }

    OutSummary = FString::Printf(
        TEXT("Imported SeedxelUE package: %d simplified colliders, %d HISM cells (%d instances), %d Smart Objects."),
        CollidersSpawned, HismCellsSpawned, InstancesSpawned, TargetActor->ImportedSmartObjects.Num());
    return true;
}

bool USeedxelPackageImporter::InspectMultiMaterialGLB(const FString& GlbPath,
                                                      TArray<FString>& OutMaterialSlots,
                                                      FString& OutSummary)
{
    OutMaterialSlots.Reset();
    TArray<uint8> Bytes;
    if (!FFileHelper::LoadFileToArray(Bytes, *GlbPath) || Bytes.Num() < 28)
    {
        OutSummary = FString::Printf(TEXT("Failed to read GLB file: %s"), *GlbPath);
        return false;
    }

    const uint32* Header = reinterpret_cast<const uint32*>(Bytes.GetData());
    if (Header[0] != 0x46546C67u || Header[1] != 2u || Header[2] != static_cast<uint32>(Bytes.Num()))
    {
        OutSummary = TEXT("Not a valid binary glTF 2.0 (.glb) file.");
        return false;
    }

    const uint32 JsonLen = Header[3];
    const uint32 JsonTag = Header[4];
    if (JsonTag != 0x4E4F534Au || JsonLen > static_cast<uint32>(Bytes.Num() - 20))
    {
        OutSummary = TEXT("GLB missing valid JSON chunk.");
        return false;
    }

    FUTF8ToTCHAR Converter(reinterpret_cast<const ANSICHAR*>(Bytes.GetData() + 20), static_cast<int32>(JsonLen));
    const FString JsonStr(Converter.Length(), Converter.Get());
    TSharedPtr<FJsonObject> Root;
    TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(JsonStr);
    if (!FJsonSerializer::Deserialize(Reader, Root) || !Root.IsValid())
    {
        OutSummary = TEXT("Failed to parse glTF JSON chunk.");
        return false;
    }

    const TArray<TSharedPtr<FJsonValue>>* Mats = nullptr;
    if (Root->TryGetArrayField(TEXT("materials"), Mats) && Mats)
    {
        for (const TSharedPtr<FJsonValue>& MVal : *Mats)
        {
            const TSharedPtr<FJsonObject> MObj = MVal->AsObject();
            if (MObj.IsValid())
            {
                FString Name;
                if (MObj->TryGetStringField(TEXT("name"), Name))
                {
                    OutMaterialSlots.Add(Name);
                }
            }
        }
    }

    OutSummary = FString::Printf(TEXT("Valid Seedxel glTF 2.0 GLB with %d named PBR material slots."), OutMaterialSlots.Num());
    return true;
}
