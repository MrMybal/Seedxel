// Copyright (c) 2026 Seedxel / MrMybal. Licensed under MIT.

#include "SeedxelPackageImporter.h"
#include "SeedxelWorldActor.h"

#include "AssetImportTask.h"
#include "AssetToolsModule.h"
#include "Components/BoxComponent.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Dom/JsonObject.h"
#include "Editor.h"
#include "Engine/StaticMesh.h"
#include "HAL/FileManager.h"
#include "InterchangeGenericAssetsPipeline.h"
#include "InterchangeGenericMeshPipeline.h"
#include "InterchangeManager.h"
#include "Misc/EngineVersionComparison.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "Policies/CondensedJsonPrintPolicy.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Subsystems/EditorAssetSubsystem.h"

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

// Reads three numbers in metres or as a direction, in Seedxel axes.
bool ReadVector(const FJsonObject& Obj, const TCHAR* Field, FVector& Out)
{
    const TArray<TSharedPtr<FJsonValue>>* Arr = nullptr;
    return Obj.TryGetArrayField(Field, Arr) && Arr->Num() == 3 &&
        (*Arr)[0]->TryGetNumber(Out.X) && (*Arr)[1]->TryGetNumber(Out.Y) && (*Arr)[2]->TryGetNumber(Out.Z);
}

// Folder that receives the assets of one import. Interchange does not overwrite materials that exist, so each import of an
// actor gets a new one, and the folders its components used before are deleted once they show the new assets.
struct FActorAssets
{
    FString NewFolder;
    TArray<FString> Previous;

    explicit FActorAssets(const ASeedxelWorldActor& Actor)
    {
        const FString Root = TEXT("/Game/SeedxelLive/") + Actor.GetName() + TEXT("/");
        for (int32 i = 1; NewFolder.IsEmpty() || Subsystem()->DoesDirectoryExist(NewFolder); ++i)
        {
            NewFolder = FString::Printf(TEXT("%sImport%d"), *Root, i);
        }
        for (const UActorComponent* Old : Actor.GetComponentsByTag(UStaticMeshComponent::StaticClass(), TEXT("SeedxelGenerated")))
        {
            const UStaticMesh* Mesh = CastChecked<UStaticMeshComponent>(Old)->GetStaticMesh();
            FString Relative = Mesh ? Mesh->GetPathName() : FString();
            FString Folder;
            if (Relative.RemoveFromStart(Root) && Relative.StartsWith(TEXT("Import")) && Relative.Split(TEXT("/"), &Folder, nullptr))
            {
                Previous.AddUnique(Root + Folder);
            }
        }
    }

    void DeletePrevious() const
    {
        for (const FString& Folder : Previous)
        {
            Subsystem()->DeleteDirectory(Folder);
        }
    }

    static UEditorAssetSubsystem* Subsystem() { return GEditor->GetEditorSubsystem<UEditorAssetSubsystem>(); }
};

using FJsonArray = TArray<TSharedPtr<FJsonValue>>;

struct FGlb
{
    TSharedPtr<FJsonObject> Json;
    TArray64<uint8> Binary;
};

bool ReadGlb(const FString& Path, FGlb& Out, FString& OutError)
{
    TArray64<uint8> Bytes;
    if (!FFileHelper::LoadFileToArray(Bytes, *Path) || Bytes.Num() < 28)
    {
        OutError = FString::Printf(TEXT("Failed to read GLB file: %s"), *Path);
        return false;
    }
    uint32 Header[5];
    FMemory::Memcpy(Header, Bytes.GetData(), sizeof(Header));
    if (Header[0] != 0x46546C67u || Header[1] != 2u || Header[2] != static_cast<uint64>(Bytes.Num()))
    {
        OutError = TEXT("Not a valid binary glTF 2.0 (.glb) file.");
        return false;
    }
    const int64 JsonLen = Header[3];
    if (Header[4] != 0x4E4F534Au || JsonLen > Bytes.Num() - 20 || JsonLen > MAX_int32)
    {
        OutError = TEXT("GLB missing valid JSON chunk.");
        return false;
    }
    FUTF8ToTCHAR Converter(reinterpret_cast<const ANSICHAR*>(Bytes.GetData() + 20), static_cast<int32>(JsonLen));
    TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(FString(Converter.Length(), Converter.Get()));
    if (!FJsonSerializer::Deserialize(Reader, Out.Json) || !Out.Json.IsValid())
    {
        OutError = TEXT("Failed to parse glTF JSON chunk.");
        return false;
    }
    if (const int64 At = 20 + JsonLen; At + 8 <= Bytes.Num())
    {
        uint32 Chunk[2];
        FMemory::Memcpy(Chunk, Bytes.GetData() + At, sizeof(Chunk));
        if (Chunk[1] == 0x004E4942u && Chunk[0] <= static_cast<uint64>(Bytes.Num() - At - 8))
        {
            Out.Binary.Append(Bytes.GetData() + At + 8, Chunk[0]);
        }
    }
    return true;
}

const FJsonArray& JsonArray(const FJsonObject& Obj, const TCHAR* Field)
{
    static const FJsonArray Empty;
    const FJsonArray* Array = nullptr;
    return Obj.TryGetArrayField(Field, Array) ? *Array : Empty;
}

TSharedPtr<FJsonObject> JsonAt(const FJsonArray& Array, int32 Index)
{
    const TSharedPtr<FJsonObject>* Obj = nullptr;
    return Array.IsValidIndex(Index) && Array[Index]->TryGetObject(Obj) ? *Obj : nullptr;
}

int32 JsonIndex(const FJsonObject& Obj, const TCHAR* Field)
{
    int32 Index = INDEX_NONE;
    Obj.TryGetNumberField(Field, Index);
    return Index;
}

TSharedPtr<FJsonObject> JsonCopy(const FJsonObject& Obj)
{
    auto Copy = MakeShared<FJsonObject>();
    Copy->Values = Obj.Values;
    return Copy;
}

// Writes one mesh of a GLB as a file of its own, with only the data, materials and textures that it uses.
class FGlbMeshWriter
{
public:
    explicit FGlbMeshWriter(const FGlb& InSource) : Source(InSource) {}

    bool Write(int32 MeshIndex, const FString& Path)
    {
        const TSharedPtr<FJsonObject> Mesh = JsonAt(JsonArray(*Source.Json, TEXT("meshes")), MeshIndex);
        if (!Mesh) return false;
        FJsonArray Primitives;
        for (const TSharedPtr<FJsonValue>& Value : JsonArray(*Mesh, TEXT("primitives")))
        {
            const TSharedPtr<FJsonObject>* Obj = nullptr;
            const TSharedPtr<FJsonObject>* OldAttributes = nullptr;
            if (!Value->TryGetObject(Obj) || !(*Obj)->TryGetObjectField(TEXT("attributes"), OldAttributes)) return false;
            const TSharedPtr<FJsonObject> Primitive = JsonCopy(**Obj);
            auto Attributes = MakeShared<FJsonObject>();
            for (const auto& Attribute : (*OldAttributes)->Values)
            {
                int32 Accessor = INDEX_NONE;
                Attribute.Value->TryGetNumber(Accessor);
                Attributes->SetNumberField(FString(Attribute.Key), Keep(TEXT("accessors"), Accessor));
            }
            Primitive->SetObjectField(TEXT("attributes"), Attributes);
            Primitive->SetNumberField(TEXT("indices"), Keep(TEXT("accessors"), JsonIndex(**Obj, TEXT("indices"))));
            Primitive->SetNumberField(TEXT("material"), Keep(TEXT("materials"), JsonIndex(**Obj, TEXT("material"))));
            Primitives.Add(MakeShared<FJsonValueObject>(Primitive));
        }
        if (bFailed || Primitives.IsEmpty()) return false;

        const TSharedPtr<FJsonObject> NewMesh = JsonCopy(*Mesh);
        NewMesh->SetArrayField(TEXT("primitives"), Primitives);
        auto Node = MakeShared<FJsonObject>();
        Node->SetNumberField(TEXT("mesh"), 0);
        auto Scene = MakeShared<FJsonObject>();
        Scene->SetArrayField(TEXT("nodes"), {MakeShared<FJsonValueNumber>(0)});
        auto Buffer = MakeShared<FJsonObject>();
        Buffer->SetNumberField(TEXT("byteLength"), static_cast<double>(Binary.Num()));

        const TSharedPtr<FJsonObject> Root = JsonCopy(*Source.Json);
        Root->SetNumberField(TEXT("scene"), 0);
        Root->SetArrayField(TEXT("scenes"), {MakeShared<FJsonValueObject>(Scene)});
        Root->SetArrayField(TEXT("nodes"), {MakeShared<FJsonValueObject>(Node)});
        Root->SetArrayField(TEXT("meshes"), {MakeShared<FJsonValueObject>(NewMesh)});
        Root->SetArrayField(TEXT("buffers"), {MakeShared<FJsonValueObject>(Buffer)});
        for (const TCHAR* Section : {TEXT("accessors"), TEXT("bufferViews"), TEXT("materials"), TEXT("textures"), TEXT("images")})
        {
            const FKept* Items = Kept.Find(Section);
            if (Items) Root->SetArrayField(Section, Items->Values);
            else Root->RemoveField(Section);
        }

        FString Text;
        const auto Writer = TJsonWriterFactory<TCHAR, TCondensedJsonPrintPolicy<TCHAR>>::Create(&Text);
        if (!FJsonSerializer::Serialize(Root.ToSharedRef(), Writer)) return false;
        const FTCHARToUTF8 Utf8(*Text);
        TArray64<uint8> File;
        const uint32 JsonSize = Align(static_cast<uint32>(Utf8.Length()), 4u);
        const uint32 Header[5] = {0x46546C67u, 2u, 28u + JsonSize + static_cast<uint32>(Binary.Num()), JsonSize, 0x4E4F534Au};
        const uint32 BinHeader[2] = {static_cast<uint32>(Binary.Num()), 0x004E4942u};
        File.Append(reinterpret_cast<const uint8*>(Header), sizeof(Header));
        File.Append(reinterpret_cast<const uint8*>(Utf8.Get()), Utf8.Length());
        while (File.Num() < 20 + static_cast<int64>(JsonSize)) File.Add(' ');
        File.Append(reinterpret_cast<const uint8*>(BinHeader), sizeof(BinHeader));
        File.Append(Binary);
        return FFileHelper::SaveArrayToFile(File, *Path);
    }

private:
    struct FKept
    {
        TMap<int32, int32> NewIndex;
        FJsonArray Values;
    };

    // Copies an entry of a top-level array with everything it refers to, once, and returns its new index.
    int32 Keep(const TCHAR* Section, int32 Index)
    {
        if (const FKept* Known = Kept.Find(Section))
        {
            if (const int32* New = Known->NewIndex.Find(Index)) return *New;
        }
        const TSharedPtr<FJsonObject> Old = JsonAt(JsonArray(*Source.Json, Section), Index);
        if (!Old)
        {
            bFailed = true;
            return 0;
        }
        const TSharedPtr<FJsonObject> New = JsonCopy(*Old);
        if (New->HasField(TEXT("byteLength")))
        {
            double Offset = 0.0, Length = 0.0;
            New->TryGetNumberField(TEXT("byteOffset"), Offset);
            New->TryGetNumberField(TEXT("byteLength"), Length);
            if (Offset < 0.0 || Length <= 0.0 || Offset + Length > static_cast<double>(Source.Binary.Num()))
            {
                bFailed = true;
                return 0;
            }
            New->SetNumberField(TEXT("byteOffset"), static_cast<double>(Binary.Num()));
            Binary.Append(Source.Binary.GetData() + static_cast<int64>(Offset), static_cast<int64>(Length));
            while (Binary.Num() % 4 != 0) Binary.Add(0);
        }
        if (New->HasField(TEXT("bufferView")))
        {
            New->SetNumberField(TEXT("bufferView"), Keep(TEXT("bufferViews"), JsonIndex(*Old, TEXT("bufferView"))));
        }
        if (New->HasField(TEXT("source"))) New->SetNumberField(TEXT("source"), Keep(TEXT("images"), JsonIndex(*Old, TEXT("source"))));
        for (const TCHAR* Field : {TEXT("normalTexture"), TEXT("occlusionTexture"), TEXT("emissiveTexture")}) KeepTexture(*New, Field);
        const TSharedPtr<FJsonObject>* Pbr = nullptr;
        if (Old->TryGetObjectField(TEXT("pbrMetallicRoughness"), Pbr))
        {
            const TSharedPtr<FJsonObject> NewPbr = JsonCopy(**Pbr);
            for (const TCHAR* Field : {TEXT("baseColorTexture"), TEXT("metallicRoughnessTexture")}) KeepTexture(*NewPbr, Field);
            New->SetObjectField(TEXT("pbrMetallicRoughness"), NewPbr);
        }
        FKept& Items = Kept.FindOrAdd(Section);
        const int32 At = Items.Values.Add(MakeShared<FJsonValueObject>(New));
        Items.NewIndex.Add(Index, At);
        return At;
    }

    void KeepTexture(FJsonObject& Owner, const TCHAR* Field)
    {
        const TSharedPtr<FJsonObject>* Texture = nullptr;
        if (!Owner.TryGetObjectField(Field, Texture)) return;
        const TSharedPtr<FJsonObject> New = JsonCopy(**Texture);
        New->SetNumberField(TEXT("index"), Keep(TEXT("textures"), JsonIndex(**Texture, TEXT("index"))));
        Owner.SetObjectField(Field, New);
    }

    const FGlb& Source;
    TArray64<uint8> Binary;
    TMap<FString, FKept> Kept;
    bool bFailed = false;
};

// Meshes that a Seedxel scene draws at many places: groups of nodes that each show one mesh.
struct FPlacedMesh
{
    FString Name;
    int32 Mesh = INDEX_NONE;
    TArray<FTransform> Places;
};

// Splits a scene into its own meshes and its placed ones. Any other layout of nodes gives false.
bool SplitScene(const FJsonObject& Json, TArray<int32>& OutMeshes, TArray<FPlacedMesh>& OutPlaced)
{
    const FJsonArray& Nodes = JsonArray(Json, TEXT("nodes"));
    const TSharedPtr<FJsonObject> Scene = JsonAt(JsonArray(Json, TEXT("scenes")), FMath::Max(0, JsonIndex(Json, TEXT("scene"))));
    if (!Scene) return false;
    for (const TSharedPtr<FJsonValue>& RootIndex : JsonArray(*Scene, TEXT("nodes")))
    {
        int32 At = INDEX_NONE;
        RootIndex->TryGetNumber(At);
        const TSharedPtr<FJsonObject> Root = JsonAt(Nodes, At);
        if (!Root || Root->HasField(TEXT("matrix")) || Root->HasField(TEXT("translation")) || Root->HasField(TEXT("rotation")) ||
            Root->HasField(TEXT("scale")))
        {
            return false;
        }
        const FJsonArray& Children = JsonArray(*Root, TEXT("children"));
        if (const int32 Mesh = JsonIndex(*Root, TEXT("mesh")); Mesh != INDEX_NONE)
        {
            if (!Children.IsEmpty()) return false;
            OutMeshes.Add(Mesh);
            continue;
        }
        FString Name;
        Root->TryGetStringField(TEXT("name"), Name);
        TMap<int32, int32> PlacedOfMesh;
        for (const TSharedPtr<FJsonValue>& ChildIndex : Children)
        {
            ChildIndex->TryGetNumber(At);
            const TSharedPtr<FJsonObject> Child = JsonAt(Nodes, At);
            const int32 Mesh = Child ? JsonIndex(*Child, TEXT("mesh")) : INDEX_NONE;
            if (Mesh == INDEX_NONE || Child->HasField(TEXT("children")) || Child->HasField(TEXT("matrix"))) return false;
            FVector Position = FVector::ZeroVector, Scale = FVector::OneVector;
            ReadVector(*Child, TEXT("translation"), Position);
            ReadVector(*Child, TEXT("scale"), Scale);
            double Q[4] = {0.0, 0.0, 0.0, 1.0};
            const FJsonArray& Rotation = JsonArray(*Child, TEXT("rotation"));
            for (int32 i = 0; i < 4 && Rotation.Num() == 4; ++i) Rotation[i]->TryGetNumber(Q[i]);
            const int32* Known = PlacedOfMesh.Find(Mesh);
            if (!Known) Known = &PlacedOfMesh.Add(Mesh, OutPlaced.Add({Name, Mesh, {}}));
            // Swapping Y and Z mirrors space, so angles about the matching axes change sign.
            OutPlaced[*Known].Places.Emplace(FQuat(-Q[0], -Q[2], -Q[1], Q[3]).GetNormalized(),
                ASeedxelWorldActor::SeedxelMetersToUnrealCm(Position.X, Position.Y, Position.Z), FVector(Scale.X, Scale.Z, Scale.Y));
        }
    }
    return OutPlaced.Num() > 0 && OutMeshes.Num() <= 1;
}

// Imports a .glb with its materials as one static mesh in scene space.
UStaticMesh* ImportGlbMesh(const FString& GlbPath, const FString& Folder, const FString& AssetName, FString& OutError)
{
    // The copy keeps the import whole if Seedxel replaces its file meanwhile.
    const FString LocalGlb = FPaths::ConvertRelativePathToFull(
        FPaths::Combine(FPaths::ProjectIntermediateDir(), TEXT("Seedxel"), AssetName + TEXT(".glb")));
    if (IFileManager::Get().Copy(*LocalGlb, *GlbPath) != COPY_OK)
    {
        OutError = FString::Printf(TEXT("Failed to read GLB file: %s"), *GlbPath);
        return nullptr;
    }
    TArray<FString> Slots;
    if (!USeedxelPackageImporter::InspectMultiMaterialGLB(LocalGlb, Slots, OutError))
    {
        return nullptr;
    }

    // The engine's own glTF pipelines, which know its glTF materials, set to build one mesh in scene space.
    const auto* AssetsDefaults = LoadObject<UInterchangeGenericAssetsPipeline>(
        nullptr, TEXT("/Interchange/Pipelines/DefaultGLTFAssetsPipeline.DefaultGLTFAssetsPipeline"));
    auto* GltfDefaults = LoadObject<UInterchangePipelineBase>(
        nullptr, TEXT("/Interchange/Pipelines/DefaultGLTFPipeline.DefaultGLTFPipeline"));
    if (!AssetsDefaults || !GltfDefaults)
    {
        OutError = TEXT("The glTF import pipelines of the Interchange plugin are missing.");
        return nullptr;
    }
    auto* Pipeline = DuplicateObject<UInterchangeGenericAssetsPipeline>(AssetsDefaults, GetTransientPackage());
    Pipeline->bUseSourceNameForAsset = false;
    Pipeline->AssetName = AssetName;
    Pipeline->CommonMeshesProperties->bBakeMeshes = true;
    Pipeline->CommonMeshesProperties->bRecomputeNormals = false;
    Pipeline->CommonMeshesProperties->ForceAllMeshAsType = EInterchangeForceMeshType::IFMT_StaticMesh;
#if UE_VERSION_OLDER_THAN(5, 8, 0)
    Pipeline->MeshPipeline->bCombineStaticMeshes = true;
#else
    Pipeline->MeshPipeline->CombineStaticMeshesBehavior = EInterchangeCombineStaticMeshesBehavior::All;
#endif
    auto* Pipelines = NewObject<UInterchangePipelineStackOverride>(GetTransientPackage());
    Pipelines->AddPipeline(Pipeline);
    Pipelines->AddPipeline(GltfDefaults);

    auto* Task = NewObject<UAssetImportTask>(GetTransientPackage());
    Task->Filename = LocalGlb;
    Task->DestinationPath = Folder;
    Task->bAutomated = true;
    Task->bAsync = false;
    Task->Options = Pipelines;
    FModuleManager::LoadModuleChecked<FAssetToolsModule>(TEXT("AssetTools")).Get().ImportAssetTasks({Task});
    for (UObject* Object : Task->GetObjects())
    {
        if (UStaticMesh* Mesh = Cast<UStaticMesh>(Object)) return Mesh;
    }
    OutError = FString::Printf(TEXT("Unreal could not import %s: see the Interchange messages in the output log."), *GlbPath);
    return nullptr;
}

struct FHismImport
{
    FString AssetFolder;
    TMap<FString, UStaticMesh*> Meshes; // By .glb path, null when the import failed
    int32 Components = 0;
    int32 Instances = 0;
    int32 InstancesWithoutMesh = 0;
    TSet<FString> MissingMeshes;
    TArray<FString> UnreadableFiles;
};

void SpawnHismFile(ASeedxelWorldActor* Actor, const FJsonObject& Manifest, const TCHAR* Section, const TCHAR* FileField,
                   const FName DataLayerTag, FHismImport& Out)
{
    const TSharedPtr<FJsonObject>* SectionObj = nullptr;
    FString RelativePath;
    if (!Manifest.TryGetObjectField(Section, SectionObj) || !(*SectionObj)->TryGetStringField(FileField, RelativePath)) return;

    TSharedPtr<FJsonObject> Root;
    const TSharedPtr<FJsonObject>* CellsObj = nullptr;
    if (!LoadJsonFile(FPaths::Combine(Actor->WorldPackageDir, RelativePath), Root) ||
        !Root->TryGetObjectField(TEXT("cells"), CellsObj))
    {
        Out.UnreadableFiles.Add(RelativePath);
        return;
    }

    double CullMeters = 0.0; // No culling
    Root->TryGetNumberField(TEXT("cull_distance_m"), CullMeters);

    // Columns are found by name; without names there are seven of them.
    enum EColumn { X, Y, Z, Yaw, Scale, Prototype, ScaleX, ScaleY, ScaleZ, TiltX, TiltZ, ColumnCount };
    static const TCHAR* const ColumnNames[ColumnCount] = {
        TEXT("x_m"), TEXT("y_m"), TEXT("z_m"), TEXT("yaw_rad"), TEXT("scale"), TEXT("prototype_id"),
        TEXT("scale_x"), TEXT("scale_y"), TEXT("scale_z"), TEXT("tilt_x_rad"), TEXT("tilt_z_rad")};
    int32 ColumnAt[ColumnCount] = {0, 1, 2, 3, 4, 5, INDEX_NONE, INDEX_NONE, INDEX_NONE, INDEX_NONE, INDEX_NONE};
    TArray<FString> Columns;
    if (Root->TryGetStringArrayField(TEXT("instance_columns"), Columns))
    {
        for (int32 i = 0; i < ColumnCount; ++i) ColumnAt[i] = Columns.Find(ColumnNames[i]);
    }

    TMap<int32, FString> ProtoNames;
    TMap<int32, FString> ProtoGlbs;
    const TArray<TSharedPtr<FJsonValue>>* Prototypes = nullptr;
    if (Root->TryGetArrayField(TEXT("prototypes"), Prototypes))
    {
        for (const TSharedPtr<FJsonValue>& Val : *Prototypes)
        {
            const TSharedPtr<FJsonObject>* PObj = nullptr;
            int32 Id = 0;
            FString Name;
            if (Val->TryGetObject(PObj) && (*PObj)->TryGetNumberField(TEXT("id"), Id) && (*PObj)->TryGetStringField(TEXT("name"), Name))
            {
                ProtoNames.Add(Id, Name);
                FString Glb;
                if ((*PObj)->TryGetStringField(TEXT("mesh_glb"), Glb)) ProtoGlbs.Add(Id, Glb);
            }
        }
    }

    for (const auto& CellPair : (*CellsObj)->Values)
    {
        const TArray<TSharedPtr<FJsonValue>>* Items = nullptr;
        if (!CellPair.Value->TryGetArray(Items) || !Items) continue;

        TMap<int32, TArray<FTransform>> ByProto;
        for (const TSharedPtr<FJsonValue>& ItemVal : *Items)
        {
            const TArray<TSharedPtr<FJsonValue>>* Arr = nullptr;
            if (!ItemVal->TryGetArray(Arr) || !Arr || Arr->Num() < 6) continue;
            double V[ColumnCount] = {0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, 1.0, 1.0, 0.0, 0.0};
            for (int32 i = 0; i < ColumnCount; ++i)
            {
                if (Arr->IsValidIndex(ColumnAt[i])) (*Arr)[ColumnAt[i]]->TryGetNumber(V[i]);
            }
            ByProto.FindOrAdd(static_cast<int32>(V[Prototype])).Emplace(
                ASeedxelWorldActor::SeedxelRotationToUnreal(V[Yaw], V[TiltX], V[TiltZ]),
                ASeedxelWorldActor::SeedxelMetersToUnrealCm(V[X], V[Y], V[Z]),
                FVector(V[ScaleX], V[ScaleZ], V[ScaleY]) * V[Scale]);
        }

        for (const auto& ProtoPair : ByProto)
        {
            const FString ProtoName = ProtoNames.FindRef(ProtoPair.Key);
            UStaticMesh* Mesh = nullptr;
            if (const TObjectPtr<UStaticMesh>* MeshPtr = Actor->PieceMeshMap.Find(ProtoName))
            {
                Mesh = MeshPtr->Get();
            }
            if (const FString* Glb = ProtoGlbs.Find(ProtoPair.Key); Glb && !Mesh)
            {
                UStaticMesh** Known = Out.Meshes.Find(*Glb);
                if (!Known)
                {
                    const FString Name = TEXT("SM_") + FPaths::GetBaseFilename(*Glb);
                    FString Error;
                    Known = &Out.Meshes.Add(*Glb, ImportGlbMesh(FPaths::Combine(Actor->WorldPackageDir, *Glb),
                        Out.AssetFolder / Name, Name, Error));
                    if (!*Known) Out.UnreadableFiles.Add(*Glb);
                }
                Mesh = *Known;
            }
            if (!Mesh)
            {
                Out.MissingMeshes.Add(ProtoName);
                Out.InstancesWithoutMesh += ProtoPair.Value.Num();
            }
            auto* Hism = NewObject<UHierarchicalInstancedStaticMeshComponent>(Actor, NAME_None, RF_Transactional);
            Hism->ComponentTags.Add(FName(*FString::Printf(TEXT("Cell_%s"), *CellPair.Key)));
            Hism->SetCullDistances(0, FMath::RoundToInt(CullMeters * 100.0));
            Hism->SetStaticMesh(Mesh);
            Actor->AddGeneratedComponent(Hism, DataLayerTag);
            Hism->AddInstances(ProtoPair.Value, false);

            ++Out.Components;
            Out.Instances += ProtoPair.Value.Num();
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

    const FActorAssets Assets(*TargetActor);
    TargetActor->ClearGeneratedComponents();

    int32 CollidersSpawned = 0;

    // 1. Spawn simplified merged physics Box Colliders per building
    const TSharedPtr<FJsonObject>* StreamingObj = nullptr;
    const TArray<TSharedPtr<FJsonValue>>* Colliders = nullptr;
    if (Manifest->TryGetObjectField(TEXT("streaming"), StreamingObj) &&
        (*StreamingObj)->TryGetArrayField(TEXT("simplified_colliders"), Colliders))
    {
        for (const TSharedPtr<FJsonValue>& CVal : *Colliders)
        {
            const TSharedPtr<FJsonObject>* CObj = nullptr;
            FVector Center, HalfExtents;
            if (!CVal->TryGetObject(CObj) || !ReadVector(**CObj, TEXT("center_m"), Center) ||
                !ReadVector(**CObj, TEXT("half_extents_m"), HalfExtents))
            {
                continue;
            }
            double YawRad = 0.0;
            (*CObj)->TryGetNumberField(TEXT("yaw_rad"), YawRad);

            auto* Box = NewObject<UBoxComponent>(TargetActor, NAME_None, RF_Transactional);
            Box->SetBoxExtent(ASeedxelWorldActor::SeedxelMetersToUnrealCm(HalfExtents.X, HalfExtents.Y, HalfExtents.Z));
            Box->SetRelativeLocation(ASeedxelWorldActor::SeedxelMetersToUnrealCm(Center.X, Center.Y, Center.Z));
            Box->SetRelativeRotation(ASeedxelWorldActor::SeedxelRotationToUnreal(YawRad));
            Box->SetCollisionProfileName(TEXT("BlockAll"));
            TargetActor->AddGeneratedComponent(Box, TEXT("SeedxelSimplifiedCollider"));
            ++CollidersSpawned;
        }
    }

    // 2. Spawn partitioned HISM cells (L1 Canopy, L2 Near, modular kit, street furniture)
    FHismImport Hism;
    Hism.AssetFolder = Assets.NewFolder;
    SpawnHismFile(TargetActor, *Manifest, TEXT("foliage"), TEXT("hism_L1_file"), TEXT("DL_Foliage_Canopy"), Hism);
    SpawnHismFile(TargetActor, *Manifest, TEXT("foliage"), TEXT("hism_L2_file"), TEXT("DL_Foliage_Near"), Hism);
    SpawnHismFile(TargetActor, *Manifest, TEXT("modular_kit"), TEXT("hism_file"), TEXT("DL_Buildings_Kit"), Hism);
    SpawnHismFile(TargetActor, *Manifest, TEXT("street_furniture"), TEXT("hism_file"), TEXT("DL_City_StreetFurniture"), Hism);
    Assets.DeletePrevious();

    // 3. Import ZoneGraph / NPC Smart Objects
    const TSharedPtr<FJsonObject>* NavObj = nullptr;
    FString NavRel;
    if (Manifest->TryGetObjectField(TEXT("navigation"), NavObj) && (*NavObj)->TryGetStringField(TEXT("file"), NavRel))
    {
        TSharedPtr<FJsonObject> NavRoot;
        const TArray<TSharedPtr<FJsonValue>>* SmartObjects = nullptr;
        if (!LoadJsonFile(FPaths::Combine(TargetActor->WorldPackageDir, NavRel), NavRoot))
        {
            Hism.UnreadableFiles.Add(NavRel);
        }
        else if (NavRoot->TryGetArrayField(TEXT("smart_objects"), SmartObjects))
        {
            for (const TSharedPtr<FJsonValue>& SVal : *SmartObjects)
            {
                const TSharedPtr<FJsonObject>* SObj = nullptr;
                FVector P, F;
                if (!SVal->TryGetObject(SObj) || !ReadVector(**SObj, TEXT("pos_m"), P) || !ReadVector(**SObj, TEXT("fwd"), F)) continue;

                FSeedxelSmartObjectPoint Pt;
                (*SObj)->TryGetStringField(TEXT("kind"), Pt.Kind);
                (*SObj)->TryGetNumberField(TEXT("building_id"), Pt.BuildingId);
                Pt.LocationCm = ASeedxelWorldActor::SeedxelMetersToUnrealCm(P.X, P.Y, P.Z);
                Pt.Forward = FVector(F.X, F.Z, F.Y).GetSafeNormal();
                TargetActor->ImportedSmartObjects.Add(Pt);
            }
        }
    }

    TargetActor->MarkPackageDirty();
    OutSummary = FString::Printf(
        TEXT("Imported SeedxelUE package: %d simplified colliders, %d HISM components (%d instances), %d Smart Objects."),
        CollidersSpawned, Hism.Components, Hism.Instances, TargetActor->ImportedSmartObjects.Num());
    if (Hism.MissingMeshes.Num() > 0)
    {
        OutSummary += FString::Printf(TEXT(" %d instances are invisible: map a mesh in PieceMeshMap for %s."),
            Hism.InstancesWithoutMesh, *FString::Join(Hism.MissingMeshes, TEXT(", ")));
    }
    if (Hism.UnreadableFiles.Num() > 0)
    {
        OutSummary += FString::Printf(TEXT(" Failed to read: %s."), *FString::Join(Hism.UnreadableFiles, TEXT(", ")));
        return false;
    }
    return true;
}

bool USeedxelPackageImporter::ImportGlbToActor(ASeedxelWorldActor* TargetActor, const FString& GlbPath, FString& OutSummary)
{
    if (!TargetActor)
    {
        OutSummary = TEXT("TargetActor is empty.");
        return false;
    }
    const FActorAssets Assets(*TargetActor);
    const FString AssetName = TEXT("SM_Seedxel_") + TargetActor->GetName();
    FGlb Glb;
    TArray<int32> SceneMeshes;
    TArray<FPlacedMesh> Placed;
    if (!ReadGlb(GlbPath, Glb, OutSummary))
    {
        return false;
    }
    const bool bInstances = SplitScene(*Glb.Json, SceneMeshes, Placed);

    UStaticMesh* Mesh = nullptr;
    TArray<UStaticMesh*> PlacedMeshes;
    if (!bInstances)
    {
        Mesh = ImportGlbMesh(GlbPath, Assets.NewFolder, AssetName, OutSummary);
        if (!Mesh) return false;
    }
    else
    {
        // The meshes are imported one by one and drawn as instances: unfolding a forest would take minutes.
        const auto ImportPart = [&](int32 MeshIndex, const FString& Folder, const FString& Name) -> UStaticMesh*
        {
            const FString Part = FPaths::ConvertRelativePathToFull(
                FPaths::Combine(FPaths::ProjectIntermediateDir(), TEXT("Seedxel"), TEXT("Parts"), Name + TEXT(".glb")));
            if (!FGlbMeshWriter(Glb).Write(MeshIndex, Part))
            {
                OutSummary = FString::Printf(TEXT("Failed to read mesh %d of %s."), MeshIndex, *GlbPath);
                return nullptr;
            }
            return ImportGlbMesh(Part, Folder, Name, OutSummary);
        };
        if (!SceneMeshes.IsEmpty())
        {
            Mesh = ImportPart(SceneMeshes[0], Assets.NewFolder, AssetName);
            if (!Mesh) return false;
        }
        for (const FPlacedMesh& Item : Placed)
        {
            if (const TObjectPtr<UStaticMesh>* Mapped = TargetActor->PieceMeshMap.Find(Item.Name); Mapped && *Mapped)
            {
                PlacedMeshes.Add(Mapped->Get());
                continue;
            }
            const FString Name = FString::Printf(TEXT("SM_Seedxel_%s_%d"), *TargetActor->GetName(), Item.Mesh);
            UStaticMesh* Imported = ImportPart(Item.Mesh, Assets.NewFolder / Name, Name);
            if (!Imported) return false;
            PlacedMeshes.Add(Imported);
        }
    }

    // Everything could be read: the previous scene can go.
    TargetActor->ClearGeneratedComponents();
    int64 Triangles = 0;
    int32 Instances = 0;
    const auto TrianglesOf = [](const UStaticMesh& Item) { return FMath::Max(Item.GetNumTriangles(0), Item.GetNumNaniteTriangles()); };
    if (Mesh)
    {
        auto* Component = NewObject<UStaticMeshComponent>(TargetActor, NAME_None, RF_Transactional);
        Component->SetStaticMesh(Mesh);
        TargetActor->AddGeneratedComponent(Component, TEXT("SeedxelLiveScene"));
        Triangles += TrianglesOf(*Mesh);
    }
    for (int32 i = 0; i < PlacedMeshes.Num(); ++i)
    {
        auto* Hism = NewObject<UHierarchicalInstancedStaticMeshComponent>(TargetActor, NAME_None, RF_Transactional);
        Hism->ComponentTags.Add(FName(*Placed[i].Name));
        Hism->SetStaticMesh(PlacedMeshes[i]);
        TargetActor->AddGeneratedComponent(Hism, TEXT("SeedxelLiveScene"));
        Hism->AddInstances(Placed[i].Places, false);
        Instances += Placed[i].Places.Num();
        Triangles += static_cast<int64>(TrianglesOf(*PlacedMeshes[i])) * Placed[i].Places.Num();
    }
    TargetActor->MarkPackageDirty();
    Assets.DeletePrevious();
    OutSummary = FString::Printf(TEXT("Imported %s into %s (%lld triangles, %d material slots, %d instances of %d meshes)."), *GlbPath,
        *Assets.NewFolder, Triangles, Mesh ? Mesh->GetStaticMaterials().Num() : 0, Instances, PlacedMeshes.Num());
    return true;
}

bool USeedxelPackageImporter::InspectMultiMaterialGLB(const FString& GlbPath,
                                                      TArray<FString>& OutMaterialSlots,
                                                      FString& OutSummary)
{
    OutMaterialSlots.Reset();
    FGlb Glb;
    if (!ReadGlb(GlbPath, Glb, OutSummary))
    {
        return false;
    }
    const TSharedPtr<FJsonObject> Root = Glb.Json;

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
