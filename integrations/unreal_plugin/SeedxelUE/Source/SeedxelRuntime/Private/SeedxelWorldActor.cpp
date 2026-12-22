// Copyright (c) 2026 Seedxel / MrMybal. Licensed under MIT.

#include "SeedxelWorldActor.h"
#include "Components/SceneComponent.h"
#include "HAL/PlatformProcess.h"
#include "Modules/ModuleManager.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, SeedxelRuntime)

ASeedxelWorldActor::ASeedxelWorldActor()
{
    PrimaryActorTick.bCanEverTick = false;
    RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("SeedxelRoot"));
}

void ASeedxelWorldActor::AddGeneratedComponent(USceneComponent* Component, FName Tag)
{
    Component->ComponentTags.Add(TEXT("SeedxelGenerated"));
    Component->ComponentTags.Add(Tag);
    Component->SetupAttachment(RootComponent);
    AddInstanceComponent(Component);
    Component->RegisterComponent();
}

bool ASeedxelWorldActor::RecookOutOfProcess(FString& OutLog)
{
    if (SeedxelCliPath.IsEmpty() || GraphFilePath.IsEmpty())
    {
        OutLog = TEXT("SeedxelCliPath and GraphFilePath must be set.");
        return false;
    }

    const FString Args = FString::Printf(TEXT("cook \"%s\""), *GraphFilePath);
    int32 ReturnCode = -1;
    FString StdOut;
    FString StdErr;
    const bool bLaunched = FPlatformProcess::ExecProcess(
        *SeedxelCliPath, *Args, &ReturnCode, &StdOut, &StdErr);

    OutLog = StdOut + TEXT("\n") + StdErr;
    return bLaunched && (ReturnCode == 0);
}

void ASeedxelWorldActor::ClearGeneratedComponents()
{
    TArray<UActorComponent*> Components;
    GetComponents(Components);
    for (UActorComponent* Comp : Components)
    {
        if (Comp && Comp != RootComponent && Comp->ComponentHasTag(TEXT("SeedxelGenerated")))
        {
            Comp->DestroyComponent();
        }
    }
    ImportedSmartObjects.Empty();
}
