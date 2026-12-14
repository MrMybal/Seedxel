// Copyright (c) 2026 Seedxel / MrMybal. Licensed under MIT.

#pragma once

#include "CoreMinimal.h"
#include "UObject/Object.h"
#include "SeedxelLiveLinkClient.generated.h"

class FSocket;
class ASeedxelWorldActor;

USTRUCT(BlueprintType)
struct SEEDXELEDITOR_API FSeedxelLiveUpdateInfo
{
    GENERATED_BODY()

    UPROPERTY(BlueprintReadOnly, Category = "Seedxel|LiveLink")
    int64 Revision = 0;

    UPROPERTY(BlueprintReadOnly, Category = "Seedxel|LiveLink")
    FString SceneName;

    UPROPERTY(BlueprintReadOnly, Category = "Seedxel|LiveLink")
    FString GlbPath;

    UPROPERTY(BlueprintReadOnly, Category = "Seedxel|LiveLink")
    FString WorldPackagePath;

    UPROPERTY(BlueprintReadOnly, Category = "Seedxel|LiveLink")
    int32 Buildings = 0;

    UPROPERTY(BlueprintReadOnly, Category = "Seedxel|LiveLink")
    int32 Triangles = 0;
};

// Standalone MIT Unreal Engine 5.5+ Live-Link Client connecting to Seedxel Studio / CLI over localhost TCP JSON.
UCLASS(BlueprintType)
class SEEDXELEDITOR_API USeedxelLiveLinkClient : public UObject
{
    GENERATED_BODY()

public:
    virtual void BeginDestroy() override;

    UFUNCTION(BlueprintCallable, Category = "Seedxel|LiveLink")
    bool Connect(const FString& Host = TEXT("127.0.0.1"), int32 Port = 47821);

    UFUNCTION(BlueprintCallable, Category = "Seedxel|LiveLink")
    void Disconnect();

    UFUNCTION(BlueprintPure, Category = "Seedxel|LiveLink")
    bool IsConnected() const { return Socket != nullptr; }

    UFUNCTION(BlueprintCallable, Category = "Seedxel|LiveLink")
    bool SendCookRequest();

    // Polls incoming JSON-line messages; returns true when a new scene_update arrived and auto-syncs TargetActor.
    UFUNCTION(BlueprintCallable, Category = "Seedxel|LiveLink")
    bool PollUpdates(ASeedxelWorldActor* TargetActor, FSeedxelLiveUpdateInfo& OutUpdate, FString& OutSummary);

private:
    FSocket* Socket = nullptr;
    FString RxBuffer;
};
