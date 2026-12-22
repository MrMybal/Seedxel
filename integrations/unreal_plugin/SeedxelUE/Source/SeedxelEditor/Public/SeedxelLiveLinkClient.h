// Copyright (c) 2026 Seedxel / MrMybal. Licensed under MIT.

#pragma once

#include "CoreMinimal.h"
#include "Containers/Ticker.h"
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

    // Reads the messages received so far and returns true when a scene_update was among them. The latest one is imported on
    // TargetActor: its world package if it names one, otherwise its .glb. OutSummary tells how the import went, or why the
    // connection ended.
    UFUNCTION(BlueprintCallable, Category = "Seedxel|LiveLink")
    bool PollUpdates(ASeedxelWorldActor* TargetActor, FSeedxelLiveUpdateInfo& OutUpdate, FString& OutSummary);

    // Polls by itself in the editor until Disconnect, the end of the connection or the removal of TargetActor, and logs each import.
    UFUNCTION(BlueprintCallable, Category = "Seedxel|LiveLink")
    void StartAutoSync(ASeedxelWorldActor* TargetActor, float IntervalSeconds = 0.25f);

private:
    bool SendLine(const FString& Json);
    bool ReceivePending(FString& OutError);

    FSocket* Socket = nullptr;
    TArray<uint8> RxBuffer; // UTF-8, as a character can be split between two packets
    FTSTicker::FDelegateHandle AutoSync;
};
