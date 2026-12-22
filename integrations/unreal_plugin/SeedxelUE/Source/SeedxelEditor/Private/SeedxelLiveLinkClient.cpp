// Copyright (c) 2026 Seedxel / MrMybal. Licensed under MIT.

#include "SeedxelLiveLinkClient.h"
#include "SeedxelPackageImporter.h"
#include "SeedxelWorldActor.h"

#include "Dom/JsonObject.h"
#include "Editor.h"
#include "EngineUtils.h"
#include "HAL/IConsoleManager.h"
#include "Interfaces/IPv4/IPv4Address.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "SocketSubsystem.h"
#include "Sockets.h"
#include "UObject/StrongObjectPtr.h"

DEFINE_LOG_CATEGORY_STATIC(LogSeedxelLiveLink, Log, All);

namespace
{
constexpr int32 MaxMessageBytes = 16 * 1024 * 1024;

TStrongObjectPtr<USeedxelLiveLinkClient> ConsoleClient;

FAutoConsoleCommand ConnectCommand(
    TEXT("Seedxel.LiveLink.Connect"),
    TEXT("Connects to Seedxel Studio and keeps the first SeedxelWorldActor of the level (spawned if needed) up to date. Arguments: [port] [host]"),
    FConsoleCommandWithArgsDelegate::CreateLambda([](const TArray<FString>& Args)
    {
        UWorld* World = GEditor ? GEditor->GetEditorWorldContext().World() : nullptr;
        if (!World) return;
        const int32 Port = Args.Num() > 0 ? FCString::Atoi(*Args[0]) : 47821;
        const FString Host = Args.Num() > 1 ? Args[1] : TEXT("127.0.0.1");
        ConsoleClient.Reset(NewObject<USeedxelLiveLinkClient>());
        if (!ConsoleClient->Connect(Host, Port))
        {
            UE_LOG(LogSeedxelLiveLink, Error, TEXT("No Seedxel Live Link server at %s:%d."), *Host, Port);
            ConsoleClient.Reset();
            return;
        }
        ASeedxelWorldActor* Actor = nullptr;
        for (TActorIterator<ASeedxelWorldActor> It(World); It && !Actor; ++It) Actor = *It;
        ConsoleClient->StartAutoSync(Actor ? Actor : World->SpawnActor<ASeedxelWorldActor>());
        UE_LOG(LogSeedxelLiveLink, Display, TEXT("Connected to %s:%d."), *Host, Port);
    }));

FAutoConsoleCommand DisconnectCommand(
    TEXT("Seedxel.LiveLink.Disconnect"),
    TEXT("Ends the connection opened by Seedxel.LiveLink.Connect."),
    FConsoleCommandDelegate::CreateLambda([]()
    {
        if (ConsoleClient) ConsoleClient->Disconnect();
        ConsoleClient.Reset();
    }));
} // namespace

void USeedxelLiveLinkClient::BeginDestroy()
{
    Disconnect();
    Super::BeginDestroy();
}

bool USeedxelLiveLinkClient::Connect(const FString& Host, int32 Port)
{
    Disconnect();
    ISocketSubsystem* Sub = ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM);
    if (!Sub) return false;

    FIPv4Address Ip;
    if (!FIPv4Address::Parse(Host == TEXT("localhost") ? TEXT("127.0.0.1") : Host, Ip)) return false;

    TSharedRef<FInternetAddr> Addr = Sub->CreateInternetAddr();
    Addr->SetIp(Ip.Value);
    Addr->SetPort(Port);

    FSocket* Sock = Sub->CreateSocket(NAME_Stream, TEXT("SeedxelLiveLink"), false);
    if (!Sock) return false;

    if (!Sock->Connect(*Addr))
    {
        Sub->DestroySocket(Sock);
        return false;
    }

    Sock->SetNonBlocking(true);
    Socket = Sock;
    if (!SendLine(TEXT("{\"cmd\":\"ping\"}")))
    {
        Disconnect();
        return false;
    }
    return true;
}

void USeedxelLiveLinkClient::Disconnect()
{
    FTSTicker::RemoveTicker(AutoSync);
    AutoSync.Reset();
    if (Socket)
    {
        Socket->Close();
        if (ISocketSubsystem* Sub = ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM))
        {
            Sub->DestroySocket(Socket);
        }
        Socket = nullptr;
    }
    RxBuffer.Empty();
}

bool USeedxelLiveLinkClient::SendLine(const FString& Json)
{
    if (!Socket) return false;
    const FTCHARToUTF8 Utf8(*(Json + TEXT("\n")));
    int32 Done = 0;
    while (Done < Utf8.Length())
    {
        int32 Sent = 0;
        if (!Socket->Wait(ESocketWaitConditions::WaitForWrite, FTimespan::FromSeconds(1.0)) ||
            !Socket->Send(reinterpret_cast<const uint8*>(Utf8.Get()) + Done, Utf8.Length() - Done, Sent) || Sent <= 0)
        {
            return false;
        }
        Done += Sent;
    }
    return true;
}

bool USeedxelLiveLinkClient::SendCookRequest()
{
    return SendLine(TEXT("{\"cmd\":\"cook\"}"));
}

bool USeedxelLiveLinkClient::ReceivePending(FString& OutError)
{
    uint8 Chunk[16384];
    for (;;)
    {
        int32 BytesRead = 0;
        if (!Socket->Recv(Chunk, sizeof(Chunk), BytesRead))
        {
            OutError = TEXT("Seedxel closed the Live Link connection.");
            return false;
        }
        if (BytesRead <= 0) return true; // Nothing more for now
        RxBuffer.Append(Chunk, BytesRead);
        if (RxBuffer.Num() > MaxMessageBytes)
        {
            OutError = TEXT("Live Link message too long: the server is not Seedxel.");
            return false;
        }
    }
}

bool USeedxelLiveLinkClient::PollUpdates(ASeedxelWorldActor* TargetActor, FSeedxelLiveUpdateInfo& OutUpdate, FString& OutSummary)
{
    if (!Socket) return false;

    // Messages that came before the end of the connection still count.
    const bool bAlive = ReceivePending(OutSummary);

    bool bGotSceneUpdate = false;
    int32 LineStart = 0;
    for (int32 i = 0; i < RxBuffer.Num(); ++i)
    {
        if (RxBuffer[i] != '\n') continue;
        const FUTF8ToTCHAR Text(reinterpret_cast<const ANSICHAR*>(RxBuffer.GetData()) + LineStart, i - LineStart);
        LineStart = i + 1;

        TSharedPtr<FJsonObject> Obj;
        const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(FString(Text.Length(), Text.Get()));
        FString Event;
        if (!FJsonSerializer::Deserialize(Reader, Obj) || !Obj.IsValid() || !Obj->TryGetStringField(TEXT("event"), Event) ||
            Event != TEXT("scene_update"))
        {
            continue;
        }
        OutUpdate = FSeedxelLiveUpdateInfo();
        Obj->TryGetNumberField(TEXT("revision"), OutUpdate.Revision);
        Obj->TryGetStringField(TEXT("scene_name"), OutUpdate.SceneName);
        Obj->TryGetStringField(TEXT("glb_path"), OutUpdate.GlbPath);
        Obj->TryGetStringField(TEXT("world_package_path"), OutUpdate.WorldPackagePath);
        Obj->TryGetNumberField(TEXT("buildings"), OutUpdate.Buildings);
        Obj->TryGetNumberField(TEXT("triangles"), OutUpdate.Triangles);
        bGotSceneUpdate = true;
    }
    RxBuffer.RemoveAt(0, LineStart);
    if (!bAlive) Disconnect();
    if (!bGotSceneUpdate) return false;

    if (!OutUpdate.WorldPackagePath.IsEmpty() && TargetActor)
    {
        // Seedxel publishes the manifest path. The importer resolves all cell files relative to the containing directory.
        TargetActor->WorldPackageDir = OutUpdate.WorldPackagePath.EndsWith(TEXT(".sxworld.json"))
            ? FPaths::GetPath(OutUpdate.WorldPackagePath)
            : OutUpdate.WorldPackagePath;
        USeedxelPackageImporter::ImportPackageToActor(TargetActor, OutSummary);
    }
    else if (!OutUpdate.GlbPath.IsEmpty() && TargetActor)
    {
        USeedxelPackageImporter::ImportGlbToActor(TargetActor, OutUpdate.GlbPath, OutSummary);
    }
    else
    {
        OutSummary = TargetActor ? TEXT("The scene update names no file to import.") : TEXT("Nothing imported: no TargetActor.");
    }
    return true;
}

void USeedxelLiveLinkClient::StartAutoSync(ASeedxelWorldActor* TargetActor, float IntervalSeconds)
{
    FTSTicker::RemoveTicker(AutoSync);
    AutoSync = FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateWeakLambda(this,
        [this, Actor = TWeakObjectPtr<ASeedxelWorldActor>(TargetActor)](float)
        {
            if (!Actor.IsValid())
            {
                Disconnect();
                return false;
            }
            FSeedxelLiveUpdateInfo Update;
            FString Summary;
            PollUpdates(Actor.Get(), Update, Summary);
            if (!Summary.IsEmpty()) UE_LOG(LogSeedxelLiveLink, Display, TEXT("%s"), *Summary);
            return IsConnected();
        }), IntervalSeconds);
}
