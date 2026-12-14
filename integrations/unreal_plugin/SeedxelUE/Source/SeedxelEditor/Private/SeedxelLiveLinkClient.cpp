// Copyright (c) 2026 Seedxel / MrMybal. Licensed under MIT.

#include "SeedxelLiveLinkClient.h"
#include "SeedxelPackageImporter.h"
#include "SeedxelWorldActor.h"

#include "Dom/JsonObject.h"
#include "Interfaces/IPv4/IPv4Address.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "SocketSubsystem.h"
#include "Sockets.h"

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
    if (!FIPv4Address::Parse(Host, Ip)) return false;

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
    RxBuffer.Empty();

    const FTCHARToUTF8 PingUtf8(TEXT("{\"cmd\":\"ping\"}\n"));
    int32 BytesSent = 0;
    Socket->Send(reinterpret_cast<const uint8*>(PingUtf8.Get()), PingUtf8.Length(), BytesSent);
    return true;
}

void USeedxelLiveLinkClient::Disconnect()
{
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

bool USeedxelLiveLinkClient::SendCookRequest()
{
    if (!Socket) return false;
    const FTCHARToUTF8 Msg(TEXT("{\"cmd\":\"cook\"}\n"));
    int32 Sent = 0;
    return Socket->Send(reinterpret_cast<const uint8*>(Msg.Get()), Msg.Length(), Sent);
}

bool USeedxelLiveLinkClient::PollUpdates(ASeedxelWorldActor* TargetActor, FSeedxelLiveUpdateInfo& OutUpdate, FString& OutSummary)
{
    if (!Socket) return false;

    uint32 Pending = 0;
    while (Socket->HasPendingData(Pending) && Pending > 0)
    {
        TArray<uint8> Chunk;
        Chunk.SetNumUninitialized(FMath::Min<uint32>(Pending, 8192u));
        int32 BytesRead = 0;
        if (!Socket->Recv(Chunk.GetData(), Chunk.Num(), BytesRead) || BytesRead <= 0)
        {
            break;
        }
        Chunk.SetNum(BytesRead);
        FUTF8ToTCHAR Conv(reinterpret_cast<const ANSICHAR*>(Chunk.GetData()), BytesRead);
        RxBuffer.Append(Conv.Get(), Conv.Length());
    }

    bool bGotSceneUpdate = false;
    int32 NewlineIdx = INDEX_NONE;
    while (RxBuffer.FindChar(TEXT('\n'), NewlineIdx))
    {
        const FString Line = RxBuffer.Left(NewlineIdx).TrimStartAndEnd();
        RxBuffer.RemoveAt(0, NewlineIdx + 1);
        if (Line.IsEmpty()) continue;

        TSharedPtr<FJsonObject> Obj;
        const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Line);
        if (!FJsonSerializer::Deserialize(Reader, Obj) || !Obj.IsValid()) continue;

        const FString Event = Obj->GetStringField(TEXT("event"));
        if (Event == TEXT("scene_update"))
        {
            OutUpdate.Revision = static_cast<int64>(Obj->GetNumberField(TEXT("revision")));
            OutUpdate.SceneName = Obj->GetStringField(TEXT("scene_name"));
            OutUpdate.GlbPath = Obj->GetStringField(TEXT("glb_path"));
            OutUpdate.WorldPackagePath = Obj->GetStringField(TEXT("world_package_path"));
            OutUpdate.Buildings = static_cast<int32>(Obj->GetNumberField(TEXT("buildings")));
            OutUpdate.Triangles = static_cast<int32>(Obj->GetNumberField(TEXT("triangles")));
            bGotSceneUpdate = true;

            if (TargetActor && !OutUpdate.WorldPackagePath.IsEmpty())
            {
                // Seedxel publishes the manifest path. The importer resolves
                // all cell files relative to the containing directory.
                TargetActor->WorldPackageDir = OutUpdate.WorldPackagePath.EndsWith(TEXT(".sxworld.json"))
                    ? FPaths::GetPath(OutUpdate.WorldPackagePath)
                    : OutUpdate.WorldPackagePath;
                USeedxelPackageImporter::ImportPackageToActor(TargetActor, OutSummary);
            }
            else if (!OutUpdate.GlbPath.IsEmpty())
            {
                TArray<FString> Slots;
                USeedxelPackageImporter::InspectMultiMaterialGLB(OutUpdate.GlbPath, Slots, OutSummary);
            }
        }
    }
    return bGotSceneUpdate;
}
