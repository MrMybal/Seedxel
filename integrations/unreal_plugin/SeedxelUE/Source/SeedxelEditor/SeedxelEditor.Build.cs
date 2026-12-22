// Copyright (c) 2026 Seedxel / MrMybal. Licensed under MIT.

using UnrealBuildTool;

public class SeedxelEditor : ModuleRules
{
    public SeedxelEditor(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

        PublicDependencyModuleNames.AddRange(new string[]
        {
            "Core",
            "CoreUObject",
            "Engine",
            "UnrealEd",
            "Json",
            "JsonUtilities",
            "Sockets",
            "Networking",
            "SeedxelRuntime"
        });

        PrivateDependencyModuleNames.AddRange(new string[]
        {
            "AssetTools",
            "InterchangeCore",
            "InterchangeEngine",
            "InterchangePipelines"
        });
    }
}
