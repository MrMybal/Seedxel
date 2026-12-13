// Copyright (c) 2026 Seedxel / MrMybal. Licensed under MIT.

using UnrealBuildTool;

public class SeedxelRuntime : ModuleRules
{
    public SeedxelRuntime(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

        PublicDependencyModuleNames.AddRange(new string[]
        {
            "Core",
            "CoreUObject",
            "Engine",
            "Json",
            "JsonUtilities"
        });
    }
}
