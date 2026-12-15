using UnrealBuildTool;

// Global compute shaders for the neural upscaler (Phase 5C). Loads at PostConfigInit so the
// shader folder is mapped before Unreal compiles its global shaders.
public class DrivingRLShaders : ModuleRules
{
	public DrivingRLShaders(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "RenderCore", "RHI" });
		PrivateDependencyModuleNames.AddRange(new string[] { "Projects" });
	}
}
