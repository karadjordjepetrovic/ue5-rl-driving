using UnrealBuildTool;

public class DrivingRL : ModuleRules
{
	public DrivingRL(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

		PublicDependencyModuleNames.AddRange(new string[]
		{
			"Core",
			"CoreUObject",
			"Engine",
			"ChaosVehicles",
			"PhysicsCore"
		});

		// Learning Agents modules are added in Phase 2, after checking their names in the 5.8 plugin.
	}
}
