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
			"PhysicsCore",
			// Learning Agents (names checked against the 5.8 plugin)
			"Learning",
			"LearningTraining",
			"LearningAgents",
			"LearningAgentsTraining"
		});
	}
}
