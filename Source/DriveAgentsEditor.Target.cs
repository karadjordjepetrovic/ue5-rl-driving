// Copyright Epic Games, Inc. All Rights Reserved.

using UnrealBuildTool;
using System.Collections.Generic;

public class DriveAgentsEditorTarget : TargetRules
{
	public DriveAgentsEditorTarget(TargetInfo Target) : base(Target)
	{
		Type = TargetType.Editor;
		DefaultBuildSettings = BuildSettingsVersion.V7;
		IncludeOrderVersion = EngineIncludeOrderVersion.Unreal5_8;
		ExtraModuleNames.Add("DriveAgents");
		ExtraModuleNames.Add("DrivingRL");
		ExtraModuleNames.Add("DrivingRLShaders");
	}
}
