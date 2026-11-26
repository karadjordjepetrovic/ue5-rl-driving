// Copyright Epic Games, Inc. All Rights Reserved.

#include "DriveAgentsGameMode.h"
#include "DriveAgentsPlayerController.h"

ADriveAgentsGameMode::ADriveAgentsGameMode()
{
	PlayerControllerClass = ADriveAgentsPlayerController::StaticClass();
}
