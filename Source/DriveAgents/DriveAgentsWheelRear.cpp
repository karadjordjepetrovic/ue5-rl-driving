// Copyright Epic Games, Inc. All Rights Reserved.

#include "DriveAgentsWheelRear.h"
#include "UObject/ConstructorHelpers.h"

UDriveAgentsWheelRear::UDriveAgentsWheelRear()
{
	AxleType = EAxleType::Rear;
	bAffectedByHandbrake = true;
	bAffectedByEngine = true;
}