// Copyright Epic Games, Inc. All Rights Reserved.

#include "DriveAgentsWheelFront.h"
#include "UObject/ConstructorHelpers.h"

UDriveAgentsWheelFront::UDriveAgentsWheelFront()
{
	AxleType = EAxleType::Front;
	bAffectedBySteering = true;
	MaxSteerAngle = 40.f;
}