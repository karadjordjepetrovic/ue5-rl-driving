// Copyright Epic Games, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "DriveAgentsPawn.h"
#include "DriveAgentsSportsCar.generated.h"

/**
 *  Sports car wheeled vehicle implementation
 */
UCLASS(abstract)
class ADriveAgentsSportsCar : public ADriveAgentsPawn
{
	GENERATED_BODY()
	
public:

	ADriveAgentsSportsCar();
};
