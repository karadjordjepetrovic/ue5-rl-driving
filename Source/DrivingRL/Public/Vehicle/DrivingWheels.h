#pragma once

#include "CoreMinimal.h"
#include "ChaosVehicleWheel.h"
#include "DrivingWheels.generated.h"

/** Front wheel. Values copied from the template sports car. */
UCLASS()
class DRIVINGRL_API UDrivingWheelFront : public UChaosVehicleWheel
{
	GENERATED_BODY()

public:
	UDrivingWheelFront();
};

/** Rear (driven) wheel. Values copied from the template sports car. */
UCLASS()
class DRIVINGRL_API UDrivingWheelRear : public UChaosVehicleWheel
{
	GENERATED_BODY()

public:
	UDrivingWheelRear();
};
