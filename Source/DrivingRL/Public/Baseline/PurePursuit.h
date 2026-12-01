#pragma once

#include "CoreMinimal.h"
#include "PurePursuit.generated.h"

class ADrivingPawn;
class ATrackSpline;

/** Tuning for the scripted baseline driver. Units: cm, cm/s, degrees. */
USTRUCT(BlueprintType)
struct DRIVINGRL_API FPurePursuitSettings
{
	GENERATED_BODY()

	/** Look-ahead distance = speed * LookaheadTime, clamped to [Min, Max]. */
	UPROPERTY(EditAnywhere, Category = "Steering", meta = (Units = "s"))
	float LookaheadTime = 0.6f;

	UPROPERTY(EditAnywhere, Category = "Steering", meta = (Units = "cm"))
	float LookaheadMin = 600.0f;

	UPROPERTY(EditAnywhere, Category = "Steering", meta = (Units = "cm"))
	float LookaheadMax = 2500.0f;

	/** Wheel angle that maps to steering input 1.0. */
	UPROPERTY(EditAnywhere, Category = "Steering", meta = (Units = "deg"))
	float MaxSteerAngle = 40.0f;

	UPROPERTY(EditAnywhere, Category = "Steering")
	float SteerGain = 1.0f;

	/** How far ahead to scan for corners when choosing a target speed. */
	UPROPERTY(EditAnywhere, Category = "Speed", meta = (Units = "cm"))
	float CornerPreview = 3000.0f;

	/** Heading change within the preview at which the car is at MinSpeed. */
	UPROPERTY(EditAnywhere, Category = "Speed", meta = (Units = "deg"))
	float CornerAngleForMinSpeed = 60.0f;

	UPROPERTY(EditAnywhere, Category = "Speed", meta = (Units = "cm/s"))
	float MaxSpeed = 3000.0f;

	UPROPERTY(EditAnywhere, Category = "Speed", meta = (Units = "cm/s"))
	float MinSpeed = 1200.0f;

	/** ThrottleBrake input per cm/s of speed error. */
	UPROPERTY(EditAnywhere, Category = "Speed")
	float SpeedGain = 0.002f;
};

struct DRIVINGRL_API FDriveCommand
{
	float Steer = 0.0f;
	float ThrottleBrake = 0.0f;

	/** Debug only. */
	FVector TargetPoint = FVector::ZeroVector;
	float TargetSpeed = 0.0f;
};

namespace PurePursuit
{
	/** Geometric pure-pursuit steering plus corner-aware speed control. Stateless. */
	DRIVINGRL_API FDriveCommand Compute(const ADrivingPawn& Car, const ATrackSpline& Track, const FPurePursuitSettings& Settings);
}
