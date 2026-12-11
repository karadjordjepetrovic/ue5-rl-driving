#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "RaySensorComponent.generated.h"

UENUM(BlueprintType)
enum class ERayPattern : uint8
{
	/** Rays fanning out from the car centre in a full circle (NumRays, Range, ForwardFocus). */
	Ring,
	/** Parallel beams from the car's body edges: a row to the front, left, right and back (each with its own count, spacing and range). */
	Parallel,
	/**
	 * Evenly spaced rays from the car centre (ray 0 straight ahead), each as long as a teardrop shape around the car:
	 * long at the front tip, falling off quickly towards the sides, short at the sides and rounded at the back.
	 */
	Droplet,
};

/** LiDAR-style rays around the car. Changing the pattern or ray counts changes the network inputs: needs fresh networks. */
USTRUCT(BlueprintType)
struct DRIVINGRL_API FRaySensorSettings
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, Category = "Rays")
	ERayPattern Pattern = ERayPattern::Ring;

	/**
	 * false = rays pass through cars and only hit the world (road, kerbs, walls). For curriculum stage 1
	 * (driving alone, collisions off): the agent then never sees cars instead of learning to ignore them.
	 * Doesn't change the network inputs, so stage 2 can continue from the same weights with this on.
	 */
	UPROPERTY(EditAnywhere, Category = "Rays")
	bool bDetectCars = true;

	/** Ring: rays in a full 360 degree ring around the car. */
	UPROPERTY(EditAnywhere, Category = "Rays", meta = (ClampMin = 4, ClampMax = 256))
	int32 NumRays = 36;

	/** Maximum distance a ray can see. */
	UPROPERTY(EditAnywhere, Category = "Rays", meta = (Units = "cm", ClampMin = 100))
	float Range = 4000.0f;

	/** Ray height above the car origin (roughly bumper / bonnet height). */
	UPROPERTY(EditAnywhere, Category = "Rays", meta = (Units = "cm"))
	float HeightOffset = 60.0f;

	/** 1 = evenly spread rays. > 1 = more rays towards the front, fewer behind (1.5 is a good start). */
	UPROPERTY(EditAnywhere, Category = "Rays", meta = (ClampMin = 1.0, ClampMax = 4.0))
	float ForwardFocus = 1.5f;

	// --- Parallel pattern. Rays start at the body edge, so a reading is the real gap to the obstacle.

	UPROPERTY(EditAnywhere, Category = "Rays|Parallel", meta = (ClampMin = 0, ClampMax = 32))
	int32 FrontRays = 5;

	/** Sideways distance between neighbouring front rays (5 x 45 cm covers about the car's width). */
	UPROPERTY(EditAnywhere, Category = "Rays|Parallel", meta = (Units = "cm"))
	float FrontSpacing = 45.0f;

	UPROPERTY(EditAnywhere, Category = "Rays|Parallel", meta = (Units = "cm", ClampMin = 100))
	float FrontRange = 6000.0f;

	/** Rays per side (left and right each). */
	UPROPERTY(EditAnywhere, Category = "Rays|Parallel", meta = (ClampMin = 0, ClampMax = 32))
	int32 SideRays = 3;

	/** Distance along the car between neighbouring side rays (3 x 180 cm = front, middle, rear). */
	UPROPERTY(EditAnywhere, Category = "Rays|Parallel", meta = (Units = "cm"))
	float SideSpacing = 180.0f;

	UPROPERTY(EditAnywhere, Category = "Rays|Parallel", meta = (Units = "cm", ClampMin = 100))
	float SideRange = 500.0f;

	UPROPERTY(EditAnywhere, Category = "Rays|Parallel", meta = (ClampMin = 0, ClampMax = 32))
	int32 BackRays = 3;

	UPROPERTY(EditAnywhere, Category = "Rays|Parallel", meta = (Units = "cm"))
	float BackSpacing = 60.0f;

	UPROPERTY(EditAnywhere, Category = "Rays|Parallel", meta = (Units = "cm", ClampMin = 100))
	float BackRange = 1000.0f;

	/** Car body half length / half width: where the parallel rays start. */
	UPROPERTY(EditAnywhere, Category = "Rays|Parallel", meta = (Units = "cm"))
	float BodyHalfLength = 230.0f;

	UPROPERTY(EditAnywhere, Category = "Rays|Parallel", meta = (Units = "cm"))
	float BodyHalfWidth = 95.0f;

	// --- Droplet pattern

	/** Rays evenly around the car, ray 0 straight ahead. Use a multiple of 4 so front, right, back and left each get a ray (20 = every 18 degrees). */
	UPROPERTY(EditAnywhere, Category = "Rays|Droplet", meta = (ClampMin = 4, ClampMax = 128))
	int32 DropletRays = 20;

	/**
	 * Extra rays at the front: splits this many of the gaps on EACH side of straight ahead in half.
	 * 2 with 20 rays adds +-9 and +-27 degrees (24 rays in total). 0 = evenly spaced only.
	 */
	UPROPERTY(EditAnywhere, Category = "Rays|Droplet", meta = (ClampMin = 0, ClampMax = 8))
	int32 DropletDenseFrontGaps = 2;

	/** Length of the straight-ahead ray (the droplet's tip). */
	UPROPERTY(EditAnywhere, Category = "Rays|Droplet", meta = (Units = "cm", ClampMin = 100))
	float DropletFrontRange = 6000.0f;

	/** Length of the rays straight left and right. */
	UPROPERTY(EditAnywhere, Category = "Rays|Droplet", meta = (Units = "cm", ClampMin = 100))
	float DropletSideRange = 500.0f;

	/** Length of the straight-back ray. */
	UPROPERTY(EditAnywhere, Category = "Rays|Droplet", meta = (Units = "cm", ClampMin = 100))
	float DropletBackRange = 1000.0f;

	/** How pointed the front is: higher = the range drops faster away from straight ahead. 4 gives about 50 m at 18 degrees, 28 m at 36, 12 m at 54. */
	UPROPERTY(EditAnywhere, Category = "Rays|Droplet", meta = (ClampMin = 1.0, ClampMax = 16.0))
	float DropletTipSharpness = 4.0f;

	/** All droplet ray directions, in degrees from straight ahead (+ = right), sorted from -180 to 180. */
	void GetDropletAngles(TArray<float>& OutAngles) const
	{
		OutAngles.Reset();
		const int32 Num = FMath::Max(1, DropletRays);
		const float Step = 360.0f / Num;
		for (int32 i = 0; i < Num; ++i)
		{
			const float Angle = Step * i;
			OutAngles.Add(Angle > 180.0f ? Angle - 360.0f : Angle);
		}
		for (int32 Gap = 0; Gap < FMath::Min(DropletDenseFrontGaps, Num / 2); ++Gap)
		{
			OutAngles.Add(Step * (Gap + 0.5f));
			OutAngles.Add(-Step * (Gap + 0.5f));
		}
		OutAngles.Sort();
	}

	/** Droplet length for a direction (degrees from straight ahead): front half Side + (Front - Side) * cos^Sharpness, back half Side + (Back - Side) * cos^2. */
	float GetDropletRange(float AngleDeg) const
	{
		const float C = FMath::Cos(FMath::DegreesToRadians(AngleDeg));
		return C >= 0.0f
			? DropletSideRange + (DropletFrontRange - DropletSideRange) * FMath::Pow(C, DropletTipSharpness)
			: DropletSideRange + (DropletBackRange - DropletSideRange) * C * C;
	}

	/** Total number of rays for the current pattern (this is the network input size per ray channel). */
	int32 GetNumRays() const
	{
		switch (Pattern)
		{
		case ERayPattern::Parallel: return FMath::Max(1, FrontRays + 2 * SideRays + BackRays);
		case ERayPattern::Droplet:  return FMath::Max(1, DropletRays) + 2 * FMath::Min(DropletDenseFrontGaps, FMath::Max(1, DropletRays) / 2);
		default:                    return FMath::Max(1, NumRays);
		}
	}

	/** Closing speed is divided by this before going into the network. */
	UPROPERTY(EditAnywhere, Category = "Rays", meta = (Units = "cm/s", ClampMin = 1))
	float ClosingSpeedScale = 2000.0f;

	/** Realism: Gaussian noise added to each ray distance (standard deviation). 0 = perfect sensor. */
	UPROPERTY(EditAnywhere, Category = "Rays|Noise", meta = (Units = "cm", ClampMin = 0))
	float RangeNoise = 0.0f;

	/** Realism: chance that a ray returns nothing (no hit) this scan. 0 = perfect sensor. */
	UPROPERTY(EditAnywhere, Category = "Rays|Noise", meta = (ClampMin = 0.0, ClampMax = 1.0))
	float DropoutChance = 0.0f;
};

/** One ray's result. */
struct FRayReading
{
	/** Hit distance / Range, 1 = nothing hit. */
	float Distance01 = 1.0f;
	/** 1 if the ray hit another car, else 0. */
	float IsCar = 0.0f;
	/** Speed at which the hit object approaches along the ray, cm/s (+ = getting closer). Radar-like. 0 if nothing hit. */
	float ClosingSpeed = 0.0f;
};

/**
 * Ray fan sensor (LiDAR/radar style). The car only knows what its rays hit: occluded cars are invisible.
 * Scan() is called on demand (by the interactor at the decision rate), so an unused sensor costs nothing.
 */
UCLASS(ClassGroup = (Driving), meta = (BlueprintSpawnableComponent))
class DRIVINGRL_API URaySensorComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	URaySensorComponent();

	UPROPERTY(EditAnywhere, Category = "Sensor")
	FRaySensorSettings Settings;

	/** Draw the rays: green = nothing, red = car, yellow = anything else. */
	UPROPERTY(EditAnywhere, Category = "Sensor")
	bool bDrawDebug = false;

	/** How long debug lines stay visible (set to the decision interval). */
	UPROPERTY(EditAnywhere, Category = "Sensor", meta = (Units = "s"))
	float DebugLifetime = 0.1f;

	void SetNoiseSeed(int32 Seed) { NoiseRng.Initialize(Seed); }

	/** Cast all rays now and store the readings. */
	void Scan();

	const TArray<FRayReading>& GetReadings() const { return Readings; }

	/** Direction of a ray relative to the car's forward direction, in degrees (0 = straight ahead, + = right). */
	float GetRayAngle(int32 Index) const;

	/** Ray geometry in the car's frame (cm): start point, unit direction, and range. */
	void GetRayLocal(int32 Index, FVector& OutStart, FVector& OutDir, float& OutRange) const;

private:
	TArray<FRayReading> Readings;
	FRandomStream NoiseRng;
};
