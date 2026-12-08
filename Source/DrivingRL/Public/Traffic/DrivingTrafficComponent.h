#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "Baseline/PurePursuit.h"
#include "DrivingTrafficComponent.generated.h"

class ADrivingPawn;
class ATrackSpline;

/**
 * Slower scripted cars (pure pursuit autopilot) for the agents to avoid and overtake.
 * Each traffic car gets a random top speed. Traffic cars that leave the track, flip or get stuck are respawned.
 * Owned by the training / eval manager, which calls SpawnTraffic() and UpdateTraffic().
 */
UCLASS(ClassGroup = (Driving))
class DRIVINGRL_API UDrivingTrafficComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UDrivingTrafficComponent();

	/** 0 = no traffic. */
	UPROPERTY(EditAnywhere, Category = "Traffic", meta = (ClampMin = 0, ClampMax = 64))
	int32 NumTrafficCars = 0;

	/** Each traffic car's speed is a random fraction in [Min, Max] of the controller's MaxSpeed/MinSpeed. */
	UPROPERTY(EditAnywhere, Category = "Traffic", meta = (ClampMin = 0.1, ClampMax = 1.5))
	float SpeedFractionMin = 0.4f;

	UPROPERTY(EditAnywhere, Category = "Traffic", meta = (ClampMin = 0.1, ClampMax = 1.5))
	float SpeedFractionMax = 0.8f;

	/** Pick a new random speed every time a traffic car respawns. */
	UPROPERTY(EditAnywhere, Category = "Traffic")
	bool bNewSpeedOnRespawn = true;

	/** The scripted driver (same as the Phase 1 baseline). */
	UPROPERTY(EditAnywhere, Category = "Traffic")
	FPurePursuitSettings Controller;

	/** Minimum distance to any other car when (re)spawning. */
	UPROPERTY(EditAnywhere, Category = "Traffic", meta = (Units = "cm"))
	float SpawnClearance = 2000.0f;

	UPROPERTY(EditAnywhere, Category = "Traffic", meta = (Units = "cm"))
	float OffTrackDistance = 800.0f;

	/** Respawn a traffic car slower than StuckSpeed for this long. */
	UPROPERTY(EditAnywhere, Category = "Traffic", meta = (Units = "s"))
	float StuckTime = 5.0f;

	UPROPERTY(EditAnywhere, Category = "Traffic", meta = (Units = "cm/s"))
	float StuckSpeed = 200.0f;

	/**
	 * Spawn the traffic cars on the centre line.
	 * @param AvoidCars  cars to keep SpawnClearance away from (the agents); kept for respawns.
	 */
	void SpawnTraffic(ATrackSpline* InTrack, TSubclassOf<ADrivingPawn> CarClass, const TArray<ADrivingPawn*>& AvoidCars, bool bCarCollision, int32 Seed);

	/** Respawn cars that left the track, flipped or are stuck. Call regularly (e.g. every decision tick). */
	void UpdateTraffic(float DeltaSeconds);

	const TArray<TObjectPtr<ADrivingPawn>>& GetTrafficCars() const { return TrafficCars; }

	/** true if Location is at least Clearance away from every traffic and avoid car (except Ignore). */
	bool IsClear(const FVector& Location, float Clearance, const AActor* Ignore = nullptr) const;

	int32 GetNumRespawns() const { return NumRespawns; }

private:
	UPROPERTY(Transient)
	TObjectPtr<ATrackSpline> Track;

	UPROPERTY(Transient)
	TArray<TObjectPtr<ADrivingPawn>> TrafficCars;

	TArray<TWeakObjectPtr<ADrivingPawn>> Avoid;
	TArray<float> StuckTimers;
	FRandomStream Rng;
	int32 NumRespawns = 0;

	FTransform FindClearTransform(const AActor* Ignore) const;
	FPurePursuitSettings MakeController();
};
