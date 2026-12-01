#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "Baseline/PurePursuit.h"
#include "BaselineDriveManager.generated.h"

class ADrivingPawn;
class ATrackSpline;

/**
 * Phase 1: spawns cars on the track and drives them with the pure-pursuit baseline.
 * Logs lap time and deviation from the centre line, so RL policies have something to beat.
 * Place one in the level next to an ATrackSpline.
 */
UCLASS()
class DRIVINGRL_API ABaselineDriveManager : public AActor
{
	GENERATED_BODY()

public:
	ABaselineDriveManager();

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;
	virtual void Tick(float DeltaSeconds) override;

	/** Optional; found automatically if empty. */
	UPROPERTY(EditAnywhere, Category = "Baseline")
	TObjectPtr<ATrackSpline> Track;

	UPROPERTY(EditAnywhere, Category = "Baseline")
	TSubclassOf<ADrivingPawn> CarClass;

	UPROPERTY(EditAnywhere, Category = "Baseline", meta = (ClampMin = 1, ClampMax = 64))
	int32 NumCars = 8;

	UPROPERTY(EditAnywhere, Category = "Baseline")
	int32 Seed = 1234;

	/** Tutorial: reject spawn points closer than this to another car. */
	UPROPERTY(EditAnywhere, Category = "Baseline", meta = (Units = "cm"))
	float MinSpawnSeparation = 1500.0f;

	/** Tutorial: off track beyond this distance from the centre line. */
	UPROPERTY(EditAnywhere, Category = "Baseline", meta = (Units = "cm"))
	float OffTrackDistance = 800.0f;

	/** Same decision rate as the RL agents (tutorial: 0.1 s). */
	UPROPERTY(EditAnywhere, Category = "Baseline", meta = (Units = "s"))
	float DecisionInterval = 0.1f;

	UPROPERTY(EditAnywhere, Category = "Baseline")
	bool bViewFirstCar = true;

	UPROPERTY(EditAnywhere, Category = "Baseline")
	bool bDrawDebug = true;

	UPROPERTY(EditAnywhere, Category = "Baseline")
	FPurePursuitSettings Controller;

private:
	struct FCarStats
	{
		float LastDistance = 0.0f;
		float Progress = 0.0f;
		double LapStartTime = 0.0;
		double DeviationSum = 0.0;
		int32 DeviationSamples = 0;
		float DeviationMax = 0.0f;
		int32 Laps = 0;
		int32 OffTracks = 0;
	};

	UPROPERTY()
	TArray<TObjectPtr<ADrivingPawn>> Cars;

	TArray<FCarStats> Stats;
	TArray<float> LapTimes;
	FRandomStream Rng;

	bool FindSpawnTransform(FTransform& OutTransform) const;
	void ResetCar(int32 Index);
	void StartLap(int32 Index);
	void ViewFirstCar();
};
