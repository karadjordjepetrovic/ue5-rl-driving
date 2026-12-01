#pragma once

#include "CoreMinimal.h"
#include "LearningAgentsTrainingEnvironment.h"
#include "DrivingTrainingEnv.generated.h"

class ATrackSpline;

/**
 * Rewards, completions and resets (Learning to Drive parity):
 *  - reward:     velocity along the spline (scale 1000) + -10 when > 800 cm off the centre line
 *  - completion: Termination when > 800 cm off the centre line
 *  - reset:      random point on the track, tutorial jitter, >= 15 m from other cars
 *  - extension:  a flipped car (up vector below FlipUpDot) gets the off-track penalty and is terminated
 */
UCLASS()
class DRIVINGRL_API UDrivingTrainingEnv : public ULearningAgentsTrainingEnvironment
{
	GENERATED_BODY()

public:
	UPROPERTY(Transient)
	TObjectPtr<ATrackSpline> Track;

	UPROPERTY(EditAnywhere, Category = "Rewards", meta = (Units = "cm/s"))
	float VelocityRewardScale = 1000.0f;

	UPROPERTY(EditAnywhere, Category = "Rewards")
	float VelocityRewardWeight = 1.0f;

	UPROPERTY(EditAnywhere, Category = "Rewards", meta = (Units = "cm"))
	float OffTrackDistance = 800.0f;

	UPROPERTY(EditAnywhere, Category = "Rewards")
	float OffTrackPenalty = -10.0f;

	UPROPERTY(EditAnywhere, Category = "Reset", meta = (Units = "cm"))
	float MinSpawnSeparation = 1500.0f;

	/** Not in the tutorial: end the episode when the car is on its side or roof. */
	UPROPERTY(EditAnywhere, Category = "Rewards")
	bool bTerminateWhenFlipped = true;

	/** Dot(car up, world up) below this counts as flipped. 0 = lying on its side. */
	UPROPERTY(EditAnywhere, Category = "Rewards")
	float FlipUpDot = 0.0f;

	bool IsFlipped(const AActor* Car) const;

	void SetSeed(int32 Seed) { Rng.Initialize(Seed); }

	/** Counters for logging. */
	int32 NumResets = 0;
	int32 NumTerminations = 0;
	int32 NumFlips = 0;

	virtual void GatherAgentReward_Implementation(float& OutReward, const int32 AgentId) override;
	virtual void GatherAgentCompletion_Implementation(ELearningAgentsCompletion& OutCompletion, const int32 AgentId) override;
	virtual void ResetAgentEpisode_Implementation(const int32 AgentId) override;

private:
	FRandomStream Rng;
};
