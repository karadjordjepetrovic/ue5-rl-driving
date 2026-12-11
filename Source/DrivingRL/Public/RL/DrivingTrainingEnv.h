#pragma once

#include "CoreMinimal.h"
#include "LearningAgentsTrainingEnvironment.h"
#include "RL/OvertakeTracker.h"
#include "DrivingTrainingEnv.generated.h"

class ATrackSpline;
class ADrivingPawn;
class UDrivingTrafficComponent;

/**
 * Car-to-car reward terms (Phase 4). Only matter when car collision is on / other cars are around.
 * Scale reference: driving at 30 m/s earns about +3 per decision step (10 Hz) from the speed reward.
 */
USTRUCT(BlueprintType)
struct DRIVINGRL_API FDrivingTrafficRewards
{
	GENERATED_BODY()

	// --- Impact: once per new collision, grows with closing speed

	/** Fixed part of the penalty for a new collision. */
	UPROPERTY(EditAnywhere, Category = "Impact")
	float ImpactPenalty = -6.0f;

	/** Extra penalty per m/s of closing speed (10 m/s = 36 km/h -> -6 - 10 = -16). Doubled in v5 (was -3 / -0.5). */
	UPROPERTY(EditAnywhere, Category = "Impact")
	float ImpactPenaltyPerMps = -1.0f;

	/** Multiplier on all collision penalties when the other car drove into us. */
	UPROPERTY(EditAnywhere, Category = "Impact", meta = (ClampMin = 0.0, ClampMax = 1.0))
	float VictimScale = 0.2f;

	/** Closing speed that ends the episode when we are at fault. 1000 cm/s = 36 km/h. */
	UPROPERTY(EditAnywhere, Category = "Impact", meta = (Units = "cm/s"))
	float HardCollisionSpeed = 1000.0f;

	UPROPERTY(EditAnywhere, Category = "Impact")
	bool bTerminateOnHardCollision = true;

	// --- Contact: every step the cars are still touching (so pushing through or leaning on a car never pays)

	UPROPERTY(EditAnywhere, Category = "Contact")
	float ContactPenaltyPerStep = -4.0f; // v5: doubled (was -2)

	/** End the episode when still touching another car after this long (pushing / leaning). 0 = never. */
	UPROPERTY(EditAnywhere, Category = "Contact", meta = (Units = "s", ClampMin = 0))
	float ContactTerminateTime = 2.0f;

	// --- Safe distance: before anything happens

	/** Penalty grows linearly as the centre-to-centre distance to the nearest car drops from ProximityDistance to touching. */
	UPROPERTY(EditAnywhere, Category = "Safe distance")
	float ProximityPenalty = -1.0f; // v5: doubled (was -0.5)

	UPROPERTY(EditAnywhere, Category = "Safe distance", meta = (Units = "cm"))
	float ProximityDistance = 500.0f;

	/** Penalty grows as time-to-collision with a car we are closing in on drops below TTCThreshold. */
	UPROPERTY(EditAnywhere, Category = "Safe distance")
	float TTCPenalty = -2.0f; // v5: doubled (was -1)

	UPROPERTY(EditAnywhere, Category = "Safe distance", meta = (Units = "s"))
	float TTCThreshold = 1.5f;

	/**
	 * Tailgating: a car ahead in our path (within +-HeadwayLaneHalfWidth sideways, in front of us) closer than
	 * HeadwayThreshold seconds at our current speed. Penalty grows as the time gap shrinks. 0 = off.
	 */
	UPROPERTY(EditAnywhere, Category = "Safe distance")
	float HeadwayPenalty = -1.0f; // v5: doubled (was -0.5)

	UPROPERTY(EditAnywhere, Category = "Safe distance", meta = (Units = "s"))
	float HeadwayThreshold = 1.0f;

	UPROPERTY(EditAnywhere, Category = "Safe distance", meta = (Units = "cm"))
	float HeadwayLaneHalfWidth = 250.0f;

	/** Subtracted from centre distance to approximate the bumper-to-bumper gap. */
	UPROPERTY(EditAnywhere, Category = "Safe distance", meta = (Units = "cm"))
	float CarLength = 450.0f;

	// --- Comfort

	/**
	 * Penalty per unit of steering change between decisions (steering is -1..1, so a full flip = 2 units). 0 = off.
	 * Use only to FINE-TUNE a policy that already drives: from scratch it punishes exploration noise and
	 * slowed v6 learning ~3x (experiments #15). Try -0.3 when resuming.
	 */
	UPROPERTY(EditAnywhere, Category = "Comfort")
	float SteeringChangePenalty = 0.0f;

	// --- Overtaking

	/** Reward for a clean overtake (no contact around it). Dirty overtakes earn nothing. 0 = off. */
	UPROPERTY(EditAnywhere, Category = "Overtaking")
	float OvertakeReward = 2.0f;

	/** The car must stay behind us this long for the pass to count. */
	UPROPERTY(EditAnywhere, Category = "Overtaking", meta = (Units = "s"))
	float OvertakeConfirmTime = 1.5f;

	/** The same pair can't count again within this time (no pass-repass farming). */
	UPROPERTY(EditAnywhere, Category = "Overtaking", meta = (Units = "s"))
	float OvertakeCooldown = 20.0f;
};

/**
 * Rewards, completions and resets (Learning to Drive parity):
 *  - reward:     velocity along the spline (scale 1000) + -10 when > 800 cm off the centre line
 *  - completion: Termination when > 800 cm off the centre line
 *  - reset:      random point on the track, tutorial jitter, >= 15 m from other cars
 *  - extension:  a flipped car (up vector below FlipUpDot) gets the off-track penalty and is terminated
 *  - Phase 4:    impact / contact / safe-distance penalties and a clean-overtake reward (FDrivingTrafficRewards)
 */
UCLASS()
class DRIVINGRL_API UDrivingTrainingEnv : public ULearningAgentsTrainingEnvironment
{
	GENERATED_BODY()

public:
	UPROPERTY(Transient)
	TObjectPtr<ATrackSpline> Track;

	/** Optional: traffic cars, so resets keep clear of them and they count for overtakes / distances. */
	UPROPERTY(Transient)
	TObjectPtr<UDrivingTrafficComponent> Traffic;

	UPROPERTY(EditAnywhere, Category = "Rewards", meta = (Units = "cm/s"))
	float VelocityRewardScale = 1000.0f;

	UPROPERTY(EditAnywhere, Category = "Rewards")
	float VelocityRewardWeight = 1.0f;

	UPROPERTY(EditAnywhere, Category = "Rewards", meta = (Units = "cm"))
	float OffTrackDistance = 800.0f;

	UPROPERTY(EditAnywhere, Category = "Rewards")
	float OffTrackPenalty = -10.0f;

	/** Penalty per step that grows from 0 to EdgePenalty as the car goes from (OffTrackDistance - EdgeMargin) to OffTrackDistance. 0 = off. */
	UPROPERTY(EditAnywhere, Category = "Rewards")
	float EdgePenalty = 0.0f;

	UPROPERTY(EditAnywhere, Category = "Rewards", meta = (Units = "cm"))
	float EdgeMargin = 150.0f;

	UPROPERTY(EditAnywhere, Category = "Reset", meta = (Units = "cm"))
	float MinSpawnSeparation = 1500.0f;

	/** Not in the tutorial: end the episode when the car is on its side or roof. */
	UPROPERTY(EditAnywhere, Category = "Rewards")
	bool bTerminateWhenFlipped = true;

	/** Dot(car up, world up) below this counts as flipped. 0 = lying on its side. */
	UPROPERTY(EditAnywhere, Category = "Rewards")
	float FlipUpDot = 0.0f;

	/** Give each agent a random top speed every episode (km/h, uniform in [Min, Max]) so faster agents meet slower ones. */
	UPROPERTY(EditAnywhere, Category = "Speed limits")
	bool bRandomSpeedLimits = false;

	UPROPERTY(EditAnywhere, Category = "Speed limits", meta = (EditCondition = "bRandomSpeedLimits", ClampMin = 20))
	float SpeedLimitMinKmh = 70.0f;

	UPROPERTY(EditAnywhere, Category = "Speed limits", meta = (EditCondition = "bRandomSpeedLimits", ClampMin = 20))
	float SpeedLimitMaxKmh = 160.0f;

	/** Only used when other cars exist. */
	UPROPERTY(EditAnywhere, Category = "Rewards")
	FDrivingTrafficRewards TrafficRewards;

	/** false = skip all car-related rewards (impact, contact, distance, tailgating, overtakes). Set off when car collisions are off. */
	bool bTrafficRewardsEnabled = true;

	bool IsFlipped(const AActor* Car) const;

	void SetSeed(int32 Seed) { Rng.Initialize(Seed); }

	/** Counters for logging. */
	int32 NumResets = 0;
	int32 NumTerminations = 0;
	int32 NumFlips = 0;
	int32 NumHardCrashes = 0;
	int32 NumFellThrough = 0;
	int32 NumCleanOvertakes = 0;
	int32 NumDirtyOvertakes = 0;
	int32 NumContactSteps = 0;
	int32 NumStuckContacts = 0;
	int32 NumTailgatingSteps = 0;

	virtual void GatherAgentReward_Implementation(float& OutReward, const int32 AgentId) override;
	virtual void GatherAgentCompletion_Implementation(ELearningAgentsCompletion& OutCompletion, const int32 AgentId) override;
	virtual void ResetAgentEpisode_Implementation(const int32 AgentId) override;

private:
	FRandomStream Rng;

	/** One per agent id. */
	TArray<FOvertakeTracker> Overtakes;
	TArray<float> PrevSteer;

	/** All cars (agents + traffic) with their track distance, rebuilt once per frame. */
	TArray<FTrackedCar> AllCars;
	uint64 AllCarsFrame = MAX_uint64;

	const TArray<FTrackedCar>& GetAllCars();
	float TrafficReward(const ADrivingPawn& Car, int32 AgentId);
};
