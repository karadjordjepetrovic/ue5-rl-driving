#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "LearningAgentsPolicy.h"
#include "LearningAgentsCritic.h"
#include "LearningAgentsPPOTrainer.h"
#include "LearningAgentsTrainer.h"
#include "LearningAgentsCommunicator.h"
#include "Sensors/RaySensorComponent.h"
#include "RL/DrivingInteractor.h"
#include "RL/DrivingTrainingEnv.h"
#include "DrivingTrainingManager.generated.h"

class ADrivingPawn;
class ATrackSpline;
class ULearningAgentsManager;
class ULearningAgentsNeuralNetwork;
class UDrivingInteractor;
class UDrivingTrainingEnv;
class UDrivingTrafficComponent;

UENUM()
enum class EDrivingMode : uint8
{
	/** PPO training with the Python trainer subprocess. */
	Train,
	/** Run the trained policy, no Python, no exploration noise. */
	Infer,
	/** Do nothing (e.g. while a DrivingEvalManager runs in the same level). */
	Disabled,
};

/**
 * The whole Learning to Drive setup in one actor (the tutorial's BP_SportsCarManager):
 * spawns the cars, builds interactor / policy / critic / training env / PPO trainer,
 * and runs training or inference every decision tick.
 * Place one in the level next to an ATrackSpline. Remove the BaselineDriveManager first.
 */
UCLASS()
class DRIVINGRL_API ADrivingTrainingManager : public AActor
{
	GENERATED_BODY()

public:
	ADrivingTrainingManager();

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;
	virtual void Tick(float DeltaSeconds) override;

	// --- Setup

	UPROPERTY(EditAnywhere, Category = "Driving")
	EDrivingMode Mode = EDrivingMode::Train;

	/** Optional; found automatically if empty. */
	UPROPERTY(EditAnywhere, Category = "Driving")
	TObjectPtr<ATrackSpline> Track;

	UPROPERTY(EditAnywhere, Category = "Driving")
	TSubclassOf<ADrivingPawn> CarClass;

	/** Tutorial: 32. */
	UPROPERTY(EditAnywhere, Category = "Driving", meta = (ClampMin = 1, ClampMax = 256))
	int32 NumAgents = 32;

	/** Tutorial: manager tick interval 0.1 s. */
	UPROPERTY(EditAnywhere, Category = "Driving", meta = (Units = "s"))
	float DecisionInterval = 0.1f;

	UPROPERTY(EditAnywhere, Category = "Driving")
	int32 Seed = 1234;

	UPROPERTY(EditAnywhere, Category = "Driving")
	bool bViewFirstCar = true;

	// --- Observations

	/** false = stage A (base tutorial), true = stage B (look-ahead). Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Driving|Observations")
	bool bUseLookahead = false;

	/** Stage B: how far ahead the samples reach, in cm (tutorial 3000 = 30 m). Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Driving|Observations", meta = (EditCondition = "bUseLookahead", ClampMin = 500))
	float LookaheadHorizon = 3000.0f;

	/** Stage B: distance between samples, in cm (tutorial 500 = 5 m). Samples = horizon / spacing + 1. */
	UPROPERTY(EditAnywhere, Category = "Driving|Observations", meta = (EditCondition = "bUseLookahead", ClampMin = 100))
	float LookaheadSpacing = 500.0f;

	/** Replace the track samples (perfect map) with lane perception: lane offset, heading, edge distances, curvature ahead. Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Driving|Observations")
	bool bUseLaneSensor = false;

	UPROPERTY(EditAnywhere, Category = "Driving|Observations", meta = (EditCondition = "bUseLaneSensor"))
	FLaneSensorSettings LaneSensor;

	/** Own state as inputs: top speed (speed limit), current steering, current throttle/brake. Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Driving|Observations")
	bool bUseEgoState = false;

	/** Phase 4: LiDAR-style ray fan around each car (sees other cars, with closing speed). Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Driving|Observations")
	bool bUseRaySensor = false;

	/** Copied to every car's sensor. NumRays changes the network input: needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Driving|Observations", meta = (EditCondition = "bUseRaySensor"))
	FRaySensorSettings RaySensor;

	/** Draw the viewed car's rays (green = nothing, red = car, yellow = other). */
	UPROPERTY(EditAnywhere, Category = "Driving|Observations", meta = (EditCondition = "bUseRaySensor"))
	bool bDrawRays = true;

	// --- Collisions

	/** Phase 4: cars collide with each other (agents and traffic). Off = tutorial behaviour (pass through). */
	UPROPERTY(EditAnywhere, Category = "Driving|Collisions")
	bool bCarCollisions = false;

	/** Impact, contact, safe-distance and overtake rewards. Reward changes keep the network shape: you can resume training. */
	UPROPERTY(EditAnywhere, Category = "Driving|Collisions")
	FDrivingTrafficRewards TrafficRewards;

	/**
	 * Each agent gets a random top speed per episode (hidden from the policy, like a different engine),
	 * so agents on the racing line catch up with each other. Doesn't change the network: training can resume.
	 */
	UPROPERTY(EditAnywhere, Category = "Driving|Collisions")
	bool bRandomSpeedLimits = false;

	UPROPERTY(EditAnywhere, Category = "Driving|Collisions", meta = (EditCondition = "bRandomSpeedLimits", ClampMin = 20))
	float SpeedLimitMinKmh = 70.0f;

	/** B60 averages ~105 km/h on the Time Trial track; 160 is effectively unlimited. */
	UPROPERTY(EditAnywhere, Category = "Driving|Collisions", meta = (EditCondition = "bRandomSpeedLimits", ClampMin = 20))
	float SpeedLimitMaxKmh = 160.0f;

	/** Slower scripted cars to avoid / overtake. Select this component to set NumTrafficCars (0 = none) and speeds. */
	UPROPERTY(VisibleAnywhere, Category = "Driving|Traffic")
	TObjectPtr<UDrivingTrafficComponent> Traffic;

	// --- Networks. Assign data assets (Misc > Data Asset > LearningAgentsNeuralNetwork) to keep weights.

	UPROPERTY(EditAnywhere, Category = "Driving|Networks")
	TObjectPtr<ULearningAgentsNeuralNetwork> EncoderNetwork;

	UPROPERTY(EditAnywhere, Category = "Driving|Networks")
	TObjectPtr<ULearningAgentsNeuralNetwork> PolicyNetwork;

	UPROPERTY(EditAnywhere, Category = "Driving|Networks")
	TObjectPtr<ULearningAgentsNeuralNetwork> DecoderNetwork;

	UPROPERTY(EditAnywhere, Category = "Driving|Networks")
	TObjectPtr<ULearningAgentsNeuralNetwork> CriticNetwork;

	/** true = start from random weights (overwrites the assets!). Turn off to resume training. */
	UPROPERTY(EditAnywhere, Category = "Driving|Networks")
	bool bReinitializeNetworks = true;

	// --- Settings structs: defaults already equal the tutorial's values.

	UPROPERTY(EditAnywhere, Category = "Driving|Settings")
	FLearningAgentsPolicySettings PolicySettings;

	UPROPERTY(EditAnywhere, Category = "Driving|Settings")
	FLearningAgentsCriticSettings CriticSettings;

	UPROPERTY(EditAnywhere, Category = "Driving|Settings")
	FLearningAgentsPPOTrainerSettings TrainerSettings;

	UPROPERTY(EditAnywhere, Category = "Driving|Settings")
	FLearningAgentsPPOTrainingSettings TrainingSettings;

	UPROPERTY(EditAnywhere, Category = "Driving|Settings")
	FLearningAgentsTrainingGameSettings TrainingGameSettings;

	UPROPERTY(EditAnywhere, Category = "Driving|Settings")
	FLearningAgentsTrainerProcessSettings TrainerProcessSettings;

	UPROPERTY(EditAnywhere, Category = "Driving|Settings")
	FLearningAgentsSharedMemoryCommunicatorSettings SharedMemorySettings;

	/** Inference only: respawn cars that leave the track, like training does. */
	UPROPERTY(EditAnywhere, Category = "Driving|Inference", meta = (Units = "cm"))
	float InferenceOffTrackDistance = 800.0f;

private:
	UPROPERTY(VisibleAnywhere, Category = "Driving")
	TObjectPtr<ULearningAgentsManager> AgentManager;

	UPROPERTY(Transient)
	TObjectPtr<UDrivingInteractor> Interactor;

	UPROPERTY(Transient)
	TObjectPtr<ULearningAgentsPolicy> Policy;

	UPROPERTY(Transient)
	TObjectPtr<ULearningAgentsCritic> Critic;

	UPROPERTY(Transient)
	TObjectPtr<UDrivingTrainingEnv> TrainingEnv;

	UPROPERTY(Transient)
	TObjectPtr<ULearningAgentsPPOTrainer> Trainer;

	UPROPERTY(Transient)
	TArray<TObjectPtr<ADrivingPawn>> Cars;

	FRandomStream SpawnRng;
	double LastStatsTime = 0.0;
	double LastStatsSimTime = 0.0;
	struct FStatsSnapshot
	{
		int32 Collisions = 0;
		int32 AtFault = 0;
		int32 HardCrashes = 0;
		int32 ContactSteps = 0;
		int32 CleanOvertakes = 0;
		int32 DirtyOvertakes = 0;
	};
	FStatsSnapshot LastStats;
	bool bReady = false;

	FTransform FindSpawnTransform(const AActor* Ignore = nullptr) const;
	void ClearContacts();
	void ViewFirstCar();
};
