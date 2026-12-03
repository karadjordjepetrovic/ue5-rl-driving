#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "LearningAgentsPolicy.h"
#include "LearningAgentsCritic.h"
#include "LearningAgentsPPOTrainer.h"
#include "LearningAgentsTrainer.h"
#include "LearningAgentsCommunicator.h"
#include "DrivingTrainingManager.generated.h"

class ADrivingPawn;
class ATrackSpline;
class ULearningAgentsManager;
class ULearningAgentsNeuralNetwork;
class UDrivingInteractor;
class UDrivingTrainingEnv;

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
	bool bReady = false;

	FTransform FindSpawnTransform() const;
	void ViewFirstCar();
};
