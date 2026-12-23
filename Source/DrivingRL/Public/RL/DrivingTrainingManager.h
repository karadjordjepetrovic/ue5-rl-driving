#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "LearningAgentsPolicy.h"
#include "LearningAgentsCritic.h"
#include "LearningAgentsPPOTrainer.h"
#include "LearningAgentsTrainer.h"
#include "LearningAgentsCommunicator.h"
#include "LearningAgentsImitationTrainer.h"
#include "LearningAgentsRecorder.h"
#include "Baseline/PurePursuit.h"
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
class ULearningAgentsRecording;
class UDrivingRecordController;

UENUM()
enum class EDrivingMode : uint8
{
	/** PPO training with the Python trainer subprocess. */
	Train,
	/** Run the trained policy, no Python, no exploration noise. */
	Infer,
	/** Do nothing (e.g. while a DrivingEvalManager runs in the same level). */
	Disabled,
	/** Imitation learning, step 1: someone else drives (Record Driver), the student's observations + those controls go into the Recording asset. */
	Record,
	/** Imitation learning, step 2: train the student networks on the Recording asset (behaviour cloning). No cars. */
	Clone,
};

UENUM()
enum class EDrivingRecordDriver : uint8
{
	/** A trained policy with its own observations (Teacher settings), e.g. the map-based TTR3. */
	Teacher,
	/** The scripted pure-pursuit controller (Record Baseline Controller). */
	Baseline,
};

/** The policy that drives while recording. Its observations must match how ITS networks were trained. */
USTRUCT(BlueprintType)
struct DRIVINGRL_API FDrivingTeacherSettings
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, Category = "Teacher")
	TObjectPtr<ULearningAgentsNeuralNetwork> EncoderNetwork;

	UPROPERTY(EditAnywhere, Category = "Teacher")
	TObjectPtr<ULearningAgentsNeuralNetwork> PolicyNetwork;

	UPROPERTY(EditAnywhere, Category = "Teacher")
	TObjectPtr<ULearningAgentsNeuralNetwork> DecoderNetwork;

	UPROPERTY(EditAnywhere, Category = "Teacher")
	bool bUseLookahead = true;

	UPROPERTY(EditAnywhere, Category = "Teacher", meta = (EditCondition = "bUseLookahead"))
	float LookaheadHorizon = 6000.0f;

	UPROPERTY(EditAnywhere, Category = "Teacher", meta = (EditCondition = "bUseLookahead"))
	float LookaheadSpacing = 500.0f;

	UPROPERTY(EditAnywhere, Category = "Teacher")
	bool bUseLaneSensor = false;

	UPROPERTY(EditAnywhere, Category = "Teacher", meta = (EditCondition = "bUseLaneSensor"))
	FLaneSensorSettings LaneSensor;

	UPROPERTY(EditAnywhere, Category = "Teacher")
	bool bUseEgoState = false;

	/** The teacher reads the car's second ray sensor, so its layout can differ from the student's (TTR3: 36-ray ring). */
	UPROPERTY(EditAnywhere, Category = "Teacher")
	bool bUseRaySensor = true;

	UPROPERTY(EditAnywhere, Category = "Teacher", meta = (EditCondition = "bUseRaySensor"))
	FRaySensorSettings RaySensor;

	/** Memory must match the teacher's training (TTR3: NoMemoryCell). */
	UPROPERTY(EditAnywhere, Category = "Teacher")
	FLearningAgentsPolicySettings PolicySettings;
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

	/** Track centre line samples (the perfect map). Off = no map: Phase 6D agents drive from sensors and perception only. Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Driving|Observations")
	bool bUseTrackObservation = true;

	/** Phase 6D: IMU inputs (gyroscope yaw rate, accelerometer). Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Driving|Observations")
	bool bUseImu = false;

	/** Phase 6D: forward radar inputs (range and closing speed of the car ahead). Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Driving|Observations")
	bool bUseRadar = false;

	/** Phase 6D: perception inputs -- road-edge rays + nearest objects (Truth for training, Live with the camera + LiDAR stack). Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Driving|Observations")
	bool bUsePerception = false;

	UPROPERTY(EditAnywhere, Category = "Driving|Observations", meta = (EditCondition = "bUsePerception"))
	FDrivingPerceptionObsSettings Perception;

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

	/** Per-step penalty for driving within Edge Margin of the off-track limit (grows to this value at the limit). 0 = off. */
	UPROPERTY(EditAnywhere, Category = "Driving|Collisions")
	float EdgePenalty = -1.0f;

	UPROPERTY(EditAnywhere, Category = "Driving|Collisions", meta = (Units = "cm"))
	float EdgeMargin = 150.0f;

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

	/** Train: start the critic from random weights even when resuming (needed after Clone, which trains no critic). */
	UPROPERTY(EditAnywhere, Category = "Driving|Networks")
	bool bReinitializeCritic = false;

	// --- Imitation learning (Record / Clone modes)

	/** Recording asset (Misc > Data Asset > LearningAgentsRecording). Record writes it, Clone reads it. Save it after recording. */
	UPROPERTY(EditAnywhere, Category = "Driving|Imitation")
	TObjectPtr<ULearningAgentsRecording> Recording;

	/** Record: true = start a new recording (overwrites the asset's contents), false = add to what is already in it. */
	UPROPERTY(EditAnywhere, Category = "Driving|Imitation")
	bool bReinitializeRecording = true;

	UPROPERTY(EditAnywhere, Category = "Driving|Imitation")
	EDrivingRecordDriver RecordDriver = EDrivingRecordDriver::Teacher;

	UPROPERTY(EditAnywhere, Category = "Driving|Imitation")
	FDrivingTeacherSettings Teacher;

	/**
	 * Editor only: write the network assets (Train, Clone) and the Recording asset (Record) to disk when Play stops,
	 * and the networks every Auto Save Minutes while training, so the results survive a closed editor without Save All.
	 */
	UPROPERTY(EditAnywhere, Category = "Driving|Saving")
	bool bAutoSave = true;

	/** Real-time minutes between saves while training/cloning (0 = only when Play stops). */
	UPROPERTY(EditAnywhere, Category = "Driving|Saving", meta = (EditCondition = "bAutoSave", ClampMin = "0"))
	float AutoSaveMinutes = 30.0f;

	/**
	 * Record with DAgger: the STUDENT (Encoder/Policy/Decoder networks above, e.g. the clone) drives, and the teacher only
	 * labels what it would have done in the student's situation. The recording then contains recoveries from the
	 * student's own mistakes. Needs Record Driver = Teacher. Use Reinitialize Recording off to add to the earlier data.
	 */
	UPROPERTY(EditAnywhere, Category = "Driving|Imitation", meta = (EditCondition = "RecordDriver == EDrivingRecordDriver::Teacher"))
	bool bDAgger = false;

	/** DAgger: share of the cars the teacher still drives (the first cars); the student drives the rest. 0 = the student drives every car. */
	UPROPERTY(EditAnywhere, Category = "Driving|Imitation", meta = (EditCondition = "bDAgger", ClampMin = "0", ClampMax = "1"))
	float DAggerTeacherShare = 0.5f;

	UPROPERTY(EditAnywhere, Category = "Driving|Imitation")
	FPurePursuitSettings RecordBaselineController;

	UPROPERTY(EditAnywhere, Category = "Driving|Imitation")
	FLearningAgentsImitationTrainerSettings ImitationSettings;

	UPROPERTY(EditAnywhere, Category = "Driving|Imitation")
	FLearningAgentsImitationTrainerTrainingSettings ImitationTrainingSettings;

	/** Behaviour cloning trainer script (learning_core.train_behavior_cloning). */
	UPROPERTY(EditAnywhere, Category = "Driving|Imitation")
	FLearningAgentsTrainerProcessSettings CloneProcessSettings;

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

	// Imitation learning
	UPROPERTY(VisibleAnywhere, Category = "Driving")
	TObjectPtr<ULearningAgentsManager> TeacherManager;

	UPROPERTY(Transient)
	TObjectPtr<UDrivingInteractor> TeacherInteractor;

	UPROPERTY(Transient)
	TObjectPtr<ULearningAgentsPolicy> TeacherPolicy;

	UPROPERTY(Transient)
	TObjectPtr<ULearningAgentsRecorder> Recorder;

	UPROPERTY(Transient)
	TObjectPtr<UDrivingRecordController> RecordController;

	UPROPERTY(Transient)
	TObjectPtr<ULearningAgentsImitationTrainer> ImitationTrainer;

	int64 RecordedSteps = 0;
	bool bCloneStarted = false;
	bool bCloneDone = false;

	bool SetupTeacher();
	int32 GetNumDAggerTeacherCars() const;
	void SaveLearningAssets(const TCHAR* Why);
	void TickRecord();
	void TickClone();
	void RespawnLostCars();

	FRandomStream SpawnRng;
	double LastStatsTime = 0.0;
	double LastAutoSaveTime = 0.0;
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
