#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "Baseline/PurePursuit.h"
#include "LearningAgentsPolicy.h"
#include "Sensors/RaySensorComponent.h"
#include "RL/DrivingInteractor.h"
#include "RL/OvertakeTracker.h"
#include "DrivingEvalManager.generated.h"

class ADrivingPawn;
class ATrackSpline;
class ULearningAgentsManager;
class ULearningAgentsNeuralNetwork;
class UDrivingInteractor;
class UDrivingTrafficComponent;

UENUM()
enum class EEvalDriver : uint8
{
	/** Scripted pure-pursuit controller (experiments #1). */
	Baseline,
	/** Trained Learning Agents policy, no exploration noise. */
	Policy,
};

/**
 * Phase 3 evaluation harness. Same conditions for every driver:
 *  - cars start evenly spaced on the centre line, facing along the track (no randomness)
 *  - fixed 60 Hz time step, 10 Hz decisions
 *  - each car drives until it has LapsPerCar flying laps (or MaxEvalTime)
 *  - off-track (> 8 m) or flipped: counted, car respawns on the centre line, lap discarded
 * Writes Saved/Eval/<RunLabel>_<time>.csv (one row per lap) and appends one row to Saved/Eval/summary.csv.
 * Place one in the level; set the Training Manager's Mode to Disabled.
 */
UCLASS()
class DRIVINGRL_API ADrivingEvalManager : public AActor
{
	GENERATED_BODY()

public:
	ADrivingEvalManager();

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;
	virtual void Tick(float DeltaSeconds) override;

	/** Untick to keep this actor in the level without running (e.g. while training here). */
	UPROPERTY(EditAnywhere, Category = "Eval")
	bool bRunOnPlay = true;

	UPROPERTY(EditAnywhere, Category = "Eval")
	EEvalDriver Driver = EEvalDriver::Policy;

	/** Name used in the CSV files, e.g. "baseline", "stageA". */
	UPROPERTY(EditAnywhere, Category = "Eval")
	FString RunLabel = TEXT("run");

	/** Optional; found automatically if empty. */
	UPROPERTY(EditAnywhere, Category = "Eval")
	TObjectPtr<ATrackSpline> Track;

	UPROPERTY(EditAnywhere, Category = "Eval")
	TSubclassOf<ADrivingPawn> CarClass;

	UPROPERTY(EditAnywhere, Category = "Eval", meta = (ClampMin = 1, ClampMax = 64))
	int32 NumCars = 8;

	/**
	 * 0 = cars exactly evenly spaced on the centre line (same start every run).
	 * > 0 = the whole grid is shifted along the track by a random amount, and each car gets a small
	 * random sideways offset (+-StartLateralJitter) and heading (+-StartYawJitter). Same seed = same starts.
	 */
	UPROPERTY(EditAnywhere, Category = "Eval", meta = (ClampMin = 0))
	int32 StartSeed = 0;

	UPROPERTY(EditAnywhere, Category = "Eval", meta = (Units = "cm", ClampMin = 0))
	float StartLateralJitter = 200.0f;

	UPROPERTY(EditAnywhere, Category = "Eval", meta = (Units = "deg", ClampMin = 0))
	float StartYawJitter = 5.0f;

	/** Flying laps (not the first lap, not after a respawn) each car must complete. */
	UPROPERTY(EditAnywhere, Category = "Eval", meta = (ClampMin = 1))
	int32 LapsPerCar = 5;

	/** Stop even if not all laps are done. Plain SECONDS of simulated time (no unit widget: it was converting 300 to 300 min). */
	UPROPERTY(EditAnywhere, Category = "Eval", meta = (ClampMin = 10))
	float MaxEvalTimeSeconds = 600.0f;

	UPROPERTY(EditAnywhere, Category = "Eval", meta = (Units = "s"))
	float DecisionInterval = 0.1f;

	UPROPERTY(EditAnywhere, Category = "Eval", meta = (Units = "cm"))
	float OffTrackDistance = 800.0f;

	/** Same physics stepping as training. */
	UPROPERTY(EditAnywhere, Category = "Eval")
	bool bFixedTimeStep = true;

	UPROPERTY(EditAnywhere, Category = "Eval", meta = (EditCondition = "bFixedTimeStep"))
	float FixedTimeStepHz = 60.0f;

	/** End Play automatically when the evaluation is finished. */
	UPROPERTY(EditAnywhere, Category = "Eval")
	bool bQuitWhenDone = true;

	UPROPERTY(EditAnywhere, Category = "Eval")
	bool bViewFirstCar = true;

	// --- Collisions and traffic

	/** Cars collide with each other. Collisions are counted either way (only when on can they happen). */
	UPROPERTY(EditAnywhere, Category = "Eval|Collisions")
	bool bCarCollisions = false;

	/** Give the eval cars different top speeds, evenly spread from Min (car 0) to Max (last car). Same every run. */
	UPROPERTY(EditAnywhere, Category = "Eval|Collisions")
	bool bSpreadSpeedLimits = false;

	UPROPERTY(EditAnywhere, Category = "Eval|Collisions", meta = (EditCondition = "bSpreadSpeedLimits", ClampMin = 20))
	float SpeedLimitMinKmh = 70.0f;

	UPROPERTY(EditAnywhere, Category = "Eval|Collisions", meta = (EditCondition = "bSpreadSpeedLimits", ClampMin = 20))
	float SpeedLimitMaxKmh = 160.0f;

	/** Slower scripted cars. Select this component to set NumTrafficCars (0 = none). Traffic speeds follow StartSeed. */
	UPROPERTY(VisibleAnywhere, Category = "Eval|Collisions")
	TObjectPtr<UDrivingTrafficComponent> Traffic;

	// --- Baseline driver

	UPROPERTY(EditAnywhere, Category = "Eval|Baseline")
	FPurePursuitSettings BaselineController;

	// --- Policy driver (must match how the networks were trained)

	UPROPERTY(EditAnywhere, Category = "Eval|Policy")
	bool bUseLookahead = false;

	/** Must match training (cm). */
	UPROPERTY(EditAnywhere, Category = "Eval|Policy", meta = (EditCondition = "bUseLookahead", ClampMin = 500))
	float LookaheadHorizon = 3000.0f;

	UPROPERTY(EditAnywhere, Category = "Eval|Policy", meta = (EditCondition = "bUseLookahead", ClampMin = 100))
	float LookaheadSpacing = 500.0f;

	/** Replace the track samples (perfect map) with lane perception: lane offset, heading, edge distances, curvature ahead. Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Eval|Policy")
	bool bUseLaneSensor = false;

	UPROPERTY(EditAnywhere, Category = "Eval|Policy", meta = (EditCondition = "bUseLaneSensor"))
	FLaneSensorSettings LaneSensor;

	/** Own state as inputs: top speed (speed limit), current steering, current throttle/brake. Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Eval|Policy")
	bool bUseEgoState = false;

	/** Track centre line samples (the perfect map). Off = no map: Phase 6D agents drive from sensors and perception only. Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Eval|Policy")
	bool bUseTrackObservation = true;

	/** Phase 6D: IMU inputs (gyroscope yaw rate, accelerometer). Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Eval|Policy")
	bool bUseImu = false;

	/** Phase 6D: forward radar inputs (range and closing speed of the car ahead). Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Eval|Policy")
	bool bUseRadar = false;

	/** Phase 6D: perception inputs -- road-edge rays + nearest objects (Truth for training, Live with the camera + LiDAR stack). Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Eval|Policy")
	bool bUsePerception = false;

	UPROPERTY(EditAnywhere, Category = "Eval|Policy", meta = (EditCondition = "bUsePerception"))
	FDrivingPerceptionObsSettings Perception;

	/** Must match training. */
	UPROPERTY(EditAnywhere, Category = "Eval|Policy")
	bool bUseRaySensor = false;

	/** Must match training (at least NumRays; noise can differ for robustness tests). */
	UPROPERTY(EditAnywhere, Category = "Eval|Policy", meta = (EditCondition = "bUseRaySensor"))
	FRaySensorSettings RaySensor;

	UPROPERTY(EditAnywhere, Category = "Eval|Policy", meta = (EditCondition = "bUseRaySensor"))
	bool bDrawRays = true;

	UPROPERTY(EditAnywhere, Category = "Eval|Policy")
	TObjectPtr<ULearningAgentsNeuralNetwork> EncoderNetwork;

	UPROPERTY(EditAnywhere, Category = "Eval|Policy")
	TObjectPtr<ULearningAgentsNeuralNetwork> PolicyNetwork;

	UPROPERTY(EditAnywhere, Category = "Eval|Policy")
	TObjectPtr<ULearningAgentsNeuralNetwork> DecoderNetwork;

	UPROPERTY(EditAnywhere, Category = "Eval|Policy")
	FLearningAgentsPolicySettings PolicySettings;

	UPROPERTY(EditAnywhere, Category = "Eval|Policy")
	int32 Seed = 1234;

private:
	struct FLapRecord
	{
		int32 Car = 0;
		int32 Lap = 0;
		float Time = 0.0f;
		bool bFlying = false;
		float MeanDev = 0.0f;
		float MaxDev = 0.0f;
		float MeanSpeedKmh = 0.0f;
		float SteerChange = 0.0f; // mean |delta steering| per decision
	};

	struct FCarState
	{
		float LastDistance = 0.0f;
		float Progress = 0.0f;
		double LapStart = 0.0;
		double DevSum = 0.0;
		float DevMax = 0.0f;
		double SpeedSum = 0.0;
		double SteerChangeSum = 0.0;
		int32 Samples = 0;
		float LastSteer = 0.0f;
		bool bFlyingLap = false;
		int32 LapsCompleted = 0;
		int32 FlyingLaps = 0;
		int32 OffTracks = 0;
		int32 Flips = 0;
		double TotalDistance = 0.0; // cm driven along the track, all laps
		FOvertakeTracker Overtakes;
		int32 CleanOvertakes = 0;
		int32 DirtyOvertakes = 0;
	};

	UPROPERTY(VisibleAnywhere, Category = "Eval")
	TObjectPtr<ULearningAgentsManager> AgentManager;

	UPROPERTY(Transient)
	TObjectPtr<UDrivingInteractor> Interactor;

	UPROPERTY(Transient)
	TObjectPtr<ULearningAgentsPolicy> Policy;

	UPROPERTY(Transient)
	TArray<TObjectPtr<ADrivingPawn>> Cars;

	struct FOffTrackEvent
	{
		double Time = 0.0;
		int32 Car = 0;
		float TrackPos = 0.0f;  // metres along the spline
		float Dev3D = 0.0f;     // cm
		float Dev2D = 0.0f;     // cm, horizontal only
		float DevZ = 0.0f;      // cm, car minus spline height
		float SpeedKmh = 0.0f;
		bool bFlip = false;
		float SinceRespawn = 0.0f; // s
	};

	TArray<FCarState> States;
	TArray<FLapRecord> Laps;
	TArray<FOffTrackEvent> OffTrackEvents;
	TArray<double> LastRespawnTime;
	double StartTime = 0.0;
	double LastProgressLog = 0.0;
	bool bRunning = false;

	// Restored in EndPlay
	bool bPrevUseFixedTimeStep = false;
	double PrevFixedDeltaTime = 0.0;
	float PrevMaxPhysicsDeltaTime = 0.0f;
	bool bChangedTimeStep = false;

	FTransform TransformOnCentreLine(float Distance) const;
	FTransform ClearRespawnTransform(float Distance, const AActor* Ignore) const;
	void StartLap(int32 Index, bool bFlying);
	void Finish(const TCHAR* Reason);
	void ViewFirstCar();
};
