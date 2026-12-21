#pragma once

#include "CoreMinimal.h"
#include "LearningAgentsInteractor.h"
#include "Sensors/RaySensorComponent.h"
#include "DrivingInteractor.generated.h"

class ADrivingPawn;

class ATrackSpline;
class ADrivingLiveUpscaler;

/** Phase 6D: where the perception inputs come from. */
UENUM(BlueprintType)
enum class EDrivingPerceptionSource : uint8
{
	/** From the game's true state (cheap, for training many cars), with the errors measured in 6C added. */
	Truth,
	/** From the live camera + LiDAR perception (ADrivingLiveUpscaler on this car); cars without it fall back to Truth. */
	Live,
};

/** Sizes of the perception inputs (outside the class: an exported class can't have constexpr members). */
namespace DrivingPerceptionObs
{
	constexpr int32 NumRoadRays = 17;       // -40 .. +40 deg every 5 deg, same as FDrivingPerception
	constexpr int32 NumObjects = 6;         // nearest objects
	constexpr int32 ValuesPerObject = 6;    // x, y, vx, vy (car frame, relative), is car, present
	constexpr float RayMin = 400.0f, RayMax = 6000.0f;
}

/**
 * Phase 6D: perception inputs -- road-edge rays and the nearest objects, as the camera + LiDAR stack reports them.
 * The Truth source imitates that stack's view and errors (numbers from ml/fusion.py, ml/tracking.py, Dec 17).
 */
USTRUCT(BlueprintType)
struct DRIVINGRL_API FDrivingPerceptionObsSettings
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, Category = "Perception")
	EDrivingPerceptionSource Source = EDrivingPerceptionSource::Truth;

	/** Include the road-edge rays (17 inputs). Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Perception")
	bool bRoadRays = true;

	/** Include the nearest objects (6 x 6 inputs). Changing it needs fresh networks. */
	UPROPERTY(EditAnywhere, Category = "Perception")
	bool bObjects = true;

	/** Truth road-edge rays: road = within this distance of the track centre line. */
	UPROPERTY(EditAnywhere, Category = "Perception", meta = (Units = "cm"))
	float RoadHalfWidth = 1080.0f;

	/** Truth objects: only what the camera covers (+- this angle, up to ObjectRange), and not hidden behind a closer car. */
	UPROPERTY(EditAnywhere, Category = "Perception", meta = (Units = "deg"))
	float FovHalfAngle = 45.0f;

	UPROPERTY(EditAnywhere, Category = "Perception", meta = (Units = "cm"))
	float ObjectRange = 8000.0f;

	/** Add the perception stack's errors to Truth: missed objects, position / velocity noise, fake objects. */
	UPROPERTY(EditAnywhere, Category = "Perception|Truth noise")
	bool bTruthNoise = true;

	/** Chance a car is seen, at 0-20 / 20-40 / 40-80 m (measured: 80% / 87% / 56%). */
	UPROPERTY(EditAnywhere, Category = "Perception|Truth noise")
	FVector CarDetection = FVector(0.80, 0.87, 0.56);

	/** Chance an obstacle (cone) is seen, at 0-20 / 20-40 / 40-80 m (measured: 67% / 61% / 56%). */
	UPROPERTY(EditAnywhere, Category = "Perception|Truth noise")
	FVector ObstacleDetection = FVector(0.67, 0.61, 0.56);

	/** Standard deviation of position (measured 0.1-0.5 m) and velocity (measured ~1.8 m/s) errors. */
	UPROPERTY(EditAnywhere, Category = "Perception|Truth noise", meta = (Units = "cm"))
	float PositionNoise = 30.0f;

	UPROPERTY(EditAnywhere, Category = "Perception|Truth noise", meta = (Units = "cm/s"))
	float VelocityNoise = 180.0f;

	/** Chance per observation of one fake car (camera mistakes on walls that pass the shape check). */
	UPROPERTY(EditAnywhere, Category = "Perception|Truth noise", meta = (ClampMin = 0, ClampMax = 1))
	float FakeObjectChance = 0.3f;
};

/**
 * "Lane perception" observation, shaped like the output of a camera lane-detection system instead of map points:
 * where we are in the lane, which way the road points relative to us, how far the road edges are,
 * and the road curvature at a few distances ahead (up to Range, about what a camera sees).
 * Computed from the track spline, i.e. perfect perception (noise can be added later).
 */
USTRUCT(BlueprintType)
struct DRIVINGRL_API FLaneSensorSettings
{
	GENERATED_BODY()

	/** How far ahead the road curvature is reported (camera lane range is typically 50-80 m). */
	UPROPERTY(EditAnywhere, Category = "Lane", meta = (Units = "cm", ClampMin = 1000))
	float Range = 5000.0f;

	/** Distance between curvature readings: 0, Spacing, 2*Spacing ... Range. */
	UPROPERTY(EditAnywhere, Category = "Lane", meta = (Units = "cm", ClampMin = 200))
	float CurvatureSpacing = 1000.0f;

	/** Half the road width (the Time Trial road is ~21.6 m wide). */
	UPROPERTY(EditAnywhere, Category = "Lane", meta = (Units = "cm", ClampMin = 100))
	float RoadHalfWidth = 1080.0f;

	/** Curvature (1/m) is multiplied by this before going into the network (radius 20 m -> 2.5). */
	UPROPERTY(EditAnywhere, Category = "Lane")
	float CurvatureScale = 50.0f;

	/**
	 * Also report the road's slope (grade: height change per metre) at each curvature distance, so the car sees
	 * crests, dips and climbs ahead like the old track samples did. Adds one value per curvature reading.
	 */
	UPROPERTY(EditAnywhere, Category = "Lane")
	bool bReportGrade = false;

	/** Grade is multiplied by this before going into the network (10% slope -> 1.0). */
	UPROPERTY(EditAnywhere, Category = "Lane", meta = (EditCondition = "bReportGrade"))
	float GradeScale = 10.0f;

	/**
	 * Also report the lane centre as points ahead in the car's own frame (forward, sideways, height; every
	 * CurvatureSpacing up to Range) -- the polyline a camera lane detector outputs. Gives the policy the road's
	 * shape directly instead of only its curvature. Adds 3 values per reading.
	 */
	UPROPERTY(EditAnywhere, Category = "Lane")
	bool bReportPolyline = false;

	int32 GetNumCurvatures() const { return FMath::FloorToInt(Range / FMath::Max(CurvatureSpacing, 1.0f) + 0.5f) + 1; }

	/** offset, sin/cos heading error, left edge, right edge, curvatures (+ grades) (+ polyline points). */
	int32 GetNumValues() const { return 5 + GetNumCurvatures() * ((bReportGrade ? 2 : 1) + (bReportPolyline ? 3 : 0)); }
};

/**
 * Observations and actions for the driving agents (Learning to Drive parity).
 *
 * Stage A (base tutorial):  Track { Location, Direction } at the closest spline point + Car velocity.
 * Stage B (look-ahead):     Track = StaticArray of { Location, Direction } at LookaheadDistances ahead.
 * Lane sensor (optional):   Lane[5 + curvatures] replaces Track: lane offset, heading error, edge distances, curvature ahead.
 * Ego state (optional):     Ego[3] = own top speed, last steering, last throttle/brake (what the car's own CAN bus reports).
 * Ray sensor (optional):    Rays { Distance[N], IsCar[N], Closing[N] } from the car's URaySensorComponent.
 * IMU (optional, 6D):       Imu[3] = yaw rate (gyroscope), forward and sideways acceleration (accelerometer).
 * Radar (optional, 6D):     Radar[3] = range, closing speed and "detected" for the nearest car in a narrow forward cone.
 * Perception (optional, 6D): RoadRays[17] (how far the road reaches, -40..40 deg) + Objects[6 x 6] (nearest cars /
 *                           obstacles: x, y, relative vx, vy in the car frame, is car, present), Truth or Live.
 * Actions:                  Struct { Steering, ThrottleBrake }, both floats.
 *
 * All observations are expressed in the car's frame (egocentric).
 * Configure before SetupInteractor(): the schema is built from these settings.
 */
UCLASS()
class DRIVINGRL_API UDrivingInteractor : public ULearningAgentsInteractor
{
	GENERATED_BODY()

public:
	UPROPERTY(Transient)
	TObjectPtr<ATrackSpline> Track;

	/** false = stage A (tutorial), true = stage B (improved observations module). */
	UPROPERTY(EditAnywhere, Category = "Observations")
	bool bUseLookahead = false;

	/** Stage B sample offsets ahead of the closest point, in cm (tutorial: 0..30 m every 5 m). */
	UPROPERTY(EditAnywhere, Category = "Observations")
	TArray<float> LookaheadDistances = { 0.0f, 500.0f, 1000.0f, 1500.0f, 2000.0f, 2500.0f, 3000.0f };

	/** Fill LookaheadDistances with 0, Spacing, 2*Spacing ... Horizon (cm). */
	void SetLookahead(float Horizon, float Spacing)
	{
		LookaheadDistances.Reset();
		const int32 Num = FMath::Max(1, FMath::FloorToInt(Horizon / FMath::Max(Spacing, 1.0f) + 0.5f)) + 1;
		for (int32 i = 0; i < Num; ++i)
		{
			LookaheadDistances.Add(i * Spacing);
		}
	}

	/** Manual normalization: observation / scale. 5.5 tutorial defaults. */
	UPROPERTY(EditAnywhere, Category = "Observations", meta = (Units = "cm"))
	float LocationScale = 100.0f;

	UPROPERTY(EditAnywhere, Category = "Observations", meta = (Units = "cm/s"))
	float VelocityScale = 200.0f;

	/** Replace the track samples (map) with the lane perception observation. Overrides bUseLookahead. */
	UPROPERTY(EditAnywhere, Category = "Observations")
	bool bUseLaneSensor = false;

	UPROPERTY(EditAnywhere, Category = "Observations", meta = (EditCondition = "bUseLaneSensor"))
	FLaneSensorSettings LaneSettings;

	/** Add the car's own state: its top speed (speed limit), and the steering / throttle-brake it is currently applying. */
	UPROPERTY(EditAnywhere, Category = "Observations")
	bool bUseEgoState = false;

	/** Top speed is divided by this; a car without a limit reports this value (= 1.0). */
	UPROPERTY(EditAnywhere, Category = "Observations", meta = (EditCondition = "bUseEgoState", ClampMin = 20))
	float TopSpeedScaleKmh = 160.0f;

	/** Add the LiDAR-style ray fan. Each car's sensor must use the same RaySettings (the managers copy them). */
	UPROPERTY(EditAnywhere, Category = "Observations")
	bool bUseRaySensor = false;

	UPROPERTY(EditAnywhere, Category = "Observations", meta = (EditCondition = "bUseRaySensor"))
	FRaySensorSettings RaySettings;

	/** Phase 6D: the car's IMU -- gyroscope yaw rate and accelerometer (forward / sideways), with small sensor noise. */
	UPROPERTY(EditAnywhere, Category = "Observations")
	bool bUseImu = false;

	/**
	 * Phase 6D: forward radar -- range and closing speed of the nearest car inside a narrow cone ahead, if it is not hidden
	 * behind something (one line of sight check). Measures closing speed directly, which tracking from camera + LiDAR
	 * does only roughly (~2 m/s error).
	 */
	UPROPERTY(EditAnywhere, Category = "Observations")
	bool bUseRadar = false;

	UPROPERTY(EditAnywhere, Category = "Observations", meta = (EditCondition = "bUseRadar", Units = "cm"))
	float RadarRange = 15000.0f;

	UPROPERTY(EditAnywhere, Category = "Observations", meta = (EditCondition = "bUseRadar", Units = "deg"))
	float RadarHalfAngle = 10.0f;

	/** Range noise as a fraction of the range, and closing-speed noise (standard deviations). */
	UPROPERTY(EditAnywhere, Category = "Observations", meta = (EditCondition = "bUseRadar"))
	float RadarRangeNoise = 0.005f;

	UPROPERTY(EditAnywhere, Category = "Observations", meta = (EditCondition = "bUseRadar", Units = "cm/s"))
	float RadarSpeedNoise = 30.0f;

	/**
	 * The track centre line samples (the perfect map: stage A / B). Off = no map at all, for agents that should drive
	 * from their sensors and perception only (Phase 6D). Ignored when the lane sensor is on (it replaces the samples).
	 */
	UPROPERTY(EditAnywhere, Category = "Observations")
	bool bUseTrackObservation = true;

	/** Phase 6D: road-edge rays + nearest objects from perception (see FDrivingPerceptionObsSettings). */
	UPROPERTY(EditAnywhere, Category = "Observations")
	bool bUsePerception = false;

	UPROPERTY(EditAnywhere, Category = "Observations", meta = (EditCondition = "bUsePerception"))
	FDrivingPerceptionObsSettings Perception;

	/** Read the car's TeacherRaySensor instead of its RaySensor (teacher interactor while recording). */
	bool bUseTeacherRaySensor = false;

	/** Diagnostics: is the sensor actually seeing cars? Reset by the manager after logging. */
	int64 DiagRays = 0;
	int64 DiagCarRays = 0;
	int64 DiagScans = 0;
	int64 DiagScansSeeingCarAhead = 0; // a car within 20 m in the forward +-15 degree rays

	/** The lane observation values for a car (exposed for debugging). */
	void ComputeLaneValues(const AActor& Car, TArray<float>& OutValues) const;

	/** Phase 6D sensor values (normalized, as fed to the network); exposed for debugging and the live perception path. */
	void ComputeImuValues(const ADrivingPawn& Car, int32 AgentId, TArray<float>& OutValues);
	void ComputeRadarValues(const ADrivingPawn& Car, TArray<float>& OutValues);
	/** Rays: NumRoadRays values (distance / RayMax). Objects: NumObjects x ValuesPerObject. Returns true if the live source was used. */
	bool ComputePerceptionValues(const ADrivingPawn& Car, TArray<float>& OutRays, TArray<float>& OutObjects);

	/** Diagnostics: how many perception observations came from the live stack vs truth. */
	int64 DiagPerceptionLive = 0;
	int64 DiagPerceptionTruth = 0;

	virtual void SpecifyAgentObservation_Implementation(FLearningAgentsObservationSchemaElement& OutObservationSchemaElement, ULearningAgentsObservationSchema* InObservationSchema) override;
	virtual void GatherAgentObservation_Implementation(FLearningAgentsObservationObjectElement& OutObservationObjectElement, ULearningAgentsObservationObject* InObservationObject, const int32 AgentId) override;

	virtual void SpecifyAgentAction_Implementation(FLearningAgentsActionSchemaElement& OutActionSchemaElement, ULearningAgentsActionSchema* InActionSchema) override;
	virtual void PerformAgentAction_Implementation(const ULearningAgentsActionObject* InActionObject, const FLearningAgentsActionObjectElement& InActionObjectElement, const int32 AgentId) override;

private:
	// IMU: acceleration = change of velocity since the agent's previous observation.
	TArray<FVector> ImuPrevVelocity;
	TArray<double> ImuPrevTime;
	FRandomStream SensorNoise{ 1234 };

	// Truth perception
	struct FPerceivedTruth { FVector2D Pos, RelVel; bool bCar; float Range, Bearing; };
	void TruthRoadRays(const ADrivingPawn& Car, TArray<float>& OutRays) const;
	void TruthObjects(const ADrivingPawn& Car, TArray<FPerceivedTruth>& OutObjects);
	float Gauss(float Sigma);
	TArray<FVector> ObstaclePositions; // world, gathered once from actors tagged "Obstacle"
	bool bObstaclesGathered = false;
	TMap<TWeakObjectPtr<ADrivingPawn>, TWeakObjectPtr<ADrivingLiveUpscaler>> LiveByCar;
	bool bLiveSearched = false;
};
