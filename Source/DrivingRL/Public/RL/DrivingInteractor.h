#pragma once

#include "CoreMinimal.h"
#include "LearningAgentsInteractor.h"
#include "Sensors/RaySensorComponent.h"
#include "DrivingInteractor.generated.h"

class ATrackSpline;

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

	/** Read the car's TeacherRaySensor instead of its RaySensor (teacher interactor while recording). */
	bool bUseTeacherRaySensor = false;

	/** Diagnostics: is the sensor actually seeing cars? Reset by the manager after logging. */
	int64 DiagRays = 0;
	int64 DiagCarRays = 0;
	int64 DiagScans = 0;
	int64 DiagScansSeeingCarAhead = 0; // a car within 20 m in the forward +-15 degree rays

	/** The lane observation values for a car (exposed for debugging). */
	void ComputeLaneValues(const AActor& Car, TArray<float>& OutValues) const;

	virtual void SpecifyAgentObservation_Implementation(FLearningAgentsObservationSchemaElement& OutObservationSchemaElement, ULearningAgentsObservationSchema* InObservationSchema) override;
	virtual void GatherAgentObservation_Implementation(FLearningAgentsObservationObjectElement& OutObservationObjectElement, ULearningAgentsObservationObject* InObservationObject, const int32 AgentId) override;

	virtual void SpecifyAgentAction_Implementation(FLearningAgentsActionSchemaElement& OutActionSchemaElement, ULearningAgentsActionSchema* InActionSchema) override;
	virtual void PerformAgentAction_Implementation(const ULearningAgentsActionObject* InActionObject, const FLearningAgentsActionObjectElement& InActionObjectElement, const int32 AgentId) override;
};
