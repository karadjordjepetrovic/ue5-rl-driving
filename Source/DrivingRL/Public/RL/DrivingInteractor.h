#pragma once

#include "CoreMinimal.h"
#include "LearningAgentsInteractor.h"
#include "DrivingInteractor.generated.h"

class ATrackSpline;

/**
 * Observations and actions for the driving agents (Learning to Drive parity).
 *
 * Stage A (base tutorial):  Track { Location, Direction } at the closest spline point + Car velocity.
 * Stage B (look-ahead):     Track = StaticArray of { Location, Direction } at LookaheadDistances ahead.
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

	virtual void SpecifyAgentObservation_Implementation(FLearningAgentsObservationSchemaElement& OutObservationSchemaElement, ULearningAgentsObservationSchema* InObservationSchema) override;
	virtual void GatherAgentObservation_Implementation(FLearningAgentsObservationObjectElement& OutObservationObjectElement, ULearningAgentsObservationObject* InObservationObject, const int32 AgentId) override;

	virtual void SpecifyAgentAction_Implementation(FLearningAgentsActionSchemaElement& OutActionSchemaElement, ULearningAgentsActionSchema* InActionSchema) override;
	virtual void PerformAgentAction_Implementation(const ULearningAgentsActionObject* InActionObject, const FLearningAgentsActionObjectElement& InActionObjectElement, const int32 AgentId) override;
};
