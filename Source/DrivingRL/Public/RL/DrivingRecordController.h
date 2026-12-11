#pragma once

#include "CoreMinimal.h"
#include "LearningAgentsController.h"
#include "DrivingRecordController.generated.h"

/**
 * Imitation learning: reports the controls the car is CURRENTLY applying (whoever drives it: a teacher policy,
 * the scripted baseline, or a human) as the "correct" action, so the Recorder can store them next to the
 * student's observations.
 */
UCLASS()
class DRIVINGRL_API UDrivingRecordController : public ULearningAgentsController
{
	GENERATED_BODY()

public:
	virtual void EvaluateAgentController_Implementation(
		FLearningAgentsActionObjectElement& OutActionObjectElement,
		ULearningAgentsActionObject* InActionObject,
		const ULearningAgentsObservationObject* InObservationObject,
		const FLearningAgentsObservationObjectElement& InObservationObjectElement,
		const int32 AgentId) override;
};
