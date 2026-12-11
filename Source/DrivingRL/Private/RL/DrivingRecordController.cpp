#include "RL/DrivingRecordController.h"
#include "Vehicle/DrivingPawn.h"

#include "LearningAgentsActions.h"

void UDrivingRecordController::EvaluateAgentController_Implementation(
	FLearningAgentsActionObjectElement& OutActionObjectElement,
	ULearningAgentsActionObject* InActionObject,
	const ULearningAgentsObservationObject* InObservationObject,
	const FLearningAgentsObservationObjectElement& InObservationObjectElement,
	const int32 AgentId)
{
	const ADrivingPawn* Car = Cast<ADrivingPawn>(GetAgent(AgentId));
	const float Steering = Car ? Car->GetLastSteer() : 0.0f;
	const float ThrottleBrake = Car ? Car->GetLastThrottleBrake() : 0.0f;

	// Must match UDrivingInteractor::SpecifyAgentAction (names and tags).
	static const FName SteeringName(TEXT("Steering"));
	static const FName ThrottleBrakeName(TEXT("ThrottleBrake"));

	TMap<FName, FLearningAgentsActionObjectElement> Actions;
	Actions.Add(SteeringName, ULearningAgentsActions::MakeFloatAction(InActionObject, Steering, true, SteeringName));
	Actions.Add(ThrottleBrakeName, ULearningAgentsActions::MakeFloatAction(InActionObject, ThrottleBrake, true, ThrottleBrakeName));
	OutActionObjectElement = ULearningAgentsActions::MakeStructAction(InActionObject, Actions);
}
