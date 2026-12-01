#include "RL/DrivingInteractor.h"
#include "Vehicle/DrivingPawn.h"
#include "Track/TrackSpline.h"
#include "DrivingRL.h"

#include "LearningAgentsObservations.h"
#include "LearningAgentsActions.h"
#include "Components/SplineComponent.h"

namespace DrivingNames
{
	static const FName Track(TEXT("Track"));
	static const FName Car(TEXT("Car"));
	static const FName Location(TEXT("Location"));
	static const FName Direction(TEXT("Direction"));
	static const FName Steering(TEXT("Steering"));
	static const FName ThrottleBrake(TEXT("ThrottleBrake"));
}

void UDrivingInteractor::SpecifyAgentObservation_Implementation(FLearningAgentsObservationSchemaElement& OutObservationSchemaElement, ULearningAgentsObservationSchema* InObservationSchema)
{
	FLearningAgentsVectorObservationNormalizationSettings LocationNorm;
	LocationNorm.Scales = FVector(LocationScale);

	FLearningAgentsVectorObservationNormalizationSettings VelocityNorm;
	VelocityNorm.Scales = FVector(VelocityScale);

	// One track sample = where the centre line is + which way it points, relative to the car.
	TMap<FName, FLearningAgentsObservationSchemaElement> TrackPoint;
	TrackPoint.Add(DrivingNames::Location, ULearningAgentsObservations::SpecifyLocationAlongSplineObservation(InObservationSchema, LocationNorm));
	TrackPoint.Add(DrivingNames::Direction, ULearningAgentsObservations::SpecifyDirectionAlongSplineObservation(InObservationSchema));

	FLearningAgentsObservationSchemaElement TrackElement = ULearningAgentsObservations::SpecifyStructObservation(InObservationSchema, TrackPoint);
	if (bUseLookahead)
	{
		TrackElement = ULearningAgentsObservations::SpecifyStaticArrayObservation(InObservationSchema, TrackElement, LookaheadDistances.Num());
	}

	TMap<FName, FLearningAgentsObservationSchemaElement> Root;
	Root.Add(DrivingNames::Track, TrackElement);
	Root.Add(DrivingNames::Car, ULearningAgentsObservations::SpecifyVelocityObservation(InObservationSchema, VelocityNorm));

	OutObservationSchemaElement = ULearningAgentsObservations::SpecifyStructObservation(InObservationSchema, Root);
}

void UDrivingInteractor::GatherAgentObservation_Implementation(FLearningAgentsObservationObjectElement& OutObservationObjectElement, ULearningAgentsObservationObject* InObservationObject, const int32 AgentId)
{
	const ADrivingPawn* Car = Cast<ADrivingPawn>(GetAgent(AgentId));
	if (!Car || !Track)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("DrivingInteractor: missing car or track for agent %d"), AgentId);
		return;
	}

	const USplineComponent* Spline = Track->GetSpline();
	const FTransform CarTransform = Car->GetActorTransform();
	const float ClosestDistance = Track->GetClosestDistance(CarTransform.GetLocation());

	auto MakeTrackPoint = [&](float Distance)
	{
		const float D = Track->WrapDistance(Distance);
		TMap<FName, FLearningAgentsObservationObjectElement> Point;
		Point.Add(DrivingNames::Location, ULearningAgentsObservations::MakeLocationAlongSplineObservation(InObservationObject, Spline, D, CarTransform));
		Point.Add(DrivingNames::Direction, ULearningAgentsObservations::MakeDirectionAlongSplineObservation(InObservationObject, Spline, D, CarTransform));
		return ULearningAgentsObservations::MakeStructObservation(InObservationObject, Point);
	};

	FLearningAgentsObservationObjectElement TrackElement;
	if (bUseLookahead)
	{
		TArray<FLearningAgentsObservationObjectElement> Samples;
		Samples.Reserve(LookaheadDistances.Num());
		for (const float Offset : LookaheadDistances)
		{
			Samples.Add(MakeTrackPoint(ClosestDistance + Offset));
		}
		TrackElement = ULearningAgentsObservations::MakeStaticArrayObservation(InObservationObject, Samples);
	}
	else
	{
		TrackElement = MakeTrackPoint(ClosestDistance);
	}

	TMap<FName, FLearningAgentsObservationObjectElement> Root;
	Root.Add(DrivingNames::Track, TrackElement);
	Root.Add(DrivingNames::Car, ULearningAgentsObservations::MakeVelocityObservation(InObservationObject, Car->GetVelocity(), CarTransform));

	OutObservationObjectElement = ULearningAgentsObservations::MakeStructObservation(InObservationObject, Root);
}

void UDrivingInteractor::SpecifyAgentAction_Implementation(FLearningAgentsActionSchemaElement& OutActionSchemaElement, ULearningAgentsActionSchema* InActionSchema)
{
	TMap<FName, FLearningAgentsActionSchemaElement> Actions;
	Actions.Add(DrivingNames::Steering, ULearningAgentsActions::SpecifyFloatAction(InActionSchema, FLearningAgentsFloatActionNormalizationSettings(), true, DrivingNames::Steering));
	Actions.Add(DrivingNames::ThrottleBrake, ULearningAgentsActions::SpecifyFloatAction(InActionSchema, FLearningAgentsFloatActionNormalizationSettings(), true, DrivingNames::ThrottleBrake));

	OutActionSchemaElement = ULearningAgentsActions::SpecifyStructAction(InActionSchema, Actions);
}

void UDrivingInteractor::PerformAgentAction_Implementation(const ULearningAgentsActionObject* InActionObject, const FLearningAgentsActionObjectElement& InActionObjectElement, const int32 AgentId)
{
	ADrivingPawn* Car = Cast<ADrivingPawn>(GetAgent(AgentId));
	if (!Car)
	{
		return;
	}

	TMap<FName, FLearningAgentsActionObjectElement> Actions;
	if (!ULearningAgentsActions::GetStructAction(Actions, InActionObject, InActionObjectElement))
	{
		return;
	}

	float Steering = 0.0f;
	float ThrottleBrake = 0.0f;
	ULearningAgentsActions::GetFloatAction(Steering, InActionObject, Actions.FindChecked(DrivingNames::Steering), true, DrivingNames::Steering);
	ULearningAgentsActions::GetFloatAction(ThrottleBrake, InActionObject, Actions.FindChecked(DrivingNames::ThrottleBrake), true, DrivingNames::ThrottleBrake);

	Car->ApplyControls(Steering, ThrottleBrake);
}
