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
	static const FName Lane(TEXT("Lane"));
	static const FName Ego(TEXT("Ego"));
	static const FName Rays(TEXT("Rays"));
	static const FName RayDistance(TEXT("RayDistance"));
	static const FName RayIsCar(TEXT("RayIsCar"));
	static const FName RayClosing(TEXT("RayClosing"));
	static const FName Steering(TEXT("Steering"));
	static const FName ThrottleBrake(TEXT("ThrottleBrake"));
}

void UDrivingInteractor::SpecifyAgentObservation_Implementation(FLearningAgentsObservationSchemaElement& OutObservationSchemaElement, ULearningAgentsObservationSchema* InObservationSchema)
{
	FLearningAgentsVectorObservationNormalizationSettings LocationNorm;
	LocationNorm.Scales = FVector(LocationScale);

	FLearningAgentsVectorObservationNormalizationSettings VelocityNorm;
	VelocityNorm.Scales = FVector(VelocityScale);

	FLearningAgentsObservationSchemaElement TrackElement;
	if (!bUseLaneSensor)
	{
		// One track sample = where the centre line is + which way it points, relative to the car.
		TMap<FName, FLearningAgentsObservationSchemaElement> TrackPoint;
		TrackPoint.Add(DrivingNames::Location, ULearningAgentsObservations::SpecifyLocationAlongSplineObservation(InObservationSchema, LocationNorm));
		TrackPoint.Add(DrivingNames::Direction, ULearningAgentsObservations::SpecifyDirectionAlongSplineObservation(InObservationSchema));

		TrackElement = ULearningAgentsObservations::SpecifyStructObservation(InObservationSchema, TrackPoint);
		if (bUseLookahead)
		{
			TrackElement = ULearningAgentsObservations::SpecifyStaticArrayObservation(InObservationSchema, TrackElement, LookaheadDistances.Num());
		}
	}

	TMap<FName, FLearningAgentsObservationSchemaElement> Root;
	if (bUseLaneSensor)
	{
		Root.Add(DrivingNames::Lane, ULearningAgentsObservations::SpecifyContinuousObservation(InObservationSchema, LaneSettings.GetNumValues(), FLearningAgentsObservationNormalizationSettings(), true, DrivingNames::Lane));
	}
	else
	{
		Root.Add(DrivingNames::Track, TrackElement);
	}
	Root.Add(DrivingNames::Car, ULearningAgentsObservations::SpecifyVelocityObservation(InObservationSchema, VelocityNorm));
	if (bUseEgoState)
	{
		Root.Add(DrivingNames::Ego, ULearningAgentsObservations::SpecifyContinuousObservation(InObservationSchema, 3, FLearningAgentsObservationNormalizationSettings(), true, DrivingNames::Ego));
	}

	if (bUseRaySensor)
	{
		// Values are already normalized in Gather (distance 0..1, flag 0/1, closing speed / scale), so no extra scaling.
		const int32 NumRays = RaySettings.GetNumRays();
		TMap<FName, FLearningAgentsObservationSchemaElement> Rays;
		Rays.Add(DrivingNames::RayDistance, ULearningAgentsObservations::SpecifyContinuousObservation(InObservationSchema, NumRays, FLearningAgentsObservationNormalizationSettings(), true, DrivingNames::RayDistance));
		Rays.Add(DrivingNames::RayIsCar, ULearningAgentsObservations::SpecifyContinuousObservation(InObservationSchema, NumRays, FLearningAgentsObservationNormalizationSettings(), true, DrivingNames::RayIsCar));
		Rays.Add(DrivingNames::RayClosing, ULearningAgentsObservations::SpecifyContinuousObservation(InObservationSchema, NumRays, FLearningAgentsObservationNormalizationSettings(), true, DrivingNames::RayClosing));
		Root.Add(DrivingNames::Rays, ULearningAgentsObservations::SpecifyStructObservation(InObservationSchema, Rays));
	}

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
	if (bUseLaneSensor)
	{
		// Track samples are not part of the observation.
	}
	else if (bUseLookahead)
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
	if (bUseLaneSensor)
	{
		TArray<float> LaneValues;
		ComputeLaneValues(*Car, LaneValues);
		Root.Add(DrivingNames::Lane, ULearningAgentsObservations::MakeContinuousObservation(InObservationObject, LaneValues, true, DrivingNames::Lane));
	}
	else
	{
		Root.Add(DrivingNames::Track, TrackElement);
	}
	Root.Add(DrivingNames::Car, ULearningAgentsObservations::MakeVelocityObservation(InObservationObject, Car->GetVelocity(), CarTransform));
	if (bUseEgoState)
	{
		const float LimitKmh = Car->GetSpeedLimit() > 0.0f ? Car->GetSpeedLimit() * 0.036f : TopSpeedScaleKmh;
		TArray<float> Ego;
		Ego.Add(FMath::Clamp(LimitKmh / FMath::Max(TopSpeedScaleKmh, 1.0f), 0.0f, 2.0f));
		Ego.Add(Car->GetLastSteer());
		Ego.Add(Car->GetLastThrottleBrake());
		Root.Add(DrivingNames::Ego, ULearningAgentsObservations::MakeContinuousObservation(InObservationObject, Ego, true, DrivingNames::Ego));
	}

	if (bUseRaySensor)
	{
		const int32 NumRays = RaySettings.GetNumRays();
		TArray<float> Distance, IsCar, Closing;
		Distance.Init(1.0f, NumRays);
		IsCar.Init(0.0f, NumRays);
		Closing.Init(0.0f, NumRays);

		URaySensorComponent* Sensor = bUseTeacherRaySensor ? Car->GetTeacherRaySensor() : Car->GetRaySensor();
		if (Sensor)
		{
			Sensor->Scan();
			const TArray<FRayReading>& Readings = Sensor->GetReadings();
			if (Readings.Num() != NumRays)
			{
				UE_LOG(LogDrivingRL, Error, TEXT("DrivingInteractor: car %d has %d rays, the observation expects %d."), AgentId, Readings.Num(), NumRays);
			}
			bool bCarAhead = false;
			for (int32 i = 0; i < FMath::Min(NumRays, Readings.Num()); ++i)
			{
				Distance[i] = Readings[i].Distance01;
				IsCar[i] = Readings[i].IsCar;
				Closing[i] = FMath::Clamp(Readings[i].ClosingSpeed / RaySettings.ClosingSpeedScale, -3.0f, 3.0f);

				DiagCarRays += Readings[i].IsCar > 0.5f ? 1 : 0;
				FVector RayStart, RayDir;
				float RayRange = 0.0f;
				Sensor->GetRayLocal(i, RayStart, RayDir, RayRange);
				bCarAhead |= Readings[i].IsCar > 0.5f && FMath::Abs(Sensor->GetRayAngle(i)) <= 15.0f && Readings[i].Distance01 * RayRange < 2000.0f;
			}
			DiagRays += Readings.Num();
			++DiagScans;
			DiagScansSeeingCarAhead += bCarAhead ? 1 : 0;
		}

		TMap<FName, FLearningAgentsObservationObjectElement> Rays;
		Rays.Add(DrivingNames::RayDistance, ULearningAgentsObservations::MakeContinuousObservation(InObservationObject, Distance, true, DrivingNames::RayDistance));
		Rays.Add(DrivingNames::RayIsCar, ULearningAgentsObservations::MakeContinuousObservation(InObservationObject, IsCar, true, DrivingNames::RayIsCar));
		Rays.Add(DrivingNames::RayClosing, ULearningAgentsObservations::MakeContinuousObservation(InObservationObject, Closing, true, DrivingNames::RayClosing));
		Root.Add(DrivingNames::Rays, ULearningAgentsObservations::MakeStructObservation(InObservationObject, Rays));
	}

	OutObservationObjectElement = ULearningAgentsObservations::MakeStructObservation(InObservationObject, Root);
}

void UDrivingInteractor::ComputeLaneValues(const AActor& Car, TArray<float>& OutValues) const
{
	const FLaneSensorSettings& L = LaneSettings;
	OutValues.Reset(L.GetNumValues());

	const FTransform CarTransform = Car.GetActorTransform();
	const float D0 = Track->GetClosestDistance(CarTransform.GetLocation());

	// Where the lane centre is (sideways, + = right of us) and which way it points, in the car's frame.
	const FVector CentreLocal = CarTransform.InverseTransformPositionNoScale(Track->GetLocationAtDistance(D0));
	const FVector DirLocal = CarTransform.InverseTransformVectorNoScale(Track->GetDirectionAtDistance(D0)).GetSafeNormal2D();
	const float CentreOffset = static_cast<float>(CentreLocal.Y); // cm

	OutValues.Add(FMath::Clamp(CentreOffset / 500.0f, -3.0f, 3.0f));              // lane offset, units of 5 m
	OutValues.Add(static_cast<float>(DirLocal.Y));                                 // sin(heading error)
	OutValues.Add(static_cast<float>(DirLocal.X));                                 // cos(heading error)
	OutValues.Add(FMath::Clamp((L.RoadHalfWidth - CentreOffset) / 1000.0f, -2.0f, 3.0f)); // left edge, units of 10 m
	OutValues.Add(FMath::Clamp((L.RoadHalfWidth + CentreOffset) / 1000.0f, -2.0f, 3.0f)); // right edge

	// Signed horizontal curvature (1/m) at each distance ahead: heading change over a 5 m window.
	constexpr float HalfWindow = 250.0f;
	for (int32 i = 0; i < L.GetNumCurvatures(); ++i)
	{
		const float D = D0 + i * L.CurvatureSpacing;
		const FVector A = Track->GetDirectionAtDistance(D - HalfWindow).GetSafeNormal2D();
		const FVector B = Track->GetDirectionAtDistance(D + HalfWindow).GetSafeNormal2D();
		const float Angle = FMath::Atan2(static_cast<float>(FVector::CrossProduct(A, B).Z), static_cast<float>(FVector::DotProduct(A, B)));
		const float CurvaturePerMetre = Angle / (2.0f * HalfWindow / 100.0f);
		OutValues.Add(FMath::Clamp(CurvaturePerMetre * L.CurvatureScale, -5.0f, 5.0f));
	}

	if (L.bReportGrade)
	{
		// Road slope at each distance ahead: height change over the same 5 m window (+ = uphill).
		for (int32 i = 0; i < L.GetNumCurvatures(); ++i)
		{
			const float D = D0 + i * L.CurvatureSpacing;
			const float Rise = static_cast<float>(Track->GetLocationAtDistance(D + HalfWindow).Z - Track->GetLocationAtDistance(D - HalfWindow).Z);
			OutValues.Add(FMath::Clamp(Rise / (2.0f * HalfWindow) * L.GradeScale, -5.0f, 5.0f));
		}
	}

	if (L.bReportPolyline)
	{
		// Lane centre points ahead in the car's frame, in units of 10 m.
		for (int32 i = 0; i < L.GetNumCurvatures(); ++i)
		{
			const FVector P = CarTransform.InverseTransformPositionNoScale(Track->GetLocationAtDistance(D0 + i * L.CurvatureSpacing));
			OutValues.Add(FMath::Clamp(static_cast<float>(P.X) / 1000.0f, -10.0f, 10.0f));
			OutValues.Add(FMath::Clamp(static_cast<float>(P.Y) / 1000.0f, -10.0f, 10.0f));
			OutValues.Add(FMath::Clamp(static_cast<float>(P.Z) / 1000.0f, -10.0f, 10.0f));
		}
	}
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
