#include "RL/DrivingInteractor.h"
#include "Vehicle/DrivingPawn.h"
#include "Track/TrackSpline.h"
#include "DrivingRL.h"

#include "LearningAgentsObservations.h"
#include "LearningAgentsActions.h"
#include "Components/SplineComponent.h"
#include "Components/PrimitiveComponent.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Inference/DrivingLiveUpscaler.h"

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
	static const FName Imu(TEXT("Imu"));
	static const FName Radar(TEXT("Radar"));
	static const FName RoadRays(TEXT("RoadRays"));
	static const FName Objects(TEXT("Objects"));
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
	if (!bUseLaneSensor && bUseTrackObservation)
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
	else if (bUseTrackObservation)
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

	if (bUseImu)
	{
		Root.Add(DrivingNames::Imu, ULearningAgentsObservations::SpecifyContinuousObservation(InObservationSchema, 3, FLearningAgentsObservationNormalizationSettings(), true, DrivingNames::Imu));
	}
	if (bUseRadar)
	{
		Root.Add(DrivingNames::Radar, ULearningAgentsObservations::SpecifyContinuousObservation(InObservationSchema, 3, FLearningAgentsObservationNormalizationSettings(), true, DrivingNames::Radar));
	}
	if (bUsePerception)
	{
		using namespace DrivingPerceptionObs;
		if (Perception.bRoadRays)
		{
			Root.Add(DrivingNames::RoadRays, ULearningAgentsObservations::SpecifyContinuousObservation(InObservationSchema, NumRoadRays, FLearningAgentsObservationNormalizationSettings(), true, DrivingNames::RoadRays));
		}
		if (Perception.bObjects)
		{
			Root.Add(DrivingNames::Objects, ULearningAgentsObservations::SpecifyContinuousObservation(InObservationSchema, NumObjects * ValuesPerObject, FLearningAgentsObservationNormalizationSettings(), true, DrivingNames::Objects));
		}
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
	if (bUseLaneSensor || !bUseTrackObservation)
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
	else if (bUseTrackObservation)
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

	if (bUseImu)
	{
		TArray<float> Imu;
		ComputeImuValues(*Car, AgentId, Imu);
		Root.Add(DrivingNames::Imu, ULearningAgentsObservations::MakeContinuousObservation(InObservationObject, Imu, true, DrivingNames::Imu));
	}
	if (bUseRadar)
	{
		TArray<float> Radar;
		ComputeRadarValues(*Car, Radar);
		Root.Add(DrivingNames::Radar, ULearningAgentsObservations::MakeContinuousObservation(InObservationObject, Radar, true, DrivingNames::Radar));
	}
	if (bUsePerception)
	{
		TArray<float> RoadRays, Objects;
		(ComputePerceptionValues(*Car, RoadRays, Objects) ? DiagPerceptionLive : DiagPerceptionTruth)++;
		if (Perception.bRoadRays)
		{
			Root.Add(DrivingNames::RoadRays, ULearningAgentsObservations::MakeContinuousObservation(InObservationObject, RoadRays, true, DrivingNames::RoadRays));
		}
		if (Perception.bObjects)
		{
			Root.Add(DrivingNames::Objects, ULearningAgentsObservations::MakeContinuousObservation(InObservationObject, Objects, true, DrivingNames::Objects));
		}
	}

	OutObservationObjectElement = ULearningAgentsObservations::MakeStructObservation(InObservationObject, Root);
}

void UDrivingInteractor::ComputeImuValues(const ADrivingPawn& Car, int32 AgentId, TArray<float>& OutValues)
{
	// [yaw rate / 90 deg/s, forward acceleration / 1 g, sideways acceleration (+ = right) / 1 g], with small noise.
	OutValues.Reset(3);
	if (ImuPrevVelocity.Num() <= AgentId)
	{
		ImuPrevVelocity.SetNumZeroed(AgentId + 1);
		ImuPrevTime.Init(-1.0, AgentId + 1);
	}
	const FTransform T = Car.GetActorTransform();
	const FVector V = Car.GetVelocity();
	const double Now = Car.GetWorld() ? Car.GetWorld()->GetTimeSeconds() : 0.0;
	const double Dt = Now - ImuPrevTime[AgentId];

	FVector AccLocal = FVector::ZeroVector;
	// First observation, a respawn (velocity jump) or a long gap: no acceleration reading this time.
	if (ImuPrevTime[AgentId] >= 0.0 && Dt > 1e-3 && Dt < 0.5 && (V - ImuPrevVelocity[AgentId]).Size() < 3000.0)
	{
		AccLocal = T.InverseTransformVectorNoScale((V - ImuPrevVelocity[AgentId]) / Dt);
	}
	ImuPrevVelocity[AgentId] = V;
	ImuPrevTime[AgentId] = Now;

	float YawRate = 0.0f;
	if (const UPrimitiveComponent* Body = Cast<UPrimitiveComponent>(Car.GetRootComponent()))
	{
		YawRate = static_cast<float>(Body->GetPhysicsAngularVelocityInDegrees().Z);
	}
	constexpr float G = 980.0f;
	OutValues.Add(FMath::Clamp(YawRate / 90.0f + SensorNoise.FRandRange(-0.02f, 0.02f), -3.0f, 3.0f));
	OutValues.Add(FMath::Clamp(static_cast<float>(AccLocal.X) / G + SensorNoise.FRandRange(-0.02f, 0.02f), -3.0f, 3.0f));
	OutValues.Add(FMath::Clamp(static_cast<float>(AccLocal.Y) / G + SensorNoise.FRandRange(-0.02f, 0.02f), -3.0f, 3.0f));
}

void UDrivingInteractor::ComputeRadarValues(const ADrivingPawn& Car, TArray<float>& OutValues)
{
	// [range / RadarRange (1 = nothing), closing speed / 20 m/s (+ = getting closer), detected 0/1].
	OutValues.Reset(3);
	const UWorld* World = Car.GetWorld();
	const FTransform T = Car.GetActorTransform();
	const FVector Origin = T.GetLocation() + T.GetRotation().GetForwardVector() * 230.0 + FVector(0, 0, 50.0); // front bumper
	const float CosHalf = FMath::Cos(FMath::DegreesToRadians(RadarHalfAngle));

	const ADrivingPawn* Best = nullptr;
	double BestRange = RadarRange;
	for (TActorIterator<ADrivingPawn> It(const_cast<UWorld*>(World)); It; ++It)
	{
		const ADrivingPawn* Other = *It;
		if (Other == &Car) continue;
		const FVector Local = T.InverseTransformPositionNoScale(Other->GetActorLocation());
		const double Range = Local.Size2D();
		if (Range >= BestRange || Local.X <= 0.0 || Local.X / FMath::Max(Range, 1.0) < CosHalf) continue;
		Best = Other;
		BestRange = Range;
	}
	if (Best && World)
	{
		// Line of sight: the radar doesn't see a car hidden behind a wall or another car.
		FHitResult Hit;
		FCollisionQueryParams Params(SCENE_QUERY_STAT(DrivingRadar), false, &Car);
		const FVector Target = Best->GetActorLocation() + FVector(0, 0, 50.0);
		if (World->LineTraceSingleByChannel(Hit, Origin, Target, ECC_Visibility, Params) && Hit.GetActor() != Best)
		{
			Best = nullptr;
		}
	}
	if (!Best)
	{
		OutValues.Append({ 1.0f, 0.0f, 0.0f });
		return;
	}
	const FVector Dir = (Best->GetActorLocation() - T.GetLocation()).GetSafeNormal2D();
	const float Closing = static_cast<float>(FVector::DotProduct(Car.GetVelocity() - Best->GetVelocity(), Dir));
	const float Range = static_cast<float>(BestRange) * (1.0f + RadarRangeNoise * SensorNoise.GetFraction() * 2.0f - RadarRangeNoise);
	OutValues.Add(FMath::Clamp(Range / RadarRange, 0.0f, 1.0f));
	OutValues.Add(FMath::Clamp((Closing + SensorNoise.FRandRange(-RadarSpeedNoise, RadarSpeedNoise)) / 2000.0f, -3.0f, 3.0f));
	OutValues.Add(1.0f);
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

// ---------------------------------------------------------------- Phase 6D: perception inputs

float UDrivingInteractor::Gauss(float Sigma)
{
	// Box-Muller
	const float U1 = FMath::Max(SensorNoise.GetFraction(), 1e-6f), U2 = SensorNoise.GetFraction();
	return Sigma * FMath::Sqrt(-2.0f * FMath::Loge(U1)) * FMath::Cos(2.0f * PI * U2);
}

void UDrivingInteractor::TruthRoadRays(const ADrivingPawn& Car, TArray<float>& OutRays) const
{
	// How far the road reaches along each ray: road = within RoadHalfWidth of the track centre line (car frame, top-down).
	using namespace DrivingPerceptionObs;
	OutRays.Reset(NumRoadRays);
	const FTransform T = Car.GetActorTransform();
	const float D0 = Track->GetClosestDistance(T.GetLocation());
	TArray<FVector2D> Line;
	for (float d = -1000.0f; d <= RayMax + 1500.0f; d += 300.0f)
	{
		const FVector L = T.InverseTransformPositionNoScale(Track->GetLocationAtDistance(Track->WrapDistance(D0 + d)));
		Line.Add(FVector2D(L.X, L.Y));
	}
	const float HalfW = Perception.RoadHalfWidth;
	auto DistToLine = [&Line](const FVector2D& Q)
	{
		float Best = TNumericLimits<float>::Max();
		for (int32 i = 0; i + 1 < Line.Num(); ++i)
		{
			const FVector2D A = Line[i], AB = Line[i + 1] - Line[i];
			const float Len2 = static_cast<float>(AB.SizeSquared());
			const float Tt = Len2 > 1.0f ? FMath::Clamp(static_cast<float>(FVector2D::DotProduct(Q - A, AB)) / Len2, 0.0f, 1.0f) : 0.0f;
			Best = FMath::Min(Best, static_cast<float>((Q - (A + Tt * AB)).Size()));
		}
		return Best;
	};
	for (int32 r = 0; r < NumRoadRays; ++r)
	{
		const float Ang = FMath::DegreesToRadians(-40.0f + 5.0f * r);
		const FVector2D Dir(FMath::Cos(Ang), FMath::Sin(Ang));
		float Dist = RayMax;
		for (float S = RayMin; S < RayMax; S += 50.0f)
		{
			if (DistToLine(Dir * S) > HalfW)
			{
				Dist = S;
				break;
			}
		}
		OutRays.Add(Dist);
	}
}

void UDrivingInteractor::TruthObjects(const ADrivingPawn& Car, TArray<FPerceivedTruth>& OutObjects)
{
	const FDrivingPerceptionObsSettings& S = Perception;
	OutObjects.Reset();
	UWorld* World = Car.GetWorld();
	if (!World) return;
	if (!bObstaclesGathered)
	{
		// Cones etc.: the same actors the segmentation labels as obstacles (tag "Obstacle"), every mesh instance.
		bObstaclesGathered = true;
		for (TActorIterator<AActor> It(World); It; ++It)
		{
			if (!It->ActorHasTag(TEXT("Obstacle"))) continue;
			TArray<UPrimitiveComponent*> Prims;
			It->GetComponents(Prims);
			for (UPrimitiveComponent* Prim : Prims)
			{
				if (const UInstancedStaticMeshComponent* Ism = Cast<UInstancedStaticMeshComponent>(Prim))
				{
					for (int32 i = 0; i < Ism->GetInstanceCount(); ++i)
					{
						FTransform IT;
						if (Ism->GetInstanceTransform(i, IT, true)) ObstaclePositions.Add(IT.GetLocation());
					}
				}
				else
				{
					ObstaclePositions.Add(Prim->GetComponentLocation());
				}
			}
		}
		UE_LOG(LogDrivingRL, Display, TEXT("DrivingInteractor: %d obstacles (tag Obstacle) for the perception inputs"), ObstaclePositions.Num());
	}

	const FTransform T = Car.GetActorTransform();
	const FVector EgoVel = Car.GetVelocity();
	const float CosFov = FMath::Cos(FMath::DegreesToRadians(S.FovHalfAngle));
	auto Consider = [&](const FVector& WorldPos, const FVector& WorldVel, bool bCar)
	{
		const FVector L = T.InverseTransformPositionNoScale(WorldPos);
		const float Range = static_cast<float>(L.Size2D());
		if (L.X <= 0.0 || Range > S.ObjectRange || Range < 1.0f || L.X / Range < CosFov) return;
		const FVector V = T.InverseTransformVectorNoScale(WorldVel - EgoVel);
		OutObjects.Add({ FVector2D(L.X, L.Y), FVector2D(V.X, V.Y), bCar, Range, FMath::Atan2(static_cast<float>(L.Y), static_cast<float>(L.X)) });
	};
	for (TActorIterator<ADrivingPawn> It(World); It; ++It)
	{
		if (*It != &Car) Consider(It->GetActorLocation(), It->GetVelocity(), true);
	}
	for (const FVector& P : ObstaclePositions)
	{
		Consider(P, FVector::ZeroVector, false);
	}

	// Hidden behind a closer car (about 2 m wide) -> not seen.
	OutObjects.Sort([](const FPerceivedTruth& A, const FPerceivedTruth& B) { return A.Range < B.Range; });
	TArray<FPerceivedTruth> Seen;
	for (const FPerceivedTruth& O : OutObjects)
	{
		bool bHidden = false;
		for (const FPerceivedTruth& N : Seen)
		{
			if (N.bCar && O.Range > N.Range + 300.0f && FMath::Abs(O.Bearing - N.Bearing) < FMath::Atan(100.0f / N.Range))
			{
				bHidden = true;
				break;
			}
		}
		if (!bHidden) Seen.Add(O);
	}
	OutObjects = MoveTemp(Seen);

	if (!S.bTruthNoise) return;
	// The perception stack's errors (6C): misses by range, position / velocity noise, fake cars.
	TArray<FPerceivedTruth> Noisy;
	for (FPerceivedTruth O : OutObjects)
	{
		const int32 Bin = O.Range < 2000.0f ? 0 : O.Range < 4000.0f ? 1 : 2;
		const FVector& P = O.bCar ? S.CarDetection : S.ObstacleDetection;
		if (SensorNoise.GetFraction() > static_cast<float>(P[Bin])) continue;
		O.Pos += FVector2D(Gauss(S.PositionNoise), Gauss(S.PositionNoise));
		O.RelVel += FVector2D(Gauss(S.VelocityNoise), Gauss(S.VelocityNoise));
		Noisy.Add(O);
	}
	if (SensorNoise.GetFraction() < S.FakeObjectChance)
	{
		const float Range = SensorNoise.FRandRange(1000.0f, 6000.0f), Bearing = FMath::DegreesToRadians(SensorNoise.FRandRange(-40.0f, 40.0f));
		Noisy.Add({ FVector2D(Range * FMath::Cos(Bearing), Range * FMath::Sin(Bearing)),
			FVector2D(-EgoVel.Size2D() + Gauss(S.VelocityNoise), Gauss(S.VelocityNoise)), true, Range, Bearing }); // a wall seen as a car: static, so closing at our speed
	}
	Noisy.Sort([](const FPerceivedTruth& A, const FPerceivedTruth& B) { return A.Range < B.Range; });
	OutObjects = MoveTemp(Noisy);
}

bool UDrivingInteractor::ComputePerceptionValues(const ADrivingPawn& Car, TArray<float>& OutRays, TArray<float>& OutObjects)
{
	using namespace DrivingPerceptionObs;
	OutRays.Reset(NumRoadRays);
	OutObjects.Reset(NumObjects * ValuesPerObject);

	// Live: the perception stack running on this car (Phase 6C), if there is one with a result.
	const FDrivingPerceptionOutput* Live = nullptr;
	if (Perception.Source == EDrivingPerceptionSource::Live && Car.GetWorld())
	{
		if (!bLiveSearched)
		{
			bLiveSearched = true;
			for (TActorIterator<ADrivingLiveUpscaler> It(Car.GetWorld()); It; ++It)
			{
				if (const ADrivingPawn* CamCar = It->GetCameraCar()) LiveByCar.Add(const_cast<ADrivingPawn*>(CamCar), *It);
			}
			if (LiveByCar.Num() == 0) bLiveSearched = false; // the upscaler attaches its camera after a warm-up: look again later
		}
		if (const TWeakObjectPtr<ADrivingLiveUpscaler>* Found = LiveByCar.Find(const_cast<ADrivingPawn*>(&Car)))
		{
			if (Found->IsValid() && (*Found)->GetPerception().Frame >= 0 && (*Found)->GetPerception().RoadRays.Num() == NumRoadRays)
			{
				Live = &(*Found)->GetPerception();
			}
		}
	}

	struct FSlot { FVector2D Pos, RelVel; bool bCar; float Range; };
	TArray<FSlot> Slots;
	if (Live)
	{
		for (float R : Live->RoadRays) OutRays.Add(FMath::Clamp(R / RayMax, 0.0f, 1.0f));
		const FTransform T = Car.GetActorTransform();
		const FVector EgoVel = Car.GetVelocity();
		for (const FDrivingPerceivedObject& O : Live->Objects)
		{
			// O.Local is in the LiDAR frame: car-aligned, on the roof -> x, y are the car frame's (z differs).
			const FVector V = T.InverseTransformVectorNoScale(FVector(O.VelWorld.X, O.VelWorld.Y, 0.0) - FVector(EgoVel.X, EgoVel.Y, 0.0));
			Slots.Add({ FVector2D(O.Local.X, O.Local.Y), FVector2D(V.X, V.Y), O.Class == DrivingSeg::Car, static_cast<float>(FVector2D(O.Local.X, O.Local.Y).Size()) });
		}
		Slots.Sort([](const FSlot& A, const FSlot& B) { return A.Range < B.Range; });
	}
	else
	{
		TArray<float> Rays;
		TruthRoadRays(Car, Rays);
		for (float R : Rays) OutRays.Add(FMath::Clamp(R / RayMax, 0.0f, 1.0f));
		TArray<FPerceivedTruth> Objs;
		TruthObjects(Car, Objs);
		for (const FPerceivedTruth& O : Objs) Slots.Add({ O.Pos, O.RelVel, O.bCar, O.Range });
	}

	for (int32 i = 0; i < NumObjects; ++i)
	{
		if (i < Slots.Num())
		{
			const FSlot& O = Slots[i];
			OutObjects.Append({ FMath::Clamp(static_cast<float>(O.Pos.X) / 5000.0f, -3.0f, 3.0f), FMath::Clamp(static_cast<float>(O.Pos.Y) / 5000.0f, -3.0f, 3.0f),
				FMath::Clamp(static_cast<float>(O.RelVel.X) / 2000.0f, -3.0f, 3.0f), FMath::Clamp(static_cast<float>(O.RelVel.Y) / 2000.0f, -3.0f, 3.0f),
				O.bCar ? 1.0f : 0.0f, 1.0f });
		}
		else
		{
			OutObjects.Append({ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f });
		}
	}
	return Live != nullptr;
}
