#include "Track/TrackSpline.h"
#include "Components/SplineComponent.h"
#include "Engine/World.h"
#include "CollisionQueryParams.h"

ATrackSpline::ATrackSpline()
{
	PrimaryActorTick.bCanEverTick = false;

	Spline = CreateDefaultSubobject<USplineComponent>(TEXT("TrackSpline"));
	Spline->SetClosedLoop(true);
	RootComponent = Spline;
}

float ATrackSpline::GetLength() const
{
	return Spline->GetSplineLength();
}

float ATrackSpline::WrapDistance(float Distance) const
{
	const float Length = GetLength();
	if (Length <= KINDA_SMALL_NUMBER)
	{
		return 0.0f;
	}
	float Wrapped = FMath::Fmod(Distance, Length);
	if (Wrapped < 0.0f)
	{
		Wrapped += Length;
	}
	return Wrapped;
}

float ATrackSpline::SignedDelta(float From, float To) const
{
	const float Length = GetLength();
	float Delta = WrapDistance(To) - WrapDistance(From);
	if (Delta > 0.5f * Length)
	{
		Delta -= Length;
	}
	else if (Delta <= -0.5f * Length)
	{
		Delta += Length;
	}
	return Delta;
}

float ATrackSpline::GetClosestDistance(const FVector& WorldLocation) const
{
	return Spline->GetDistanceAlongSplineAtLocation(WorldLocation, ESplineCoordinateSpace::World);
}

float ATrackSpline::GetDistanceFromTrack(const FVector& WorldLocation) const
{
	const FVector Closest = Spline->FindLocationClosestToWorldLocation(WorldLocation, ESplineCoordinateSpace::World);
	return FVector::Dist(WorldLocation, Closest);
}

FVector ATrackSpline::GetLocationAtDistance(float Distance) const
{
	return Spline->GetLocationAtDistanceAlongSpline(WrapDistance(Distance), ESplineCoordinateSpace::World);
}

FVector ATrackSpline::GetDirectionAtDistance(float Distance) const
{
	return Spline->GetDirectionAtDistanceAlongSpline(WrapDistance(Distance), ESplineCoordinateSpace::World);
}

FTransform ATrackSpline::SampleSpawnTransform(const FRandomStream& Rng) const
{
	const float Distance = Rng.FRand() * GetLength();

	FVector Location = Spline->GetLocationAtDistanceAlongSpline(Distance, ESplineCoordinateSpace::World);
	const FRotator SplineRotation = Spline->GetRotationAtDistanceAlongSpline(Distance, ESplineCoordinateSpace::World);

	Location.X += (Rng.FRand() - 0.5f) * 2.0f * SpawnPositionJitter;
	Location.Y += (Rng.FRand() - 0.5f) * 2.0f * SpawnPositionJitter;
	Location.Z += SpawnHeight;

	const float Yaw = SplineRotation.Yaw + (Rng.FRand() - 0.5f) * 2.0f * SpawnYawJitter;

	return FTransform(FRotator(0.0f, Yaw, 0.0f), Location);
}

void ATrackSpline::MakeCircle()
{
	Modify();
	Spline->Modify();

	Spline->ClearSplinePoints(false);

	FCollisionQueryParams Params(SCENE_QUERY_STAT(TrackSplineGroundSnap), true, this);

	for (int32 i = 0; i < CirclePoints; ++i)
	{
		const float Angle = 2.0f * UE_PI * i / CirclePoints;
		FVector Point = CircleCenter + FVector(FMath::Cos(Angle), FMath::Sin(Angle), 0.0f) * CircleRadius;

		// Snap onto the ground so spawned cars start on the road, not inside it.
		FHitResult Hit;
		const FVector TraceStart(Point.X, Point.Y, CircleCenter.Z + 100000.0f);
		const FVector TraceEnd(Point.X, Point.Y, CircleCenter.Z - 100000.0f);
		if (GetWorld() && GetWorld()->LineTraceSingleByChannel(Hit, TraceStart, TraceEnd, ECC_WorldStatic, Params))
		{
			Point.Z = Hit.ImpactPoint.Z + CircleGroundOffset;
		}

		Spline->AddSplinePoint(Point, ESplineCoordinateSpace::World, false);
		Spline->SetSplinePointType(i, ESplinePointType::Curve, false);
	}

	Spline->SetClosedLoop(true, false);
	Spline->UpdateSpline();
}
