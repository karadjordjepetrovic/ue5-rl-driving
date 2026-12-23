#include "Track/TrackSpline.h"
#include "DrawDebugHelpers.h"
#include "DrivingRL.h"
#include "Components/SplineComponent.h"
#include "Engine/World.h"
#include "CollisionQueryParams.h"
#include "DrivingRL.h"
#include "LandscapeSplinesComponent.h"
#include "LandscapeSplineSegment.h"
#include "LandscapeSplineControlPoint.h"
#include "ILandscapeSplineInterface.h"
#include "EngineUtils.h"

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

bool ATrackSpline::IsBelowTrack(const FVector& WorldLocation, float Depth) const
{
	const FVector Closest = Spline->FindLocationClosestToWorldLocation(WorldLocation, ESplineCoordinateSpace::World);
	return WorldLocation.Z < Closest.Z - Depth;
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

	const FVector CentreLine = Location;
	Location.X += (Rng.FRand() - 0.5f) * 2.0f * SpawnPositionJitter;
	Location.Y += (Rng.FRand() - 0.5f) * 2.0f * SpawnPositionJitter;

	// Snap to the ground at the jittered spot: on slopes and banking the terrain beside the centre line can be
	// higher than the centre line, and a car spawned inside the terrain falls through the world.
	bool bGrounded = false;
	if (UWorld* World = GetWorld())
	{
		FCollisionObjectQueryParams Ground;
		Ground.AddObjectTypesToQuery(ECC_WorldStatic);
		FHitResult Hit;
		const FVector TraceStart = FVector(Location.X, Location.Y, CentreLine.Z + 1500.0f);
		const FVector TraceEnd = FVector(Location.X, Location.Y, CentreLine.Z - 1500.0f);
		if (World->LineTraceSingleByObjectType(Hit, TraceStart, TraceEnd, Ground, FCollisionQueryParams(SCENE_QUERY_STAT(TrackSpawnGround), false, this)))
		{
			Location.Z = Hit.Location.Z + SpawnHeight;
			bGrounded = true;
		}
	}
	if (!bGrounded)
	{
		// No ground found at the jittered spot: use the centre line itself.
		Location = CentreLine + FVector(0.0f, 0.0f, SpawnHeight);
	}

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

void ATrackSpline::CopyFromActor()
{
	if (!SourceActor)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("CopyFromActor: set Source Actor first."));
		return;
	}

	const USplineComponent* Source = SourceActor->FindComponentByClass<USplineComponent>();
	if (!Source || Source == Spline)
	{
		if (!CopyFromLandscapeSpline(SourceActor))
		{
			UE_LOG(LogDrivingRL, Error, TEXT("CopyFromActor: %s has no spline component and no landscape spline."), *SourceActor->GetName());
		}
		return;
	}

	const int32 Num = Source->GetNumberOfSplinePoints();
	if (Num < 3)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("CopyFromActor: source spline has only %d points."), Num);
		return;
	}

	// Open source whose ends meet: drop the duplicated last point and close the loop.
	int32 CopyNum = Num;
	if (!Source->IsClosedLoop())
	{
		const float Gap = FVector::Dist(
			Source->GetLocationAtSplinePoint(0, ESplineCoordinateSpace::World),
			Source->GetLocationAtSplinePoint(Num - 1, ESplineCoordinateSpace::World));
		if (Gap < 100.0f)
		{
			CopyNum = Num - 1;
		}
		else if (Gap > CloseGapTolerance)
		{
			UE_LOG(LogDrivingRL, Warning, TEXT("CopyFromActor: source spline is open and its ends are %.0f m apart; closing it anyway."), Gap / 100.0f);
		}
	}

	Modify();
	Spline->Modify();
	Spline->ClearSplinePoints(false);

	for (int32 i = 0; i < CopyNum; ++i)
	{
		Spline->AddSplinePoint(Source->GetLocationAtSplinePoint(i, ESplineCoordinateSpace::World), ESplineCoordinateSpace::World, false);
		Spline->SetTangentsAtSplinePoint(i,
			Source->GetArriveTangentAtSplinePoint(i, ESplineCoordinateSpace::World),
			Source->GetLeaveTangentAtSplinePoint(i, ESplineCoordinateSpace::World),
			ESplineCoordinateSpace::World, false);
		Spline->SetSplinePointType(i, Source->GetSplinePointType(i), false);
	}

	Spline->SetClosedLoop(true, false);
	Spline->UpdateSpline();

	UE_LOG(LogDrivingRL, Display, TEXT("CopyFromActor: copied %d points from %s, track length %.0f m."),
		CopyNum, *SourceActor->GetName(), GetLength() / 100.0f);
}

ULandscapeSplinesComponent* ATrackSpline::FindLandscapeSplines(AActor* Actor)
{
	if (!Actor)
	{
		return nullptr;
	}
	if (ILandscapeSplineInterface* Owner = Cast<ILandscapeSplineInterface>(Actor))
	{
		if (ULandscapeSplinesComponent* C = Owner->GetSplinesComponent())
		{
			return C;
		}
	}
	return Actor->FindComponentByClass<ULandscapeSplinesComponent>();
}

bool ATrackSpline::BuildLandscapeCentreLine(const ULandscapeSplinesComponent* Splines, TArray<FVector>& OutCentre,
	int32& OutChained, bool& bOutClosed, float& OutWidthAvg, float& OutWidthMin)
{
	OutCentre.Reset();
	OutChained = 0;
	bOutClosed = false;
	OutWidthAvg = 0.0f;
	OutWidthMin = 0.0f;

	if (!Splines || Splines->GetSegments().Num() == 0)
	{
		return false;
	}

	const TArray<TObjectPtr<ULandscapeSplineSegment>>& Segments = Splines->GetSegments();
	const FTransform ToWorld = Splines->GetComponentTransform();

	TArray<bool> Used;
	Used.Init(false, Segments.Num());

	double WidthSum = 0.0;
	float WidthMin = TNumericLimits<float>::Max();
	int32 WidthSamples = 0;

	auto AppendSegment = [&](const ULandscapeSplineSegment* Segment, bool bReverse)
	{
		const TArray<FLandscapeSplineInterpPoint>& Points = Segment->GetPoints();
		for (int32 k = 0; k < Points.Num(); ++k)
		{
			const FLandscapeSplineInterpPoint& P = Points[bReverse ? Points.Num() - 1 - k : k];
			OutCentre.Add(ToWorld.TransformPosition(P.Center));
			const float Width = static_cast<float>(FVector::Dist(P.Left, P.Right) * ToWorld.GetScale3D().X);
			WidthSum += Width;
			WidthMin = FMath::Min(WidthMin, Width);
			++WidthSamples;
		}
	};

	if (!Segments[0])
	{
		return false;
	}
	Used[0] = true;
	AppendSegment(Segments[0], false);
	const ULandscapeSplineControlPoint* StartPoint = Segments[0]->Connections[0].ControlPoint;
	const ULandscapeSplineControlPoint* EndPoint = Segments[0]->Connections[1].ControlPoint;
	OutChained = 1;

	while (EndPoint && EndPoint != StartPoint)
	{
		int32 Next = INDEX_NONE;
		bool bReverse = false;
		for (int32 i = 0; i < Segments.Num(); ++i)
		{
			if (Used[i] || !Segments[i])
			{
				continue;
			}
			if (Segments[i]->Connections[0].ControlPoint == EndPoint)
			{
				Next = i;
				bReverse = false;
				break;
			}
			if (Segments[i]->Connections[1].ControlPoint == EndPoint)
			{
				Next = i;
				bReverse = true;
				break;
			}
		}
		if (Next == INDEX_NONE)
		{
			break;
		}
		Used[Next] = true;
		AppendSegment(Segments[Next], bReverse);
		EndPoint = Segments[Next]->Connections[bReverse ? 0 : 1].ControlPoint;
		++OutChained;
	}

	bOutClosed = (EndPoint == StartPoint);
	OutWidthAvg = WidthSamples ? static_cast<float>(WidthSum / WidthSamples) : 0.0f;
	OutWidthMin = WidthSamples ? WidthMin : 0.0f;
	return OutCentre.Num() >= 3;
}

static float DrivingRLPolylineLength(const TArray<FVector>& Points)
{
	double Length = 0.0;
	for (int32 i = 1; i < Points.Num(); ++i)
	{
		Length += FVector::Dist(Points[i - 1], Points[i]);
	}
	return static_cast<float>(Length);
}

bool ATrackSpline::CopyFromLandscapeSpline(AActor* Actor)
{
	TArray<FVector> Centre;
	int32 Chained = 0;
	bool bClosed = false;
	float WidthAvg = 0.0f, WidthMin = 0.0f;

	ULandscapeSplinesComponent* Splines = FindLandscapeSplines(Actor);
	UE_LOG(LogDrivingRL, Display, TEXT("CopyFromActor: %s -> landscape splines component: %s, segments: %d, control points: %d"),
		*Actor->GetName(), Splines ? *Splines->GetName() : TEXT("none"),
		Splines ? Splines->GetSegments().Num() : 0, Splines ? Splines->GetControlPoints().Num() : 0);

	FString UsedName = Actor->GetName();
	if (!BuildLandscapeCentreLine(Splines, Centre, Chained, bClosed, WidthAvg, WidthMin))
	{
		// Fall back: scan every landscape spline in the level, keep the longest centre line.
		UE_LOG(LogDrivingRL, Display, TEXT("CopyFromActor: no road in %s, scanning all landscape splines in the level..."), *Actor->GetName());
		float BestLength = 0.0f;
		for (TActorIterator<AActor> It(GetWorld()); It; ++It)
		{
			ULandscapeSplinesComponent* Candidate = FindLandscapeSplines(*It);
			if (!Candidate)
			{
				continue;
			}
			TArray<FVector> C;
			int32 Ch = 0;
			bool bCl = false;
			float WA = 0.0f, WM = 0.0f;
			const bool bOk = BuildLandscapeCentreLine(Candidate, C, Ch, bCl, WA, WM);
			const float Length = bOk ? DrivingRLPolylineLength(C) : 0.0f;
			UE_LOG(LogDrivingRL, Display, TEXT("  candidate %s: %d segments, %d chained, %s, %.0f m"),
				*It->GetName(), Candidate->GetSegments().Num(), Ch, bCl ? TEXT("closed") : TEXT("open"), Length / 100.0f);
			if (bOk && Length > BestLength)
			{
				BestLength = Length;
				Centre = MoveTemp(C);
				Chained = Ch;
				bClosed = bCl;
				WidthAvg = WA;
				WidthMin = WM;
				UsedName = It->GetName();
			}
		}
		if (Centre.Num() < 3)
		{
			return false;
		}
	}

	Modify();
	Spline->Modify();
	Spline->ClearSplinePoints(false);

	// Resample every LandscapePointSpacing (segment joins repeat points).
	FVector Last = Centre[0];
	Spline->AddSplinePoint(Last, ESplineCoordinateSpace::World, false);
	for (const FVector& P : Centre)
	{
		if (FVector::Dist(P, Last) >= LandscapePointSpacing)
		{
			Spline->AddSplinePoint(P, ESplineCoordinateSpace::World, false);
			Last = P;
		}
	}
	const int32 Num = Spline->GetNumberOfSplinePoints();
	if (Num > 3 && FVector::Dist(Spline->GetLocationAtSplinePoint(Num - 1, ESplineCoordinateSpace::World), Centre[0]) < 0.5f * LandscapePointSpacing)
	{
		Spline->RemoveSplinePoint(Num - 1, false);
	}

	Spline->SetClosedLoop(true, false);
	Spline->UpdateSpline();

	UE_LOG(LogDrivingRL, Display, TEXT("CopyFromActor: used %s, %d segments chained (%s), %d points, track length %.0f m, road width avg %.1f m / min %.1f m."),
		*UsedName, Chained, bClosed ? TEXT("closed loop") : TEXT("OPEN - closed artificially"),
		Spline->GetNumberOfSplinePoints(), GetLength() / 100.0f, WidthAvg / 100.0f, WidthMin / 100.0f);

	return true;
}

void ATrackSpline::ShowDistanceMarkers()
{
	UWorld* World = GetWorld();
	if (!World || !Spline)
	{
		return;
	}
	FlushPersistentDebugLines(World);
	const float Length = GetLength();
	for (float D = 0.0f; D < Length; D += MarkerSpacingM * 100.0f)
	{
		const FVector P = Spline->GetLocationAtDistanceAlongSpline(D, ESplineCoordinateSpace::World);
		DrawDebugLine(World, P, P + FVector(0, 0, 800), FColor::Cyan, true, -1.0f, 0, 25.0f);
	}
	const float H = FMath::Clamp(HighlightDistanceM * 100.0f, 0.0f, Length);
	const FVector P = Spline->GetLocationAtDistanceAlongSpline(H, ESplineCoordinateSpace::World);
	const FVector Right = Spline->GetRightVectorAtDistanceAlongSpline(H, ESplineCoordinateSpace::World);
	DrawDebugLine(World, P, P + FVector(0, 0, 3000), FColor::Red, true, -1.0f, 0, 60.0f);
	DrawDebugSphere(World, P + FVector(0, 0, 3000), 300.0f, 12, FColor::Red, true, -1.0f, 0, 20.0f);
	DrawDebugLine(World, P - Right * 1080.0f + FVector(0, 0, 30), P + Right * 1080.0f + FVector(0, 0, 30), FColor::Red, true, -1.0f, 0, 25.0f);
	DrawDebugLine(World, P - Right * 800.0f + FVector(0, 0, 60), P + Right * 800.0f + FVector(0, 0, 60), FColor::Yellow, true, -1.0f, 0, 25.0f);
	UE_LOG(LogDrivingRL, Display, TEXT("Track distance %.0f m is at world (%.0f, %.0f, %.0f): red pillar. Red bar = 10.8 m each side (road for the perception inputs), yellow = 8 m (eval off-track limit), cyan pillars every %.0f m."),
		H / 100.0f, P.X, P.Y, P.Z, MarkerSpacingM);
}

void ATrackSpline::ClearDistanceMarkers()
{
	if (UWorld* World = GetWorld())
	{
		FlushPersistentDebugLines(World);
	}
}
