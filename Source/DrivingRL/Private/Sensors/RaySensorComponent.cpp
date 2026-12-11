#include "Sensors/RaySensorComponent.h"
#include "Vehicle/DrivingPawn.h"

#include "CollisionQueryParams.h"
#include "DrawDebugHelpers.h"
#include "Engine/World.h"

URaySensorComponent::URaySensorComponent()
{
	PrimaryComponentTick.bCanEverTick = false;
	NoiseRng.Initialize(1234);
}

void URaySensorComponent::GetRayLocal(int32 Index, FVector& OutStart, FVector& OutDir, float& OutRange) const
{
	const FRaySensorSettings& S = Settings;
	if (S.Pattern == ERayPattern::Ring)
	{
		const float AngleRad = FMath::DegreesToRadians(GetRayAngle(Index));
		OutStart = FVector::ZeroVector;
		OutDir = FVector(FMath::Cos(AngleRad), FMath::Sin(AngleRad), 0.0f);
		OutRange = S.Range;
		return;
	}

	if (S.Pattern == ERayPattern::Droplet)
	{
		const float AngleDeg = GetRayAngle(Index);
		const float AngleRad = FMath::DegreesToRadians(AngleDeg);
		OutStart = FVector::ZeroVector;
		OutDir = FVector(FMath::Cos(AngleRad), FMath::Sin(AngleRad), 0.0f);
		OutRange = S.GetDropletRange(AngleDeg);
		return;
	}

	// Offset of ray i in a row of N rays, centred: (i - (N-1)/2) * spacing.
	auto RowOffset = [](int32 i, int32 N, float Spacing) { return (i - (N - 1) * 0.5f) * Spacing; };

	int32 i = Index;
	if (i < S.FrontRays) // front row, left to right
	{
		OutStart = FVector(S.BodyHalfLength, RowOffset(i, S.FrontRays, S.FrontSpacing), 0.0f);
		OutDir = FVector(1.0f, 0.0f, 0.0f);
		OutRange = S.FrontRange;
		return;
	}
	i -= S.FrontRays;
	if (i < S.SideRays) // left side, front to back
	{
		OutStart = FVector(-RowOffset(i, S.SideRays, S.SideSpacing), -S.BodyHalfWidth, 0.0f);
		OutDir = FVector(0.0f, -1.0f, 0.0f);
		OutRange = S.SideRange;
		return;
	}
	i -= S.SideRays;
	if (i < S.SideRays) // right side, front to back
	{
		OutStart = FVector(-RowOffset(i, S.SideRays, S.SideSpacing), S.BodyHalfWidth, 0.0f);
		OutDir = FVector(0.0f, 1.0f, 0.0f);
		OutRange = S.SideRange;
		return;
	}
	i -= S.SideRays;
	// back row, left to right (as seen from the driver's seat)
	OutStart = FVector(-S.BodyHalfLength, RowOffset(i, S.BackRays, S.BackSpacing), 0.0f);
	OutDir = FVector(-1.0f, 0.0f, 0.0f);
	OutRange = S.BackRange;
}

float URaySensorComponent::GetRayAngle(int32 Index) const
{
	if (Settings.Pattern == ERayPattern::Droplet)
	{
		TArray<float> Angles;
		Settings.GetDropletAngles(Angles);
		return Angles.IsValidIndex(Index) ? Angles[Index] : 0.0f;
	}

	if (Settings.Pattern == ERayPattern::Parallel)
	{
		FVector Start, Dir;
		float Range;
		GetRayLocal(Index, Start, Dir, Range);
		return FMath::RadiansToDegrees(FMath::Atan2(Dir.Y, Dir.X));
	}

	const int32 Num = FMath::Max(1, Settings.NumRays);
	// t in [-1, 1): -1 = straight behind, 0 = straight ahead. ForwardFocus > 1 packs rays towards t = 0.
	const float T = -1.0f + 2.0f * static_cast<float>(Index) / Num;
	return FMath::Sign(T) * FMath::Pow(FMath::Abs(T), Settings.ForwardFocus) * 180.0f;
}

void URaySensorComponent::Scan()
{
	const AActor* Owner = GetOwner();
	UWorld* World = GetWorld();
	if (!Owner || !World)
	{
		return;
	}

	const int32 Num = Settings.GetNumRays();
	Readings.SetNum(Num);

	const FTransform OwnerTransform = Owner->GetActorTransform();
	const FVector Up = OwnerTransform.GetRotation().GetUpVector() * Settings.HeightOffset;
	const FVector MyVelocity = Owner->GetVelocity();

	FCollisionQueryParams Params(SCENE_QUERY_STAT(DrivingRaySensor), false, Owner);

	for (int32 i = 0; i < Num; ++i)
	{
		FVector LocalStart, LocalDir;
		float Range = Settings.Range;
		GetRayLocal(i, LocalStart, LocalDir, Range);
		const FVector Start = OwnerTransform.TransformPositionNoScale(LocalStart) + Up;
		const FVector Dir = OwnerTransform.TransformVectorNoScale(LocalDir);
		const FVector End = Start + Dir * Range;

		FRayReading& R = Readings[i];
		R = FRayReading();

		FHitResult Hit;
		bool bHit = false;
		if (Settings.bDetectCars)
		{
			bHit = World->LineTraceSingleByChannel(Hit, Start, End, ECC_Visibility, Params);
		}
		else
		{
			// Only the static/dynamic world: cars (Vehicle object type) are invisible.
			FCollisionObjectQueryParams WorldOnly;
			WorldOnly.AddObjectTypesToQuery(ECC_WorldStatic);
			WorldOnly.AddObjectTypesToQuery(ECC_WorldDynamic);
			bHit = World->LineTraceSingleByObjectType(Hit, Start, End, WorldOnly, Params);
		}
		const bool bDropped = Settings.DropoutChance > 0.0f && NoiseRng.FRand() < Settings.DropoutChance;

		if (bHit && !bDropped)
		{
			float Distance = Hit.Distance;
			if (Settings.RangeNoise > 0.0f)
			{
				// Box-Muller Gaussian.
				const float U1 = FMath::Max(NoiseRng.FRand(), 1e-6f);
				const float U2 = NoiseRng.FRand();
				Distance += Settings.RangeNoise * FMath::Sqrt(-2.0f * FMath::Loge(U1)) * FMath::Cos(2.0f * PI * U2);
			}
			R.Distance01 = FMath::Clamp(Distance / Range, 0.0f, 1.0f);

			const AActor* HitActor = Hit.GetActor();
			const bool bIsCar = HitActor && HitActor->IsA<ADrivingPawn>();
			R.IsCar = bIsCar ? 1.0f : 0.0f;

			const FVector HitVelocity = HitActor ? HitActor->GetVelocity() : FVector::ZeroVector;
			R.ClosingSpeed = static_cast<float>(FVector::DotProduct(MyVelocity - HitVelocity, Dir));
		}

		if (bDrawDebug)
		{
			const FColor Color = R.Distance01 >= 1.0f ? FColor::Green : (R.IsCar > 0.5f ? FColor::Red : FColor::Yellow);
			DrawDebugLine(World, Start, Start + Dir * Range * R.Distance01, Color, false, DebugLifetime, 0, 2.0f);
		}
	}
}
