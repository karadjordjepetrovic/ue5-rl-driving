#include "Traffic/DrivingTrafficComponent.h"
#include "Vehicle/DrivingPawn.h"
#include "Track/TrackSpline.h"
#include "DrivingRL.h"

#include "Engine/World.h"

UDrivingTrafficComponent::UDrivingTrafficComponent()
{
	PrimaryComponentTick.bCanEverTick = false;
}

FPurePursuitSettings UDrivingTrafficComponent::MakeController()
{
	FPurePursuitSettings S = Controller;
	const float Fraction = Rng.FRandRange(FMath::Min(SpeedFractionMin, SpeedFractionMax), FMath::Max(SpeedFractionMin, SpeedFractionMax));
	S.MaxSpeed *= Fraction;
	S.MinSpeed = FMath::Min(S.MinSpeed * Fraction, S.MaxSpeed);
	return S;
}

bool UDrivingTrafficComponent::IsClear(const FVector& Location, float Clearance, const AActor* Ignore) const
{
	for (const ADrivingPawn* Car : TrafficCars)
	{
		if (Car && Car != Ignore && FVector::Dist(Car->GetActorLocation(), Location) < Clearance)
		{
			return false;
		}
	}
	for (const TWeakObjectPtr<ADrivingPawn>& Weak : Avoid)
	{
		const ADrivingPawn* Car = Weak.Get();
		if (Car && Car != Ignore && FVector::Dist(Car->GetActorLocation(), Location) < Clearance)
		{
			return false;
		}
	}
	return true;
}

FTransform UDrivingTrafficComponent::FindClearTransform(const AActor* Ignore) const
{
	FTransform Result;
	constexpr int32 MaxAttempts = 64;
	for (int32 Attempt = 0; Attempt < MaxAttempts; ++Attempt)
	{
		const float D = Rng.FRand() * Track->GetLength();
		const FVector Dir = Track->GetDirectionAtDistance(D);
		const FVector Location = Track->GetLocationAtDistance(D) + FVector(0.0f, 0.0f, 50.0f);
		Result = FTransform(FRotator(0.0f, Dir.Rotation().Yaw, 0.0f), Location);
		if (IsClear(Location, SpawnClearance, Ignore))
		{
			break;
		}
	}
	return Result;
}

void UDrivingTrafficComponent::SpawnTraffic(ATrackSpline* InTrack, TSubclassOf<ADrivingPawn> CarClass, const TArray<ADrivingPawn*>& AvoidCars, bool bCarCollision, int32 Seed)
{
	Track = InTrack;
	Rng.Initialize(Seed);
	Avoid.Reset();
	for (ADrivingPawn* Car : AvoidCars)
	{
		Avoid.Add(Car);
	}

	if (!Track || NumTrafficCars <= 0 || !GetWorld())
	{
		return;
	}

	FActorSpawnParameters Params;
	Params.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;

	for (int32 i = 0; i < NumTrafficCars; ++i)
	{
		ADrivingPawn* Car = GetWorld()->SpawnActor<ADrivingPawn>(CarClass, FindClearTransform(nullptr), Params);
		if (!Car)
		{
			continue;
		}
		Car->SetCarCollision(bCarCollision);
		Car->SetAutopilot(Track, MakeController());
		TrafficCars.Add(Car);
		StuckTimers.Add(0.0f);
	}

	UE_LOG(LogDrivingRL, Display, TEXT("Traffic: %d cars at %.0f-%.0f%% of %.0f km/h"),
		TrafficCars.Num(), SpeedFractionMin * 100.0f, SpeedFractionMax * 100.0f, Controller.MaxSpeed * 0.036f);
}

void UDrivingTrafficComponent::UpdateTraffic(float DeltaSeconds)
{
	if (!Track)
	{
		return;
	}

	for (int32 i = 0; i < TrafficCars.Num(); ++i)
	{
		ADrivingPawn* Car = TrafficCars[i];
		if (!Car)
		{
			continue;
		}

		StuckTimers[i] = FMath::Abs(Car->GetForwardSpeed()) < StuckSpeed ? StuckTimers[i] + DeltaSeconds : 0.0f;

		const bool bFlipped = FVector::DotProduct(Car->GetActorUpVector(), FVector::UpVector) < 0.0f;
		const bool bOffTrack = Track->GetDistanceFromTrack(Car->GetActorLocation()) > OffTrackDistance || Track->IsBelowTrack(Car->GetActorLocation());
		if (bFlipped || bOffTrack || StuckTimers[i] > StuckTime)
		{
			Car->ResetToTransform(FindClearTransform(Car));
			if (bNewSpeedOnRespawn)
			{
				Car->SetAutopilot(Track, MakeController());
			}
			StuckTimers[i] = 0.0f;
			++NumRespawns;
		}
	}
}
