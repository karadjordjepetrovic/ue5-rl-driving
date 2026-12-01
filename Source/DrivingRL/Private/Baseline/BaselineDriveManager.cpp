#include "Baseline/BaselineDriveManager.h"
#include "Vehicle/DrivingPawn.h"
#include "Track/TrackSpline.h"
#include "DrivingRL.h"

#include "DrawDebugHelpers.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "GameFramework/PlayerController.h"
#include "TimerManager.h"

ABaselineDriveManager::ABaselineDriveManager()
{
	PrimaryActorTick.bCanEverTick = true;
	CarClass = ADrivingPawn::StaticClass();
}

void ABaselineDriveManager::BeginPlay()
{
	Super::BeginPlay();

	if (!Track)
	{
		for (TActorIterator<ATrackSpline> It(GetWorld()); It; ++It)
		{
			Track = *It;
			break;
		}
	}
	if (!Track || Track->GetLength() < 1000.0f)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("BaselineDriveManager: no ATrackSpline in the level, or its spline is not edited yet."));
		SetActorTickEnabled(false);
		return;
	}

	Rng.Initialize(Seed);
	SetActorTickInterval(DecisionInterval);

	FActorSpawnParameters Params;
	Params.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;

	for (int32 i = 0; i < NumCars; ++i)
	{
		FTransform SpawnTransform;
		FindSpawnTransform(SpawnTransform);

		ADrivingPawn* Car = GetWorld()->SpawnActor<ADrivingPawn>(CarClass, SpawnTransform, Params);
		if (!Car)
		{
			UE_LOG(LogDrivingRL, Error, TEXT("BaselineDriveManager: failed to spawn car %d"), i);
			continue;
		}
		Car->AddTickPrerequisiteActor(this); // controls are ready before the car simulates
		Cars.Add(Car);
		Stats.AddDefaulted();
		StartLap(Cars.Num() - 1);
	}

	UE_LOG(LogDrivingRL, Display, TEXT("BaselineDriveManager: %d cars on a %.0f m track"), Cars.Num(), Track->GetLength() / 100.0f);

	if (bViewFirstCar && Cars.Num() > 0)
	{
		// Delay so the game mode's own pawn possession doesn't override the view target.
		FTimerHandle Handle;
		GetWorldTimerManager().SetTimer(Handle, this, &ABaselineDriveManager::ViewFirstCar, 0.5f, false);
	}
}

void ABaselineDriveManager::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	if (LapTimes.Num() > 0)
	{
		float Best = TNumericLimits<float>::Max();
		float Sum = 0.0f;
		for (float T : LapTimes)
		{
			Best = FMath::Min(Best, T);
			Sum += T;
		}
		int32 OffTracks = 0;
		for (const FCarStats& S : Stats)
		{
			OffTracks += S.OffTracks;
		}
		UE_LOG(LogDrivingRL, Display, TEXT("Baseline summary: %d laps, best %.2f s, mean %.2f s, %d off-tracks"),
			LapTimes.Num(), Best, Sum / LapTimes.Num(), OffTracks);
	}

	Super::EndPlay(EndPlayReason);
}

void ABaselineDriveManager::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);

	const double Now = GetWorld()->GetTimeSeconds();
	const float TrackLength = Track->GetLength();

	for (int32 i = 0; i < Cars.Num(); ++i)
	{
		ADrivingPawn* Car = Cars[i];
		if (!Car)
		{
			continue;
		}
		FCarStats& S = Stats[i];
		const FVector Location = Car->GetActorLocation();

		// Off track: same rule as the RL completion.
		const float Deviation = Track->GetDistanceFromTrack(Location);
		if (Deviation > OffTrackDistance)
		{
			++S.OffTracks;
			UE_LOG(LogDrivingRL, Warning, TEXT("Car %d off track (%.0f cm), resetting"), i, Deviation);
			ResetCar(i);
			continue;
		}

		// Progress along the loop.
		const float Distance = Track->GetClosestDistance(Location);
		S.Progress += Track->SignedDelta(S.LastDistance, Distance);
		S.LastDistance = Distance;

		S.DeviationSum += Deviation;
		++S.DeviationSamples;
		S.DeviationMax = FMath::Max(S.DeviationMax, Deviation);

		if (S.Progress >= TrackLength)
		{
			const float LapTime = static_cast<float>(Now - S.LapStartTime);
			++S.Laps;
			LapTimes.Add(LapTime);
			UE_LOG(LogDrivingRL, Display, TEXT("Car %d lap %d: %.2f s, mean dev %.0f cm, max dev %.0f cm"),
				i, S.Laps, LapTime, S.DeviationSum / FMath::Max(1, S.DeviationSamples), S.DeviationMax);
			StartLap(i);
		}

		// Drive.
		const FDriveCommand Cmd = PurePursuit::Compute(*Car, *Track, Controller);
		Car->ApplyControls(Cmd.Steer, Cmd.ThrottleBrake);

		if (bDrawDebug && i == 0)
		{
			DrawDebugSphere(GetWorld(), Cmd.TargetPoint, 40.0f, 8, FColor::Green, false, DecisionInterval);
			DrawDebugLine(GetWorld(), Location, Cmd.TargetPoint, FColor::Green, false, DecisionInterval);
		}
	}
}

bool ABaselineDriveManager::FindSpawnTransform(FTransform& OutTransform) const
{
	constexpr int32 MaxAttempts = 64;
	for (int32 Attempt = 0; Attempt < MaxAttempts; ++Attempt)
	{
		OutTransform = Track->SampleSpawnTransform(Rng);

		bool bClear = true;
		for (const ADrivingPawn* Other : Cars)
		{
			if (Other && FVector::Dist(Other->GetActorLocation(), OutTransform.GetLocation()) < MinSpawnSeparation)
			{
				bClear = false;
				break;
			}
		}
		if (bClear)
		{
			return true;
		}
	}
	UE_LOG(LogDrivingRL, Warning, TEXT("No clear spawn point after %d attempts; spawning anyway"), MaxAttempts);
	return false;
}

void ABaselineDriveManager::ResetCar(int32 Index)
{
	FTransform SpawnTransform;
	FindSpawnTransform(SpawnTransform);
	Cars[Index]->ResetToTransform(SpawnTransform);
	StartLap(Index);
}

void ABaselineDriveManager::StartLap(int32 Index)
{
	FCarStats& S = Stats[Index];
	const int32 Laps = S.Laps;
	const int32 OffTracks = S.OffTracks;

	S = FCarStats();
	S.Laps = Laps;
	S.OffTracks = OffTracks;
	S.LastDistance = Track->GetClosestDistance(Cars[Index]->GetActorLocation());
	S.LapStartTime = GetWorld()->GetTimeSeconds();
}

void ABaselineDriveManager::ViewFirstCar()
{
	if (APlayerController* PC = GetWorld()->GetFirstPlayerController())
	{
		if (Cars.Num() > 0 && Cars[0])
		{
			PC->SetViewTargetWithBlend(Cars[0]);
		}
	}
}
