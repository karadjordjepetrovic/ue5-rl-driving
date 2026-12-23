#include "Eval/DrivingEvalManager.h"
#include "RL/DrivingInteractor.h"
#include "Vehicle/DrivingPawn.h"
#include "Track/TrackSpline.h"
#include "Traffic/DrivingTrafficComponent.h"
#include "DrivingRL.h"

#include "LearningAgentsManager.h"
#include "LearningAgentsNeuralNetwork.h"
#include "Components/SplineComponent.h"
#include "EngineUtils.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "HAL/FileManager.h"
#include "Kismet/KismetSystemLibrary.h"
#include "Misc/App.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "PhysicsEngine/PhysicsSettings.h"
#include "TimerManager.h"
#include "UObject/ConstructorHelpers.h"

ADrivingEvalManager::ADrivingEvalManager()
{
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.TickInterval = DecisionInterval;

	CarClass = ADrivingPawn::StaticClass();
	AgentManager = CreateDefaultSubobject<ULearningAgentsManager>(TEXT("LearningAgentsManager"));
	Traffic = CreateDefaultSubobject<UDrivingTrafficComponent>(TEXT("Traffic"));

	// Default to the stage A networks (experiments #2); override for other policies.
	static ConstructorHelpers::FObjectFinder<ULearningAgentsNeuralNetwork> EncoderFinder(TEXT("/Game/Learning/DA_DrivingEncoder.DA_DrivingEncoder"));
	static ConstructorHelpers::FObjectFinder<ULearningAgentsNeuralNetwork> PolicyFinder(TEXT("/Game/Learning/DA_DrivingPolicy.DA_DrivingPolicy"));
	static ConstructorHelpers::FObjectFinder<ULearningAgentsNeuralNetwork> DecoderFinder(TEXT("/Game/Learning/DA_DrivingDecoder.DA_DrivingDecoder"));
	EncoderNetwork = EncoderFinder.Object;
	PolicyNetwork = PolicyFinder.Object;
	DecoderNetwork = DecoderFinder.Object;
}

void ADrivingEvalManager::BeginPlay()
{
	Super::BeginPlay();

	if (!bRunOnPlay)
	{
		SetActorTickEnabled(false);
		return;
	}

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
		UE_LOG(LogDrivingRL, Error, TEXT("Eval: no usable ATrackSpline in the level."));
		SetActorTickEnabled(false);
		return;
	}

	if (bFixedTimeStep && FixedTimeStepHz > 1.0f)
	{
		bPrevUseFixedTimeStep = FApp::UseFixedTimeStep();
		PrevFixedDeltaTime = FApp::GetFixedDeltaTime();
		FApp::SetUseFixedTimeStep(true);
		FApp::SetFixedDeltaTime(1.0 / FixedTimeStepHz);
		if (UPhysicsSettings* Physics = UPhysicsSettings::Get())
		{
			PrevMaxPhysicsDeltaTime = Physics->MaxPhysicsDeltaTime;
			Physics->MaxPhysicsDeltaTime = 1.0f / FixedTimeStepHz;
		}
		bChangedTimeStep = true;
	}

	SetActorTickInterval(DecisionInterval);

	// Policy driver: interactor + policy only (no critic, no trainer, no Python).
	if (Driver == EEvalDriver::Policy)
	{
		if (!EncoderNetwork || !PolicyNetwork || !DecoderNetwork)
		{
			UE_LOG(LogDrivingRL, Error, TEXT("Eval: Policy driver needs Encoder/Policy/Decoder network assets."));
			SetActorTickEnabled(false);
			return;
		}

		AgentManager->SetMaxAgentNum(NumCars);
		ULearningAgentsManager* ManagerRef = AgentManager;

		Interactor = NewObject<UDrivingInteractor>(AgentManager, TEXT("EvalInteractor"));
		Interactor->Track = Track;
		Interactor->bUseLookahead = bUseLookahead;
		Interactor->SetLookahead(LookaheadHorizon, LookaheadSpacing);
		Interactor->bUseRaySensor = bUseRaySensor;
		Interactor->bUseLaneSensor = bUseLaneSensor;
		Interactor->bUseEgoState = bUseEgoState;
		Interactor->bUseImu = bUseImu;
		Interactor->bUseRadar = bUseRadar;
		Interactor->bUsePerception = bUsePerception;
		Interactor->bUseTrackObservation = bUseTrackObservation;
		Interactor->Perception = Perception;
		Interactor->LaneSettings = LaneSensor;
		Interactor->RaySettings = RaySensor;
		Interactor->SetupInteractor(ManagerRef);
		ULearningAgentsInteractor* InteractorRef = Interactor;

		// The networks only load if these inputs match training exactly (compare with the training log's input lines).
		UE_LOG(LogDrivingRL, Display, TEXT("Eval '%s' inputs: networks %s | look-ahead %s, track observation (map) %s, lane sensor %s, ego state %s, rays %s (%d), IMU %s, radar %s, perception %s (road rays %s, objects %s)"),
			*RunLabel, EncoderNetwork ? *EncoderNetwork->GetName() : TEXT("none"),
			bUseLookahead ? TEXT("ON") : TEXT("off"), bUseTrackObservation ? TEXT("ON") : TEXT("off"), bUseLaneSensor ? TEXT("ON") : TEXT("off"),
			bUseEgoState ? TEXT("ON") : TEXT("off"), bUseRaySensor ? TEXT("ON") : TEXT("off"), bUseRaySensor ? RaySensor.GetNumRays() : 0,
			bUseImu ? TEXT("ON") : TEXT("off"), bUseRadar ? TEXT("ON") : TEXT("off"), bUsePerception ? TEXT("ON") : TEXT("off"),
			Perception.bRoadRays ? TEXT("on") : TEXT("off"), Perception.bObjects ? TEXT("on") : TEXT("off"));

		Policy = ULearningAgentsPolicy::MakePolicy(
			ManagerRef, InteractorRef, ULearningAgentsPolicy::StaticClass(), TEXT("EvalPolicy"),
			EncoderNetwork, PolicyNetwork, DecoderNetwork,
			false, false, false, PolicySettings, Seed);

		if (!Policy)
		{
			UE_LOG(LogDrivingRL, Error, TEXT("Eval: MakePolicy failed (networks trained with different observations?), see LogLearning."));
			SetActorTickEnabled(false);
			return;
		}
	}

	// Cars evenly spaced on the centre line. They ignore each other, so spacing only spreads them out.
	FActorSpawnParameters Params;
	Params.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;

	const float Length = Track->GetLength();
	FRandomStream StartRng(StartSeed);
	const float GridShift = StartSeed > 0 ? StartRng.FRand() * Length : 0.0f;
	for (int32 i = 0; i < NumCars; ++i)
	{
		FTransform Start = TransformOnCentreLine(GridShift + Length * i / NumCars);
		if (StartSeed > 0)
		{
			const FVector Right = Start.GetRotation().GetRightVector();
			Start.AddToTranslation(Right * (StartRng.FRand() * 2.0f - 1.0f) * StartLateralJitter);
			Start.ConcatenateRotation(FRotator(0.0f, (StartRng.FRand() * 2.0f - 1.0f) * StartYawJitter, 0.0f).Quaternion());
		}
		ADrivingPawn* Car = GetWorld()->SpawnActor<ADrivingPawn>(CarClass, Start, Params);
		if (!Car)
		{
			continue;
		}
		Car->AddTickPrerequisiteActor(this);
		Car->SetCarCollision(bCarCollisions);
		if (bSpreadSpeedLimits)
		{
			const float T = NumCars > 1 ? static_cast<float>(i) / (NumCars - 1) : 0.0f;
			Car->SetSpeedLimit(FMath::Lerp(SpeedLimitMinKmh, SpeedLimitMaxKmh, T) / 0.036f);
		}
		if (URaySensorComponent* Sensor = Car->GetRaySensor())
		{
			Sensor->Settings = RaySensor;
			Sensor->SetNoiseSeed(Seed + i);
			Sensor->DebugLifetime = DecisionInterval;
			Sensor->bDrawDebug = Driver == EEvalDriver::Policy && bUseRaySensor && bDrawRays && Cars.Num() == 0;
		}
		Cars.Add(Car);
		States.AddDefaulted();
		LastRespawnTime.Add(GetWorld()->GetTimeSeconds());
		StartLap(Cars.Num() - 1, false);

		if (Driver == EEvalDriver::Policy)
		{
			AgentManager->AddAgent(Car);
		}
	}

	{
		TArray<ADrivingPawn*> EvalCars;
		for (ADrivingPawn* Car : Cars)
		{
			EvalCars.Add(Car);
		}
		Traffic->SpawnTraffic(Track, CarClass, EvalCars, bCarCollisions, StartSeed + 1000);
	}

	StartTime = GetWorld()->GetTimeSeconds();
	LastProgressLog = StartTime;
	bRunning = true;

	UE_LOG(LogDrivingRL, Display, TEXT("Eval '%s': %s driver, %d cars x %d flying laps, track %.0f m, max eval time %.0f s sim, off-track %.0f cm, cross-track gain %.3f, start seed %d, look-ahead %s %d samples to %.0f m, memory %s"),
		*RunLabel, Driver == EEvalDriver::Policy ? TEXT("POLICY") : TEXT("BASELINE"),
		Cars.Num(), LapsPerCar, Length / 100.0f, MaxEvalTimeSeconds, OffTrackDistance, BaselineController.CrossTrackGain, StartSeed,
		bUseLookahead ? TEXT("on") : TEXT("off"), Interactor ? Interactor->LookaheadDistances.Num() : 0, bUseLookahead ? LookaheadHorizon / 100.0f : 0.0f,
		PolicySettings.MemoryCell == ELearningAgentsMemoryCell::NoMemoryCell ? TEXT("OFF") : TEXT("on"));
	UE_LOG(LogDrivingRL, Display, TEXT("Eval '%s': lane sensor %s, ego state %s, rays %s (%s, %d rays), car collisions %s, traffic %d, speed limits %s"),
		*RunLabel, bUseLaneSensor ? TEXT("ON (replaces track samples)") : TEXT("off"), bUseEgoState ? TEXT("ON") : TEXT("off"), bUseRaySensor ? TEXT("ON") : TEXT("off"), RaySensor.Pattern == ERayPattern::Ring ? TEXT("ring") : (RaySensor.Pattern == ERayPattern::Parallel ? TEXT("parallel") : TEXT("droplet")), bUseRaySensor ? RaySensor.GetNumRays() : 0,
		bCarCollisions ? TEXT("ON") : TEXT("off"), Traffic->GetTrafficCars().Num(),
		bSpreadSpeedLimits ? *FString::Printf(TEXT("%.0f-%.0f km/h"), SpeedLimitMinKmh, SpeedLimitMaxKmh) : TEXT("off"));

	if (bViewFirstCar && Cars.Num() > 0)
	{
		FTimerHandle Handle;
		GetWorldTimerManager().SetTimer(Handle, this, &ADrivingEvalManager::ViewFirstCar, 0.5f, false);
	}
}

void ADrivingEvalManager::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);

	if (!bRunning)
	{
		return;
	}

	const double Now = GetWorld()->GetTimeSeconds();
	const float Length = Track->GetLength();

	// 1. Decide and act.
	if (Driver == EEvalDriver::Policy)
	{
		Policy->RunInference(0.0f); // mean action, deterministic
	}
	else
	{
		for (ADrivingPawn* Car : Cars)
		{
			if (Car)
			{
				const FDriveCommand Cmd = PurePursuit::Compute(*Car, *Track, BaselineController);
				Car->ApplyControls(Cmd.Steer, Cmd.ThrottleBrake);
			}
		}
	}

	// 2. Measure.
	// Track positions of every car (eval + traffic) for overtake counting.
	TArray<FTrackedCar> AllCars;
	for (const ADrivingPawn* Car : Cars)
	{
		if (Car)
		{
			AllCars.Add({ Car, Track->GetClosestDistance(Car->GetActorLocation()) });
		}
	}
	for (const ADrivingPawn* Car : Traffic->GetTrafficCars())
	{
		if (Car)
		{
			AllCars.Add({ Car, Track->GetClosestDistance(Car->GetActorLocation()) });
		}
	}

	bool bAllDone = true;
	for (int32 i = 0; i < Cars.Num(); ++i)
	{
		ADrivingPawn* Car = Cars[i];
		FCarState& S = States[i];
		if (!Car)
		{
			continue;
		}

		const FVector Location = Car->GetActorLocation();
		const float Deviation = Track->GetDistanceFromTrack(Location);
		const bool bFlipped = FVector::DotProduct(Car->GetActorUpVector(), FVector::UpVector) < 0.0f;

		if (bFlipped || Deviation > OffTrackDistance || Track->IsBelowTrack(Location))
		{
			{
				const float D = Track->GetClosestDistance(Location);
				const FVector Closest = Track->GetLocationAtDistance(D);
				FOffTrackEvent& E = OffTrackEvents.AddDefaulted_GetRef();
				E.Time = Now - StartTime;
				E.Car = i;
				E.TrackPos = D / 100.0f;
				E.Dev3D = Deviation;
				E.Dev2D = static_cast<float>(FVector::Dist2D(Location, Closest));
				E.DevZ = static_cast<float>(Location.Z - Closest.Z);
				E.SpeedKmh = Car->GetForwardSpeed() * 0.036f;
				E.bFlip = bFlipped;
				E.SinceRespawn = static_cast<float>(Now - LastRespawnTime[i]);
				LastRespawnTime[i] = Now;
				if (OffTrackEvents.Num() <= 20)
				{
					UE_LOG(LogDrivingRL, Warning, TEXT("Eval off-track: car %d at %.0f m, dev %.0f cm (horizontal %.0f, vertical %.0f), %.0f km/h, %.1f s after respawn%s"),
						i, E.TrackPos, E.Dev3D, E.Dev2D, E.DevZ, E.SpeedKmh, E.SinceRespawn, bFlipped ? TEXT(", FLIPPED") : TEXT(""));
				}
			}
			bFlipped ? ++S.Flips : ++S.OffTracks;
			// Respawn on the centre line where it left; the interrupted lap is discarded.
			Car->ResetToTransform(ClearRespawnTransform(Track->GetClosestDistance(Location), Car));
			S.Overtakes.Reset();
			StartLap(i, false);
		}
		else
		{
			const float Distance = Track->GetClosestDistance(Location);
			const float Delta = Track->SignedDelta(S.LastDistance, Distance);
			S.Progress += Delta;
			S.TotalDistance += FMath::Max(0.0f, Delta);
			S.CleanOvertakes += S.Overtakes.Update(*Car, Distance, Now, AllCars, *Track, S.DirtyOvertakes);
			S.LastDistance = Distance;

			S.DevSum += Deviation;
			S.DevMax = FMath::Max(S.DevMax, Deviation);
			S.SpeedSum += Car->GetForwardSpeed();
			S.SteerChangeSum += FMath::Abs(Car->GetLastSteer() - S.LastSteer);
			S.LastSteer = Car->GetLastSteer();
			++S.Samples;

			if (S.Progress >= Length)
			{
				FLapRecord& Lap = Laps.AddDefaulted_GetRef();
				Lap.Car = i;
				Lap.Lap = ++S.LapsCompleted;
				Lap.Time = static_cast<float>(Now - S.LapStart);
				Lap.bFlying = S.bFlyingLap;
				Lap.MeanDev = S.DevSum / FMath::Max(1, S.Samples);
				Lap.MaxDev = S.DevMax;
				Lap.MeanSpeedKmh = (S.SpeedSum / FMath::Max(1, S.Samples)) * 0.036f;
				Lap.SteerChange = S.SteerChangeSum / FMath::Max(1, S.Samples);

				if (Lap.bFlying)
				{
					++S.FlyingLaps;
				}
				StartLap(i, true);
			}
		}

		bAllDone &= (S.FlyingLaps >= LapsPerCar);
	}

	// Contacts are counted by the cars themselves; reset the per-step state. Respawn stuck/crashed traffic.
	for (ADrivingPawn* Car : Cars)
	{
		if (Car)
		{
			Car->ClearCarContact();
		}
	}
	Traffic->UpdateTraffic(DecisionInterval);

	// Progress every 60 s of sim time.
	if (Now - LastProgressLog >= 60.0)
	{
		LastProgressLog = Now;
		int32 Flying = 0, Done = 0, OffTracks = 0, Flips = 0;
		for (const FCarState& S : States)
		{
			Flying += S.FlyingLaps;
			Done += S.FlyingLaps >= LapsPerCar ? 1 : 0;
			OffTracks += S.OffTracks;
			Flips += S.Flips;
		}
		UE_LOG(LogDrivingRL, Display, TEXT("Eval '%s' progress: %.0f s sim, %d/%d cars done, %d flying laps, %d off-tracks, %d flips"),
			*RunLabel, Now - StartTime, Done, Cars.Num(), Flying, OffTracks, Flips);
	}

	if (bAllDone)
	{
		Finish(TEXT("all laps done"));
	}
	else if (Now - StartTime > MaxEvalTimeSeconds)
	{
		Finish(TEXT("time limit"));
	}
}

FTransform ADrivingEvalManager::ClearRespawnTransform(float Distance, const AActor* Ignore) const
{
	// With collisions on, don't drop the car onto another one: step back along the track until clear.
	for (int32 Step = 0; Step < 8; ++Step)
	{
		const FTransform T = TransformOnCentreLine(Distance - Step * 1500.0f);
		bool bClear = Traffic->IsClear(T.GetLocation(), 1000.0f, Ignore);
		for (const ADrivingPawn* Other : Cars)
		{
			bClear &= !(Other && Other != Ignore && FVector::Dist(Other->GetActorLocation(), T.GetLocation()) < 1000.0f);
		}
		if (bClear)
		{
			return T;
		}
	}
	return TransformOnCentreLine(Distance);
}

FTransform ADrivingEvalManager::TransformOnCentreLine(float Distance) const
{
	const USplineComponent* Spline = Track->GetSpline();
	const float D = Track->WrapDistance(Distance);
	const FVector Location = Spline->GetLocationAtDistanceAlongSpline(D, ESplineCoordinateSpace::World) + FVector(0.0f, 0.0f, 50.0f);
	const float Yaw = Spline->GetRotationAtDistanceAlongSpline(D, ESplineCoordinateSpace::World).Yaw;
	return FTransform(FRotator(0.0f, Yaw, 0.0f), Location);
}

void ADrivingEvalManager::StartLap(int32 Index, bool bFlying)
{
	FCarState& S = States[Index];
	const ADrivingPawn* Car = Cars[Index];

	S.LastDistance = Track->GetClosestDistance(Car->GetActorLocation());
	S.Progress = 0.0f;
	S.LapStart = GetWorld()->GetTimeSeconds();
	S.DevSum = 0.0;
	S.DevMax = 0.0f;
	S.SpeedSum = 0.0;
	S.SteerChangeSum = 0.0;
	S.Samples = 0;
	S.LastSteer = Car->GetLastSteer();
	S.bFlyingLap = bFlying;
}

void ADrivingEvalManager::Finish(const TCHAR* Reason)
{
	bRunning = false;

	const FString Dir = FPaths::ProjectSavedDir() / TEXT("Eval");
	IFileManager::Get().MakeDirectory(*Dir, true);
	const FString Stamp = FDateTime::Now().ToString(TEXT("%Y%m%d_%H%M%S"));
	const FString DriverName = Driver == EEvalDriver::Policy ? TEXT("policy") : TEXT("baseline");

	// Per-lap CSV.
	FString Csv = TEXT("run,driver,car,lap,flying,lap_time_s,mean_dev_cm,max_dev_cm,mean_speed_kmh,steer_change\n");
	for (const FLapRecord& L : Laps)
	{
		Csv += FString::Printf(TEXT("%s,%s,%d,%d,%d,%.3f,%.1f,%.1f,%.1f,%.4f\n"),
			*RunLabel, *DriverName, L.Car, L.Lap, L.bFlying ? 1 : 0, L.Time, L.MeanDev, L.MaxDev, L.MeanSpeedKmh, L.SteerChange);
	}
	const FString LapFile = Dir / FString::Printf(TEXT("%s_%s.csv"), *RunLabel, *Stamp);
	FFileHelper::SaveStringToFile(Csv, *LapFile);

	// Off-track events + where they happen (20 m buckets along the track).
	if (OffTrackEvents.Num() > 0)
	{
		FString Ev = TEXT("time_s,car,track_pos_m,dev3d_cm,dev2d_cm,devz_cm,speed_kmh,flip,since_respawn_s\n");
		TMap<int32, int32> Buckets;
		double SumZ = 0.0, SumSince = 0.0;
		for (const FOffTrackEvent& E : OffTrackEvents)
		{
			Ev += FString::Printf(TEXT("%.1f,%d,%.1f,%.0f,%.0f,%.0f,%.1f,%d,%.1f\n"),
				E.Time, E.Car, E.TrackPos, E.Dev3D, E.Dev2D, E.DevZ, E.SpeedKmh, E.bFlip ? 1 : 0, E.SinceRespawn);
			Buckets.FindOrAdd(FMath::FloorToInt(E.TrackPos / 20.0f) * 20)++;
			SumZ += FMath::Abs(E.DevZ);
			SumSince += E.SinceRespawn;
		}
		FFileHelper::SaveStringToFile(Ev, *(Dir / FString::Printf(TEXT("%s_%s_offtracks.csv"), *RunLabel, *Stamp)));

		Buckets.ValueSort([](int32 A, int32 B) { return A > B; });
		FString Top;
		int32 Shown = 0;
		for (const TPair<int32, int32>& B : Buckets)
		{
			Top += FString::Printf(TEXT("%s%d-%d m: %d"), Shown ? TEXT(", ") : TEXT(""), B.Key, B.Key + 20, B.Value);
			if (++Shown == 5)
			{
				break;
			}
		}
		UE_LOG(LogDrivingRL, Display, TEXT("Eval '%s' off-track hotspots (top 5 of %d events): %s | mean |vertical dev| %.0f cm | mean time since respawn %.1f s"),
			*RunLabel, OffTrackEvents.Num(), *Top, SumZ / OffTrackEvents.Num(), SumSince / OffTrackEvents.Num());
	}

	// Summary over flying laps.
	TArray<float> Times;
	double DevSum = 0.0, SteerSum = 0.0, SpeedSum = 0.0;
	float DevMax = 0.0f;
	for (const FLapRecord& L : Laps)
	{
		if (L.bFlying)
		{
			Times.Add(L.Time);
			DevSum += L.MeanDev;
			DevMax = FMath::Max(DevMax, L.MaxDev);
			SteerSum += L.SteerChange;
			SpeedSum += L.MeanSpeedKmh;
		}
	}
	int32 OffTracks = 0, Flips = 0, Collisions = 0, AtFault = 0, CleanOvertakes = 0, DirtyOvertakes = 0;
	double TotalKm = 0.0;
	for (int32 i = 0; i < States.Num(); ++i)
	{
		OffTracks += States[i].OffTracks;
		Flips += States[i].Flips;
		TotalKm += States[i].TotalDistance / 100000.0;
		CleanOvertakes += States[i].CleanOvertakes;
		DirtyOvertakes += States[i].DirtyOvertakes;
		if (Cars.IsValidIndex(i) && Cars[i])
		{
			Collisions += Cars[i]->GetNumCollisions();
			AtFault += Cars[i]->GetNumAtFaultCollisions();
		}
	}
	const float CollisionsPerKm = TotalKm > 0.0 ? static_cast<float>(Collisions / TotalKm) : 0.0f;
	const int32 NumTraffic = Traffic->GetTrafficCars().Num();

	const int32 N = Times.Num();
	float Best = 0.0f, Mean = 0.0f, Std = 0.0f;
	if (N > 0)
	{
		Times.Sort();
		Best = Times[0];
		for (float T : Times) { Mean += T; }
		Mean /= N;
		for (float T : Times) { Std += FMath::Square(T - Mean); }
		Std = FMath::Sqrt(Std / N);
	}
	const float SimMinutes = static_cast<float>(GetWorld()->GetTimeSeconds() - StartTime) / 60.0f;

	UE_LOG(LogDrivingRL, Display,
		TEXT("Eval '%s' (%s) finished: %s. Flying laps %d | best %.2f s | mean %.2f s | std %.2f s | mean dev %.0f cm | max dev %.0f cm | mean speed %.1f km/h | steer change %.3f | off-tracks %d | flips %d | %.1f sim min | %s"),
		*RunLabel, *DriverName, Reason, N, Best, Mean, Std,
		N ? DevSum / N : 0.0, DevMax, N ? SpeedSum / N : 0.0, N ? SteerSum / N : 0.0, OffTracks, Flips, SimMinutes, *LapFile);
	UE_LOG(LogDrivingRL, Display, TEXT("Eval '%s' collisions: traffic %d | collisions %d (%d at fault) | %.1f km driven | %.2f collisions/km | overtakes %d clean, %d dirty"),
		*RunLabel, NumTraffic, Collisions, AtFault, TotalKm, CollisionsPerKm, CleanOvertakes, DirtyOvertakes);

	// One row per run, for comparing runs.
	const FString SummaryFile = Dir / TEXT("summary.csv");
	const FString Header = TEXT("time,run,driver,cars,flying_laps,best_s,mean_s,std_s,mean_dev_cm,max_dev_cm,mean_speed_kmh,steer_change,off_tracks,flips,sim_min,traffic,collisions,at_fault,collisions_per_km,clean_overtakes,dirty_overtakes");
	FString Row;
	if (!FPaths::FileExists(SummaryFile))
	{
		Row += Header + TEXT("\n");
	}
	else
	{
		// Older files lack the collision columns: upgrade the header line once (old rows just have fewer columns).
		FString Existing;
		if (FFileHelper::LoadFileToString(Existing, *SummaryFile) && !Existing.StartsWith(Header))
		{
			int32 LineEnd = INDEX_NONE;
			if (Existing.FindChar(TEXT('\n'), LineEnd))
			{
				Existing = Header + Existing.Mid(LineEnd);
				FFileHelper::SaveStringToFile(Existing, *SummaryFile);
			}
		}
	}
	Row += FString::Printf(TEXT("%s,%s,%s,%d,%d,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f,%.4f,%d,%d,%.1f,%d,%d,%d,%.3f,%d,%d\n"),
		*Stamp, *RunLabel, *DriverName, Cars.Num(), N, Best, Mean, Std,
		N ? DevSum / N : 0.0, DevMax, N ? SpeedSum / N : 0.0, N ? SteerSum / N : 0.0, OffTracks, Flips, SimMinutes,
		NumTraffic, Collisions, AtFault, CollisionsPerKm, CleanOvertakes, DirtyOvertakes);
	FFileHelper::SaveStringToFile(Row, *SummaryFile, FFileHelper::EEncodingOptions::AutoDetect, &IFileManager::Get(), FILEWRITE_Append);

	if (bQuitWhenDone)
	{
		UKismetSystemLibrary::QuitGame(GetWorld(), GetWorld()->GetFirstPlayerController(), EQuitPreference::Quit, false);
	}
}

void ADrivingEvalManager::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	if (bRunning)
	{
		Finish(TEXT("stopped by user"));
	}

	if (bChangedTimeStep)
	{
		FApp::SetUseFixedTimeStep(bPrevUseFixedTimeStep);
		FApp::SetFixedDeltaTime(PrevFixedDeltaTime);
		if (UPhysicsSettings* Physics = UPhysicsSettings::Get())
		{
			Physics->MaxPhysicsDeltaTime = PrevMaxPhysicsDeltaTime;
		}
		bChangedTimeStep = false;
	}

	Super::EndPlay(EndPlayReason);
}

void ADrivingEvalManager::ViewFirstCar()
{
	if (APlayerController* PC = GetWorld()->GetFirstPlayerController())
	{
		if (Cars.Num() > 0 && Cars[0])
		{
			PC->SetViewTargetWithBlend(Cars[0]);
		}
	}
}
