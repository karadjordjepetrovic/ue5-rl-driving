#include "RL/DrivingTrainingManager.h"
#include "RL/DrivingInteractor.h"
#include "RL/DrivingTrainingEnv.h"
#include "Vehicle/DrivingPawn.h"
#include "Track/TrackSpline.h"
#include "Traffic/DrivingTrafficComponent.h"
#include "RL/DrivingRecordController.h"
#include "DrivingRL.h"

#include "LearningAgentsManager.h"
#include "LearningAgentsNeuralNetwork.h"
#include "LearningAgentsRecording.h"
#include "EngineUtils.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "TimerManager.h"
#include "HAL/PlatformTime.h"
#if WITH_EDITOR
#include "Misc/PackageName.h"
#include "UObject/Package.h"
#include "UObject/SavePackage.h"
#endif

ADrivingTrainingManager::ADrivingTrainingManager()
{
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.TickInterval = DecisionInterval;

	CarClass = ADrivingPawn::StaticClass();

	AgentManager = CreateDefaultSubobject<ULearningAgentsManager>(TEXT("LearningAgentsManager"));
	Traffic = CreateDefaultSubobject<UDrivingTrafficComponent>(TEXT("Traffic"));
	TeacherManager = CreateDefaultSubobject<ULearningAgentsManager>(TEXT("TeacherManager"));

	// Imitation learning defaults: TTR3-style teacher (60 m look-ahead + 36-ray ring, no memory).
	Teacher.PolicySettings.MemoryCell = ELearningAgentsMemoryCell::NoMemoryCell;
	CloneProcessSettings.TrainerFileName = TEXT("learning_core.train_behavior_cloning");
	CloneProcessSettings.TaskName = TEXT("DrivingClone");
	// Our policies have no memory, so train on single steps (Window 1) with big batches.
	// The default Window of 64 replays 64 steps per sample for the memory cell and runs ~1 s per iteration.
	ImitationTrainingSettings.Hyperparameters.Window = 1;
	ImitationTrainingSettings.Hyperparameters.BatchSize = 1024;
	ImitationTrainingSettings.Hyperparameters.NumberOfIterations = 10000;
	ImitationSettings.TrainerCommunicationTimeout = 60.0f;

	// 5.8 defaults the trainer script to behavior cloning; PPO needs its own module.
	TrainerProcessSettings.TrainerFileName = TEXT("learning_core.train_ppo");
	TrainerProcessSettings.TaskName = TEXT("Driving");

	// Default is 10 s; the first PyTorch/CUDA start-up on Windows often takes longer.
	SharedMemorySettings.Timeout = 60.0f;
}

void ADrivingTrainingManager::BeginPlay()
{
	Super::BeginPlay();

	if (Mode == EDrivingMode::Disabled)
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
		UE_LOG(LogDrivingRL, Error, TEXT("DrivingTrainingManager: no usable ATrackSpline in the level."));
		SetActorTickEnabled(false);
		return;
	}

	SetActorTickInterval(DecisionInterval);
	SpawnRng.Initialize(Seed);

	// 1. Manager capacity must be set before any agent is added.
	AgentManager->SetMaxAgentNum(NumAgents);
	ULearningAgentsManager* ManagerRef = AgentManager;

	// 2. Interactor: configure first, then set up (setup builds the observation schema).
	Interactor = NewObject<UDrivingInteractor>(AgentManager, TEXT("DrivingInteractor"));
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
	if (bUseImu || bUseRadar || bUsePerception)
	{
		UE_LOG(LogDrivingRL, Display, TEXT("DrivingTrainingManager: Phase 6D inputs -- map (track samples) %s, IMU %s, radar %s (range %.0f m, +-%.0f deg), perception %s (road rays %s, objects %s, %s, truth noise %s)"),
			(bUseTrackObservation && !bUseLaneSensor) ? TEXT("ON") : TEXT("OFF"), bUseImu ? TEXT("ON") : TEXT("off"), bUseRadar ? TEXT("ON") : TEXT("off"), Interactor->RadarRange / 100.0f, Interactor->RadarHalfAngle,
			bUsePerception ? TEXT("ON") : TEXT("off"), Perception.bRoadRays ? TEXT("on") : TEXT("off"), Perception.bObjects ? TEXT("on") : TEXT("off"), Perception.Source == EDrivingPerceptionSource::Live ? TEXT("live") : TEXT("truth"),
			Perception.bTruthNoise ? TEXT("on") : TEXT("off"));
	}

	// 3. Policy (encoder + policy + decoder) and critic.
	// Inference always loads the saved weights; only training may start from scratch.
	const bool bReinit = (Mode == EDrivingMode::Train || Mode == EDrivingMode::Clone) && bReinitializeNetworks;
	const bool bDAggerRecord = Mode == EDrivingMode::Record && bDAgger;
	if (bDAggerRecord && RecordDriver != EDrivingRecordDriver::Teacher)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("DrivingTrainingManager: DAgger needs Record Driver = Teacher (the teacher labels the student's driving)."));
		SetActorTickEnabled(false);
		return;
	}
	if ((Mode == EDrivingMode::Infer || bDAggerRecord) && (!EncoderNetwork || !PolicyNetwork || !DecoderNetwork))
	{
		UE_LOG(LogDrivingRL, Error, TEXT("DrivingTrainingManager: Infer mode and DAgger recording need the trained Encoder/Policy/Decoder network assets (the student)."));
		SetActorTickEnabled(false);
		return;
	}
	if ((Mode == EDrivingMode::Record || Mode == EDrivingMode::Clone) && !Recording)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("DrivingTrainingManager: %s mode needs a Recording asset (Misc > Data Asset > LearningAgentsRecording)."),
			Mode == EDrivingMode::Record ? TEXT("Record") : TEXT("Clone"));
		SetActorTickEnabled(false);
		return;
	}

	if (Mode != EDrivingMode::Record || bDAggerRecord)
	{
		Policy = ULearningAgentsPolicy::MakePolicy(
			ManagerRef, InteractorRef, ULearningAgentsPolicy::StaticClass(), TEXT("DrivingPolicy"),
			EncoderNetwork, PolicyNetwork, DecoderNetwork,
			bReinit, bReinit, bReinit,
			PolicySettings, Seed);

		if (!Policy)
		{
			UE_LOG(LogDrivingRL, Error, TEXT("DrivingTrainingManager: MakePolicy failed, see LogLearning."));
			SetActorTickEnabled(false);
			return;
		}
	}

	// Clone: behaviour cloning from the recording; no cars, no rewards.
	if (Mode == EDrivingMode::Clone)
	{
		const FLearningAgentsCommunicator Communicator =
			ULearningAgentsCommunicatorLibrary::MakeSharedMemoryTrainingProcess(CloneProcessSettings, SharedMemorySettings);
		ULearningAgentsPolicy* PolicyRef = Policy;
		ImitationTrainer = ULearningAgentsImitationTrainer::MakeImitationTrainer(
			ManagerRef, InteractorRef, PolicyRef, Communicator, ULearningAgentsImitationTrainer::StaticClass(), TEXT("DrivingImitationTrainer"));
		if (!ImitationTrainer)
		{
			UE_LOG(LogDrivingRL, Error, TEXT("DrivingTrainingManager: imitation trainer setup failed, see LogLearning."));
			SetActorTickEnabled(false);
			return;
		}
		UE_LOG(LogDrivingRL, Display, TEXT("DrivingTrainingManager: CLONE from recording '%s' (%d records), %d iterations, networks %s. Lane sensor %s, ego state %s, rays %s (%d)."),
			*Recording->GetName(), Recording->Records.Num(), ImitationTrainingSettings.Hyperparameters.NumberOfIterations,
			bReinit ? TEXT("reinitialized") : TEXT("continued"),
			bUseLaneSensor ? TEXT("ON") : TEXT("off"), bUseEgoState ? TEXT("ON") : TEXT("off"),
			bUseRaySensor ? TEXT("ON") : TEXT("off"), bUseRaySensor ? RaySensor.GetNumRays() : 0);
		bReady = true;
		return;
	}

	if (Mode == EDrivingMode::Train)
	{
		ULearningAgentsPolicy* PolicyRef = Policy;
		Critic = ULearningAgentsCritic::MakeCritic(
			ManagerRef, InteractorRef, PolicyRef, ULearningAgentsCritic::StaticClass(), TEXT("DrivingCritic"),
			CriticNetwork, bReinit || bReinitializeCritic, CriticSettings, Seed);

		// 4. Training environment: rewards, completions, resets.
		TrainingEnv = NewObject<UDrivingTrainingEnv>(AgentManager, TEXT("DrivingTrainingEnv"));
		TrainingEnv->Track = Track;
		TrainingEnv->SetSeed(Seed);
		TrainingEnv->Traffic = Traffic;
		TrainingEnv->TrafficRewards = TrafficRewards;
		TrainingEnv->EdgePenalty = EdgePenalty;
		TrainingEnv->EdgeMargin = EdgeMargin;
		// Curriculum stage 1 (collisions off): cars pass through each other, so car penalties would punish the invisible.
		TrainingEnv->bTrafficRewardsEnabled = bCarCollisions;
		TrainingEnv->bRandomSpeedLimits = bRandomSpeedLimits;
		TrainingEnv->SpeedLimitMinKmh = SpeedLimitMinKmh;
		TrainingEnv->SpeedLimitMaxKmh = SpeedLimitMaxKmh;
		TrainingEnv->SetupTrainingEnvironment(ManagerRef);
		ULearningAgentsTrainingEnvironment* EnvRef = TrainingEnv;

		// 5. Python trainer subprocess + PPO trainer.
		const FLearningAgentsCommunicator Communicator =
			ULearningAgentsCommunicatorLibrary::MakeSharedMemoryTrainingProcess(TrainerProcessSettings, SharedMemorySettings);

		ULearningAgentsCritic* CriticRef = Critic;
		Trainer = ULearningAgentsPPOTrainer::MakePPOTrainer(
			ManagerRef, InteractorRef, EnvRef, PolicyRef, CriticRef, Communicator,
			ULearningAgentsPPOTrainer::StaticClass(), TEXT("DrivingPPOTrainer"), TrainerSettings);

		if (!Critic || !Trainer)
		{
			UE_LOG(LogDrivingRL, Error, TEXT("DrivingTrainingManager: critic or trainer setup failed, see LogLearning."));
			SetActorTickEnabled(false);
			return;
		}
	}

	// 6. Cars, registered as agents. The manager ticks first so actions are applied the same frame.
	FActorSpawnParameters Params;
	Params.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;

	for (int32 i = 0; i < NumAgents; ++i)
	{
		ADrivingPawn* Car = GetWorld()->SpawnActor<ADrivingPawn>(CarClass, FindSpawnTransform(), Params);
		if (!Car)
		{
			continue;
		}
		Car->AddTickPrerequisiteActor(this);
		Car->SetCarCollision(bCarCollisions);
		if (URaySensorComponent* Sensor = Car->GetRaySensor())
		{
			Sensor->Settings = RaySensor;
			Sensor->SetNoiseSeed(Seed + i);
			Sensor->DebugLifetime = DecisionInterval;
			Sensor->bDrawDebug = bUseRaySensor && bDrawRays && Cars.Num() == 0; // first car only
		}
		if (bRandomSpeedLimits)
		{
			// Training re-rolls this every episode; in Infer each car keeps its own.
			Car->SetSpeedLimit(SpawnRng.FRandRange(SpeedLimitMinKmh, SpeedLimitMaxKmh) / 0.036f);
		}
		Cars.Add(Car);
		AgentManager->AddAgent(Car);
	}

	// 7. Traffic (not agents): scripted cars at random slower speeds.
	{
		TArray<ADrivingPawn*> AgentCars;
		for (ADrivingPawn* Car : Cars)
		{
			AgentCars.Add(Car);
		}
		Traffic->SpawnTraffic(Track, CarClass, AgentCars, bCarCollisions, Seed + 1000);
	}

	// 8. Record: the driver (teacher policy or script), the recording controller and the recorder.
	if (Mode == EDrivingMode::Record)
	{
		if (RecordDriver == EDrivingRecordDriver::Teacher)
		{
			if (!SetupTeacher())
			{
				SetActorTickEnabled(false);
				return;
			}
		}
		else
		{
			for (ADrivingPawn* Car : Cars)
			{
				Car->SetAutopilot(Track, RecordBaselineController);
			}
		}

		RecordController = Cast<UDrivingRecordController>(ULearningAgentsController::MakeController(
			ManagerRef, InteractorRef, UDrivingRecordController::StaticClass(), TEXT("DrivingRecordController")));
		Recorder = ULearningAgentsRecorder::MakeRecorder(
			ManagerRef, InteractorRef, ULearningAgentsRecorder::StaticClass(), TEXT("DrivingRecorder"),
			FLearningAgentsRecorderPathSettings(), Recording, bReinitializeRecording);
		if (!RecordController || !Recorder)
		{
			UE_LOG(LogDrivingRL, Error, TEXT("DrivingTrainingManager: recorder or controller setup failed, see LogLearning."));
			SetActorTickEnabled(false);
			return;
		}
		Recorder->BeginRecording();
		UE_LOG(LogDrivingRL, Display, TEXT("DrivingTrainingManager: RECORD into '%s' (%s), driver %s, %d cars. Stop Play to save the recording, then Save All."),
			*Recording->GetName(), bReinitializeRecording ? TEXT("new") : TEXT("appending"),
			RecordDriver == EDrivingRecordDriver::Teacher ? TEXT("TEACHER policy") : TEXT("BASELINE script"), Cars.Num());
		if (bDAgger)
		{
			UE_LOG(LogDrivingRL, Display, TEXT("DrivingTrainingManager: DAgger ON -- the student drives %d of %d cars, the teacher drives %d; every car is labelled with the teacher's action."),
				Cars.Num() - GetNumDAggerTeacherCars(), Cars.Num(), GetNumDAggerTeacherCars());
		}
	}

	UE_LOG(LogDrivingRL, Display, TEXT("DrivingTrainingManager: %s, %d agents, stage %s observations (%d look-ahead samples to %.0f m), memory %s, track %.0f m, lane sensor %s, ego state %s, rays %s (%s, %d rays), car collisions %s, traffic %d, speed limits %s"),
		Mode == EDrivingMode::Train ? TEXT("TRAIN") : (Mode == EDrivingMode::Record ? TEXT("RECORD") : TEXT("INFER")),
		Cars.Num(), bUseLookahead ? TEXT("B (look-ahead)") : TEXT("A (tutorial)"),
		bUseLookahead ? Interactor->LookaheadDistances.Num() : 0, bUseLookahead ? LookaheadHorizon / 100.0f : 0.0f,
		PolicySettings.MemoryCell == ELearningAgentsMemoryCell::NoMemoryCell ? TEXT("OFF") : TEXT("on"),
		Track->GetLength() / 100.0f,
		bUseLaneSensor ? TEXT("ON (replaces track samples)") : TEXT("off"), bUseEgoState ? TEXT("ON") : TEXT("off"), bUseRaySensor ? TEXT("ON") : TEXT("off"), RaySensor.Pattern == ERayPattern::Ring ? TEXT("ring") : (RaySensor.Pattern == ERayPattern::Parallel ? TEXT("parallel") : TEXT("droplet")), bUseRaySensor ? RaySensor.GetNumRays() : 0,
		bCarCollisions ? TEXT("ON") : TEXT("off"), Traffic->GetTrafficCars().Num(),
		bRandomSpeedLimits ? *FString::Printf(TEXT("%.0f-%.0f km/h"), SpeedLimitMinKmh, SpeedLimitMaxKmh) : TEXT("off"));

	if (bViewFirstCar && Cars.Num() > 0)
	{
		FTimerHandle Handle;
		GetWorldTimerManager().SetTimer(Handle, this, &ADrivingTrainingManager::ViewFirstCar, 0.5f, false);
	}

	bReady = true;
}

void ADrivingTrainingManager::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);

	if (!bReady)
	{
		return;
	}

	// Periodic auto-save of the networks while they are being trained (wall-clock time, not sim time).
	if (bAutoSave && AutoSaveMinutes > 0.0f && (Mode == EDrivingMode::Train || (Mode == EDrivingMode::Clone && !bCloneDone)))
	{
		const double Now = FPlatformTime::Seconds();
		if (LastAutoSaveTime == 0.0)
		{
			LastAutoSaveTime = Now;
		}
		else if (Now - LastAutoSaveTime > AutoSaveMinutes * 60.0)
		{
			LastAutoSaveTime = Now;
			SaveLearningAssets(TEXT("periodic"));
		}
	}

	if (Mode == EDrivingMode::Clone)
	{
		TickClone();
		return;
	}
	if (Mode == EDrivingMode::Record)
	{
		TickRecord();
		return;
	}

	if (Mode == EDrivingMode::Train)
	{
		Trainer->RunTraining(TrainingSettings, TrainingGameSettings, true, true);

		// Rewards/completions for this step have been read: start collecting contacts for the next one.
		ClearContacts();
		Traffic->UpdateTraffic(DecisionInterval);

		const double Now = GetWorld()->GetTimeSeconds();
		if (Now - LastStatsTime > 30.0)
		{
			LastStatsTime = Now;
			int32 Collisions = 0, AtFault = 0;
			for (const ADrivingPawn* Car : Cars)
			{
				Collisions += Car ? Car->GetNumCollisions() : 0;
				AtFault += Car ? Car->GetNumAtFaultCollisions() : 0;
			}
			// Per-interval numbers show the trend; the totals hide it.
			UE_LOG(LogDrivingRL, Display, TEXT("Training: %.0f s sim | last %.0f s: %d collisions (%d at fault), %d hard crashes, %d contact steps, %d clean / %d dirty overtakes | totals: %d resets, %d terminations (%d flips), traffic respawns %d"),
				Now, Now - LastStatsSimTime,
				Collisions - LastStats.Collisions, AtFault - LastStats.AtFault, TrainingEnv->NumHardCrashes - LastStats.HardCrashes,
				TrainingEnv->NumContactSteps - LastStats.ContactSteps,
				TrainingEnv->NumCleanOvertakes - LastStats.CleanOvertakes, TrainingEnv->NumDirtyOvertakes - LastStats.DirtyOvertakes,
				TrainingEnv->NumResets, TrainingEnv->NumTerminations, TrainingEnv->NumFlips, Traffic->GetNumRespawns());
			if (bUseRaySensor && Interactor->DiagScans > 0)
			{
				UE_LOG(LogDrivingRL, Display, TEXT("Ray sensor: %.1f%% of rays hit a car, %.1f%% of scans see a car within 20 m ahead | stuck-contact terminations so far %d | tailgating steps so far %d | fell through ground so far %d"),
					100.0 * Interactor->DiagCarRays / FMath::Max<int64>(1, Interactor->DiagRays),
					100.0 * Interactor->DiagScansSeeingCarAhead / Interactor->DiagScans, TrainingEnv->NumStuckContacts, TrainingEnv->NumTailgatingSteps, TrainingEnv->NumFellThrough);
				Interactor->DiagRays = Interactor->DiagCarRays = Interactor->DiagScans = Interactor->DiagScansSeeingCarAhead = 0;
			}

			LastStats.Collisions = Collisions;
			LastStats.AtFault = AtFault;
			LastStats.HardCrashes = TrainingEnv->NumHardCrashes;
			LastStats.ContactSteps = TrainingEnv->NumContactSteps;
			LastStats.CleanOvertakes = TrainingEnv->NumCleanOvertakes;
			LastStats.DirtyOvertakes = TrainingEnv->NumDirtyOvertakes;
			LastStatsSimTime = Now;
		}
	}
	else
	{
		// Deterministic: mean action, no exploration noise.
		Policy->RunInference(0.0f);

		for (ADrivingPawn* Car : Cars)
		{
			const bool bFlipped = Car && FVector::DotProduct(Car->GetActorUpVector(), FVector::UpVector) < 0.0f;
			if (Car && (bFlipped || Track->IsBelowTrack(Car->GetActorLocation()) || Track->GetDistanceFromTrack(Car->GetActorLocation()) > InferenceOffTrackDistance))
			{
				Car->ResetToTransform(FindSpawnTransform(Car));
			}
		}
		ClearContacts();
		Traffic->UpdateTraffic(DecisionInterval);
	}
}

void ADrivingTrainingManager::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	if (Recorder && Recorder->IsRecording())
	{
		Recorder->EndRecording();
		const float Hours = RecordedSteps * DecisionInterval / 3600.0f;
		UE_LOG(LogDrivingRL, Display, TEXT("Recording stopped: %lld decision steps (%.2f car-hours of driving), '%s' now has %d records. SAVE the recording asset (Save All) to keep it."),
			RecordedSteps, Hours, *Recording->GetName(), Recording->Records.Num());
		Recording->MarkPackageDirty();
	}
	if (ImitationTrainer && bCloneStarted && !bCloneDone)
	{
		UE_LOG(LogDrivingRL, Warning, TEXT("Cloning stopped before the last iteration. The network assets hold the latest weights received; Save All to keep them."));
	}
	if (TrainingEnv)
	{
		UE_LOG(LogDrivingRL, Display, TEXT("Training stopped: %d episode resets, %d off-track terminations. Save the network assets to keep the weights."),
			TrainingEnv->NumResets, TrainingEnv->NumTerminations);
	}
	if (bReady && Mode != EDrivingMode::Infer)
	{
		SaveLearningAssets(TEXT("Play stopped"));
	}
	Super::EndPlay(EndPlayReason);
}

void ADrivingTrainingManager::ClearContacts()
{
	for (ADrivingPawn* Car : Cars)
	{
		if (Car)
		{
			Car->ClearCarContact();
		}
	}
	for (ADrivingPawn* Car : Traffic->GetTrafficCars())
	{
		if (Car)
		{
			Car->ClearCarContact();
		}
	}
}

FTransform ADrivingTrainingManager::FindSpawnTransform(const AActor* Ignore) const
{
	FTransform SpawnTransform;
	constexpr int32 MaxAttempts = 64;
	for (int32 Attempt = 0; Attempt < MaxAttempts; ++Attempt)
	{
		SpawnTransform = Track->SampleSpawnTransform(SpawnRng);

		bool bClear = true;
		for (const ADrivingPawn* Other : Cars)
		{
			if (Other && Other != Ignore && FVector::Dist(Other->GetActorLocation(), SpawnTransform.GetLocation()) < 1500.0f)
			{
				bClear = false;
				break;
			}
		}
		if (bClear && Traffic)
		{
			bClear = Traffic->IsClear(SpawnTransform.GetLocation(), 1500.0f, Ignore);
		}
		if (bClear)
		{
			break;
		}
	}
	return SpawnTransform;
}

void ADrivingTrainingManager::ViewFirstCar()
{
	if (APlayerController* PC = GetWorld()->GetFirstPlayerController())
	{
		if (Cars.Num() > 0 && Cars[0])
		{
			PC->SetViewTargetWithBlend(Cars[0]);
		}
	}
}

bool ADrivingTrainingManager::SetupTeacher()
{
	if (!Teacher.EncoderNetwork || !Teacher.PolicyNetwork || !Teacher.DecoderNetwork)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("DrivingTrainingManager: Record with the Teacher driver needs the teacher's Encoder/Policy/Decoder networks (Imitation > Teacher)."));
		return false;
	}

	TeacherManager->SetMaxAgentNum(NumAgents);
	ULearningAgentsManager* TeacherManagerRef = TeacherManager;

	TeacherInteractor = NewObject<UDrivingInteractor>(TeacherManager, TEXT("TeacherInteractor"));
	TeacherInteractor->Track = Track;
	TeacherInteractor->bUseLookahead = Teacher.bUseLookahead;
	TeacherInteractor->SetLookahead(Teacher.LookaheadHorizon, Teacher.LookaheadSpacing);
	TeacherInteractor->bUseLaneSensor = Teacher.bUseLaneSensor;
	TeacherInteractor->LaneSettings = Teacher.LaneSensor;
	TeacherInteractor->bUseEgoState = Teacher.bUseEgoState;
	TeacherInteractor->bUseRaySensor = Teacher.bUseRaySensor;
	TeacherInteractor->RaySettings = Teacher.RaySensor;
	TeacherInteractor->bUseTeacherRaySensor = true;
	TeacherInteractor->SetupInteractor(TeacherManagerRef);
	ULearningAgentsInteractor* TeacherInteractorRef = TeacherInteractor;

	TeacherPolicy = ULearningAgentsPolicy::MakePolicy(
		TeacherManagerRef, TeacherInteractorRef, ULearningAgentsPolicy::StaticClass(), TEXT("TeacherPolicy"),
		Teacher.EncoderNetwork, Teacher.PolicyNetwork, Teacher.DecoderNetwork,
		false, false, false, Teacher.PolicySettings, Seed);
	if (!TeacherPolicy)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("DrivingTrainingManager: teacher MakePolicy failed: the Teacher observation settings don't match its networks. See LogLearning."));
		return false;
	}

	for (ADrivingPawn* Car : Cars)
	{
		if (URaySensorComponent* Sensor = Car->GetTeacherRaySensor())
		{
			Sensor->Settings = Teacher.RaySensor;
		}
		TeacherManager->AddAgent(Car);
	}
	return true;
}

int32 ADrivingTrainingManager::GetNumDAggerTeacherCars() const
{
	return FMath::Clamp(FMath::RoundToInt(DAggerTeacherShare * Cars.Num()), 0, Cars.Num());
}

void ADrivingTrainingManager::SaveLearningAssets(const TCHAR* Why)
{
#if WITH_EDITOR
	if (!bAutoSave)
	{
		return;
	}
	TArray<UObject*> Assets;
	if (Mode == EDrivingMode::Train || Mode == EDrivingMode::Clone)
	{
		Assets.Add(EncoderNetwork);
		Assets.Add(PolicyNetwork);
		Assets.Add(DecoderNetwork);
	}
	if (Mode == EDrivingMode::Train)
	{
		Assets.Add(CriticNetwork);
	}
	if (Mode == EDrivingMode::Record)
	{
		Assets.Add(Recording);
	}

	TArray<FString> Names;
	for (UObject* Asset : Assets)
	{
		if (!Asset)
		{
			continue;
		}
		UPackage* Package = Asset->GetPackage();
		if (!Package || Package->HasAnyFlags(RF_Transient) || Package->GetName().StartsWith(TEXT("/Temp")))
		{
			continue;
		}
		const FString Filename = FPackageName::LongPackageNameToFilename(Package->GetName(), FPackageName::GetAssetPackageExtension());
		FSavePackageArgs Args;
		Args.TopLevelFlags = RF_Public | RF_Standalone;
		Args.SaveFlags = SAVE_NoError;
		if (UPackage::SavePackage(Package, Asset, *Filename, Args))
		{
			Names.Add(Asset->GetName());
		}
		else
		{
			UE_LOG(LogDrivingRL, Warning, TEXT("Auto-save FAILED for %s: use Save All."), *Asset->GetName());
		}
	}
	UE_LOG(LogDrivingRL, Display, TEXT("Auto-saved to disk (%s): %s"), Why, Names.Num() ? *FString::Join(Names, TEXT(", ")) : TEXT("nothing"));
#endif
}

void ADrivingTrainingManager::TickRecord()
{
	// 1. What the STUDENT sees now (before the driver acts, so the observation never contains the answer).
	Interactor->GatherObservations();

	// 2. The driver acts. The baseline script drives from the pawn's own Tick.
	if (TeacherPolicy)
	{
		TeacherPolicy->RunInference(0.0f);
	}

	// 3. Read the applied controls as the student's actions, and store observation + action.
	RecordController->EvaluateController();
	Recorder->AddExperience();
	RecordedSteps += Cars.Num();

	// 4. DAgger: the label is stored, now the student takes the wheel (its controls replace the teacher's),
	//    except on the cars the teacher keeps driving.
	if (bDAgger && Policy)
	{
		const int32 NumTeacherCars = GetNumDAggerTeacherCars();
		TArray<FVector2f> TeacherControls;
		TeacherControls.SetNum(NumTeacherCars);
		for (int32 i = 0; i < NumTeacherCars; ++i)
		{
			TeacherControls[i] = Cars[i] ? FVector2f(Cars[i]->GetLastSteer(), Cars[i]->GetLastThrottleBrake()) : FVector2f::ZeroVector;
		}
		Policy->RunInference(0.0f);
		for (int32 i = 0; i < NumTeacherCars; ++i)
		{
			if (Cars[i])
			{
				Cars[i]->ApplyControls(TeacherControls[i].X, TeacherControls[i].Y);
			}
		}
	}

	RespawnLostCars();
	ClearContacts();
	Traffic->UpdateTraffic(DecisionInterval);

	const double Now = GetWorld()->GetTimeSeconds();
	if (Now - LastStatsTime > 60.0)
	{
		LastStatsTime = Now;
		int32 Collisions = 0;
		for (const ADrivingPawn* Car : Cars)
		{
			Collisions += Car ? Car->GetNumCollisions() : 0;
		}
		UE_LOG(LogDrivingRL, Display, TEXT("Recording: %.0f s sim, %lld samples (%.2f car-hours), %d collisions so far"),
			Now, RecordedSteps, RecordedSteps * DecisionInterval / 3600.0f, Collisions);
	}
}

void ADrivingTrainingManager::TickClone()
{
	if (bCloneDone)
	{
		return;
	}

	ImitationTrainer->RunTraining(Recording, ImitationSettings, ImitationTrainingSettings, CloneProcessSettings);

	if (ImitationTrainer->HasTrainingFailed())
	{
		bCloneDone = true;
		if (bCloneStarted)
		{
			// Learning Agents 5.8 quirk: when the trainer finishes between receiving the policy and the encoder,
			// it reports "Error receiving encoder ... Training completed". The networks from the previous sync
			// (10 iterations earlier) are in the assets, so the result is usable.
			UE_LOG(LogDrivingRL, Display, TEXT("Cloning finished (the 'Error receiving encoder ... Training completed' line above is a harmless end-of-training race). Save All, then evaluate the networks."));
		}
		else
		{
			UE_LOG(LogDrivingRL, Error, TEXT("Cloning failed before it started, see LogLearning (does the recording match these observation settings?)."));
		}
		return;
	}
	if (ImitationTrainer->IsTraining())
	{
		bCloneStarted = true;
	}
	else if (bCloneStarted)
	{
		bCloneDone = true;
		UE_LOG(LogDrivingRL, Display, TEXT("Cloning finished. The student networks (Encoder/Policy/Decoder assets) now hold the cloned driver: Save All, then evaluate them."));
	}
}

void ADrivingTrainingManager::RespawnLostCars()
{
	for (ADrivingPawn* Car : Cars)
	{
		const bool bFlipped = Car && FVector::DotProduct(Car->GetActorUpVector(), FVector::UpVector) < 0.0f;
		if (Car && (bFlipped || Track->IsBelowTrack(Car->GetActorLocation()) || Track->GetDistanceFromTrack(Car->GetActorLocation()) > InferenceOffTrackDistance))
		{
			Car->ResetToTransform(FindSpawnTransform(Car));
		}
	}
}
