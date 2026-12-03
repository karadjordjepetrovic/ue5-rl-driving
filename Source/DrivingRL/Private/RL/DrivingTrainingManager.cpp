#include "RL/DrivingTrainingManager.h"
#include "RL/DrivingInteractor.h"
#include "RL/DrivingTrainingEnv.h"
#include "Vehicle/DrivingPawn.h"
#include "Track/TrackSpline.h"
#include "DrivingRL.h"

#include "LearningAgentsManager.h"
#include "LearningAgentsNeuralNetwork.h"
#include "EngineUtils.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "TimerManager.h"

ADrivingTrainingManager::ADrivingTrainingManager()
{
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.TickInterval = DecisionInterval;

	CarClass = ADrivingPawn::StaticClass();

	AgentManager = CreateDefaultSubobject<ULearningAgentsManager>(TEXT("LearningAgentsManager"));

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
	Interactor->SetupInteractor(ManagerRef);
	ULearningAgentsInteractor* InteractorRef = Interactor;

	// 3. Policy (encoder + policy + decoder) and critic.
	// Inference always loads the saved weights; only training may start from scratch.
	const bool bReinit = (Mode == EDrivingMode::Train) && bReinitializeNetworks;
	if (Mode == EDrivingMode::Infer && (!EncoderNetwork || !PolicyNetwork || !DecoderNetwork))
	{
		UE_LOG(LogDrivingRL, Error, TEXT("DrivingTrainingManager: Infer mode needs the trained Encoder/Policy/Decoder network assets."));
		SetActorTickEnabled(false);
		return;
	}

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

	if (Mode == EDrivingMode::Train)
	{
		ULearningAgentsPolicy* PolicyRef = Policy;
		Critic = ULearningAgentsCritic::MakeCritic(
			ManagerRef, InteractorRef, PolicyRef, ULearningAgentsCritic::StaticClass(), TEXT("DrivingCritic"),
			CriticNetwork, bReinit, CriticSettings, Seed);

		// 4. Training environment: rewards, completions, resets.
		TrainingEnv = NewObject<UDrivingTrainingEnv>(AgentManager, TEXT("DrivingTrainingEnv"));
		TrainingEnv->Track = Track;
		TrainingEnv->SetSeed(Seed);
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
		Cars.Add(Car);
		AgentManager->AddAgent(Car);
	}

	UE_LOG(LogDrivingRL, Display, TEXT("DrivingTrainingManager: %s, %d agents, stage %s observations (%d look-ahead samples to %.0f m), memory %s, track %.0f m"),
		Mode == EDrivingMode::Train ? TEXT("TRAIN") : TEXT("INFER"),
		Cars.Num(), bUseLookahead ? TEXT("B (look-ahead)") : TEXT("A (tutorial)"),
		bUseLookahead ? Interactor->LookaheadDistances.Num() : 0, bUseLookahead ? LookaheadHorizon / 100.0f : 0.0f,
		PolicySettings.MemoryCell == ELearningAgentsMemoryCell::NoMemoryCell ? TEXT("OFF") : TEXT("on"),
		Track->GetLength() / 100.0f);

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

	if (Mode == EDrivingMode::Train)
	{
		Trainer->RunTraining(TrainingSettings, TrainingGameSettings, true, true);

		const double Now = GetWorld()->GetTimeSeconds();
		if (Now - LastStatsTime > 30.0)
		{
			LastStatsTime = Now;
			UE_LOG(LogDrivingRL, Display, TEXT("Training: %.0f s sim time, %d episode resets, %d terminations (%d flips)"),
				Now, TrainingEnv->NumResets, TrainingEnv->NumTerminations, TrainingEnv->NumFlips);
		}
	}
	else
	{
		// Deterministic: mean action, no exploration noise.
		Policy->RunInference(0.0f);

		for (ADrivingPawn* Car : Cars)
		{
			const bool bFlipped = Car && FVector::DotProduct(Car->GetActorUpVector(), FVector::UpVector) < 0.0f;
			if (Car && (bFlipped || Track->GetDistanceFromTrack(Car->GetActorLocation()) > InferenceOffTrackDistance))
			{
				Car->ResetToTransform(FindSpawnTransform());
			}
		}
	}
}

void ADrivingTrainingManager::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	if (TrainingEnv)
	{
		UE_LOG(LogDrivingRL, Display, TEXT("Training stopped: %d episode resets, %d off-track terminations. Save the network assets to keep the weights."),
			TrainingEnv->NumResets, TrainingEnv->NumTerminations);
	}
	Super::EndPlay(EndPlayReason);
}

FTransform ADrivingTrainingManager::FindSpawnTransform() const
{
	FTransform SpawnTransform;
	constexpr int32 MaxAttempts = 64;
	for (int32 Attempt = 0; Attempt < MaxAttempts; ++Attempt)
	{
		SpawnTransform = Track->SampleSpawnTransform(SpawnRng);

		bool bClear = true;
		for (const ADrivingPawn* Other : Cars)
		{
			if (Other && FVector::Dist(Other->GetActorLocation(), SpawnTransform.GetLocation()) < 1500.0f)
			{
				bClear = false;
				break;
			}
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
