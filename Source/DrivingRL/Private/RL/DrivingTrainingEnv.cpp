#include "RL/DrivingTrainingEnv.h"
#include "Vehicle/DrivingPawn.h"
#include "Track/TrackSpline.h"
#include "DrivingRL.h"

#include "LearningAgentsRewards.h"
#include "LearningAgentsCompletions.h"
#include "LearningAgentsManager.h"
#include "Components/SplineComponent.h"

void UDrivingTrainingEnv::GatherAgentReward_Implementation(float& OutReward, const int32 AgentId)
{
	OutReward = 0.0f;

	const ADrivingPawn* Car = Cast<ADrivingPawn>(GetAgent(AgentId));
	if (!Car || !Track)
	{
		return;
	}

	const USplineComponent* Spline = Track->GetSpline();
	const FVector Location = Car->GetActorLocation();
	const FVector Closest = Spline->FindLocationClosestToWorldLocation(Location, ESplineCoordinateSpace::World);

	const float SpeedReward = ULearningAgentsRewards::MakeRewardFromVelocityAlongSpline(
		Spline, Location, Car->GetVelocity(), VelocityRewardScale, VelocityRewardWeight, 10.0f);

	const float OffTrackReward = ULearningAgentsRewards::MakeRewardOnLocationDifferenceAboveThreshold(
		Location, Closest, OffTrackDistance, OffTrackPenalty);

	const float FlipReward = (bTerminateWhenFlipped && IsFlipped(Car)) ? OffTrackPenalty : 0.0f;

	OutReward = SpeedReward + OffTrackReward + FlipReward;
}

void UDrivingTrainingEnv::GatherAgentCompletion_Implementation(ELearningAgentsCompletion& OutCompletion, const int32 AgentId)
{
	OutCompletion = ELearningAgentsCompletion::Running;

	const ADrivingPawn* Car = Cast<ADrivingPawn>(GetAgent(AgentId));
	if (!Car || !Track)
	{
		return;
	}

	const FVector Location = Car->GetActorLocation();
	const FVector Closest = Track->GetSpline()->FindLocationClosestToWorldLocation(Location, ESplineCoordinateSpace::World);

	// Termination, not truncation: the critic must not bootstrap future speed reward after leaving the track.
	OutCompletion = ULearningAgentsCompletions::MakeCompletionOnLocationDifferenceAboveThreshold(
		Location, Closest, OffTrackDistance, ELearningAgentsCompletion::Termination);

	if (OutCompletion == ELearningAgentsCompletion::Running && bTerminateWhenFlipped && IsFlipped(Car))
	{
		OutCompletion = ELearningAgentsCompletion::Termination;
		++NumFlips;
	}

	if (OutCompletion != ELearningAgentsCompletion::Running)
	{
		++NumTerminations;
	}
}

void UDrivingTrainingEnv::ResetAgentEpisode_Implementation(const int32 AgentId)
{
	ADrivingPawn* Car = Cast<ADrivingPawn>(GetAgent(AgentId));
	if (!Car || !Track)
	{
		return;
	}

	// Candidate spawn points until one is clear of every other car (tutorial: 15 m).
	FTransform SpawnTransform;
	constexpr int32 MaxAttempts = 64;
	for (int32 Attempt = 0; Attempt < MaxAttempts; ++Attempt)
	{
		SpawnTransform = Track->SampleSpawnTransform(Rng);

		bool bClear = true;
		for (const TObjectPtr<UObject>& Other : GetAgentManager()->GetAgents())
		{
			const AActor* OtherActor = Cast<AActor>(Other.Get());
			if (OtherActor && OtherActor != Car &&
				FVector::Dist(OtherActor->GetActorLocation(), SpawnTransform.GetLocation()) < MinSpawnSeparation)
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

	Car->ResetToTransform(SpawnTransform);
	++NumResets;
}

bool UDrivingTrainingEnv::IsFlipped(const AActor* Car) const
{
	return Car && FVector::DotProduct(Car->GetActorUpVector(), FVector::UpVector) < FlipUpDot;
}
