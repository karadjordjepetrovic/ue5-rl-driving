#include "RL/DrivingTrainingEnv.h"
#include "Vehicle/DrivingPawn.h"
#include "Track/TrackSpline.h"
#include "Traffic/DrivingTrafficComponent.h"
#include "DrivingRL.h"

#include "LearningAgentsRewards.h"
#include "LearningAgentsCompletions.h"
#include "LearningAgentsManager.h"
#include "Components/SplineComponent.h"
#include "Engine/World.h"

const TArray<FTrackedCar>& UDrivingTrainingEnv::GetAllCars()
{
	if (AllCarsFrame == GFrameCounter)
	{
		return AllCars;
	}
	AllCarsFrame = GFrameCounter;
	AllCars.Reset();

	auto AddCar = [this](const ADrivingPawn* Car)
	{
		if (Car)
		{
			AllCars.Add({ Car, Track->GetClosestDistance(Car->GetActorLocation()) });
		}
	};
	for (const TObjectPtr<UObject>& Agent : GetAgentManager()->GetAgents())
	{
		AddCar(Cast<ADrivingPawn>(Agent.Get()));
	}
	if (Traffic)
	{
		for (const ADrivingPawn* Car : Traffic->GetTrafficCars())
		{
			AddCar(Car);
		}
	}
	return AllCars;
}

float UDrivingTrainingEnv::TrafficReward(const ADrivingPawn& Car, int32 AgentId)
{
	if (!bTrafficRewardsEnabled)
	{
		return 0.0f;
	}

	const FDrivingTrafficRewards& R = TrafficRewards;
	float Reward = 0.0f;

	// 1. Collisions: one-off impact penalty (bigger the faster), then a penalty every step still touching.
	const FCarContact& Contact = Car.GetCarContact();
	if (Contact.bNewCollision)
	{
		const float Penalty = R.ImpactPenalty + R.ImpactPenaltyPerMps * (Contact.NewImpactSpeed / 100.0f);
		Reward += Penalty * (Contact.bNewAtFault ? 1.0f : R.VictimScale);
	}
	if (Contact.bHit)
	{
		Reward += R.ContactPenaltyPerStep * (Contact.bAtFault ? 1.0f : R.VictimScale);
		++NumContactSteps;
	}

	// 2. Safe distance: closest car, and time-to-collision with cars we are closing in on.
	const TArray<FTrackedCar>& Cars = GetAllCars();
	const FVector MyLocation = Car.GetActorLocation();
	const FVector MyVelocity = Car.GetVelocity();
	float Proximity = 0.0f; // 0..1
	float Urgency = 0.0f;   // 0..1
	float Tailgating = 0.0f; // 0..1
	const FTransform MyTransform = Car.GetActorTransform();
	const float MySpeed = FMath::Max(static_cast<float>(MyVelocity.Size2D()), 500.0f);
	float MyTrackDistance = 0.0f;
	for (const FTrackedCar& Other : Cars)
	{
		if (Other.Car == &Car)
		{
			MyTrackDistance = Other.TrackDistance;
			continue;
		}
		const FVector Offset = Other.Car->GetActorLocation() - MyLocation;
		const float Distance = static_cast<float>(Offset.Size2D());
		if (Distance > 4000.0f) // 1 s gap at ~130 km/h
		{
			continue;
		}

		if (R.ProximityDistance > 200.0f)
		{
			Proximity = FMath::Max(Proximity, FMath::Clamp((R.ProximityDistance - Distance) / (R.ProximityDistance - 200.0f), 0.0f, 1.0f));
		}

		// Time gap to a car ahead in our path.
		if (R.HeadwayThreshold > 0.0f)
		{
			const FVector Local = MyTransform.InverseTransformVectorNoScale(Offset);
			if (Local.X > 0.0f && FMath::Abs(Local.Y) < R.HeadwayLaneHalfWidth)
			{
				const float Headway = FMath::Max(0.0f, static_cast<float>(Local.X) - R.CarLength) / MySpeed;
				Tailgating = FMath::Max(Tailgating, FMath::Clamp(1.0f - Headway / R.HeadwayThreshold, 0.0f, 1.0f));
			}
		}

		const FVector Dir = Offset.GetSafeNormal2D();
		const float Closing = static_cast<float>(FVector::DotProduct(MyVelocity - Other.Car->GetVelocity(), Dir));
		if (Closing > 100.0f && R.TTCThreshold > 0.0f)
		{
			const float TTC = FMath::Max(0.0f, Distance - R.CarLength) / Closing;
			Urgency = FMath::Max(Urgency, FMath::Clamp(1.0f - TTC / R.TTCThreshold, 0.0f, 1.0f));
		}
	}
	Reward += R.ProximityPenalty * Proximity + R.TTCPenalty * Urgency + R.HeadwayPenalty * Tailgating;
	NumTailgatingSteps += Tailgating > 0.0f ? 1 : 0;

	// 3. Clean overtakes.
	if (R.OvertakeReward != 0.0f && Overtakes.IsValidIndex(AgentId))
	{
		FOvertakeTracker& Tracker = Overtakes[AgentId];
		Tracker.ConfirmTime = R.OvertakeConfirmTime;
		Tracker.Cooldown = R.OvertakeCooldown;
		int32 Dirty = 0;
		const int32 Clean = Tracker.Update(Car, MyTrackDistance, Car.GetWorld()->GetTimeSeconds(), Cars, *Track, Dirty);
		Reward += R.OvertakeReward * Clean;
		NumCleanOvertakes += Clean;
		NumDirtyOvertakes += Dirty;
	}

	return Reward;
}

void UDrivingTrainingEnv::GatherAgentReward_Implementation(float& OutReward, const int32 AgentId)
{
	OutReward = 0.0f;

	const ADrivingPawn* Car = Cast<ADrivingPawn>(GetAgent(AgentId));
	if (!Car || !Track)
	{
		return;
	}

	if (Overtakes.Num() <= AgentId)
	{
		Overtakes.SetNum(AgentId + 1);
	}
	if (PrevSteer.Num() <= AgentId)
	{
		PrevSteer.SetNumZeroed(AgentId + 1);
	}

	// Comfort: steering is applied per decision, so compare with the previous decision.
	const float SteerChange = FMath::Abs(Car->GetLastSteer() - PrevSteer[AgentId]);
	PrevSteer[AgentId] = Car->GetLastSteer();
	const float ComfortReward = TrafficRewards.SteeringChangePenalty * SteerChange;

	const USplineComponent* Spline = Track->GetSpline();
	const FVector Location = Car->GetActorLocation();
	const FVector Closest = Spline->FindLocationClosestToWorldLocation(Location, ESplineCoordinateSpace::World);

	const float SpeedReward = ULearningAgentsRewards::MakeRewardFromVelocityAlongSpline(
		Spline, Location, Car->GetVelocity(), VelocityRewardScale, VelocityRewardWeight, 10.0f);

	const float OffTrackReward = ULearningAgentsRewards::MakeRewardOnLocationDifferenceAboveThreshold(
		Location, Closest, OffTrackDistance, OffTrackPenalty);

	// Keep a margin from the off-track limit: a racing line that uses every last centimetre fails by a hand's width.
	float EdgeReward = 0.0f;
	if (EdgePenalty != 0.0f && EdgeMargin > 0.0f)
	{
		const float Deviation = static_cast<float>(FVector::Dist(Location, Closest));
		EdgeReward = EdgePenalty * FMath::Clamp((Deviation - (OffTrackDistance - EdgeMargin)) / EdgeMargin, 0.0f, 1.0f);
	}

	const float FlipReward = ((bTerminateWhenFlipped && IsFlipped(Car)) || Track->IsBelowTrack(Location)) ? OffTrackPenalty : 0.0f;

	OutReward = SpeedReward + OffTrackReward + EdgeReward + FlipReward + ComfortReward + TrafficReward(*Car, AgentId);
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

	if (OutCompletion == ELearningAgentsCompletion::Running && Track->IsBelowTrack(Location))
	{
		// Fell through the ground (it can sit a few metres under the road, inside the off-track distance).
		OutCompletion = ELearningAgentsCompletion::Termination;
		++NumFellThrough;
	}

	if (OutCompletion == ELearningAgentsCompletion::Running && bTerminateWhenFlipped && IsFlipped(Car))
	{
		OutCompletion = ELearningAgentsCompletion::Termination;
		++NumFlips;
	}

	if (OutCompletion == ELearningAgentsCompletion::Running && TrafficRewards.bTerminateOnHardCollision)
	{
		const FCarContact& Contact = Car->GetCarContact();
		if (Contact.bNewCollision && Contact.bNewAtFault && Contact.NewImpactSpeed >= TrafficRewards.HardCollisionSpeed)
		{
			OutCompletion = ELearningAgentsCompletion::Termination;
			++NumHardCrashes;
		}
	}

	if (OutCompletion == ELearningAgentsCompletion::Running && TrafficRewards.ContactTerminateTime > 0.0f &&
		Car->GetContactDuration() > TrafficRewards.ContactTerminateTime)
	{
		OutCompletion = ELearningAgentsCompletion::Termination;
		++NumStuckContacts;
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
		if (bClear && Traffic)
		{
			bClear = Traffic->IsClear(SpawnTransform.GetLocation(), MinSpawnSeparation, Car);
		}
		if (bClear)
		{
			break;
		}
	}

	Car->ResetToTransform(SpawnTransform);
	if (bRandomSpeedLimits)
	{
		const float Kmh = Rng.FRandRange(FMath::Min(SpeedLimitMinKmh, SpeedLimitMaxKmh), FMath::Max(SpeedLimitMinKmh, SpeedLimitMaxKmh));
		Car->SetSpeedLimit(Kmh / 0.036f);
	}
	if (Overtakes.IsValidIndex(AgentId))
	{
		Overtakes[AgentId].Reset();
	}
	if (PrevSteer.IsValidIndex(AgentId))
	{
		PrevSteer[AgentId] = 0.0f; // ResetToTransform zeroes the controls
	}
	++NumResets;
}

bool UDrivingTrainingEnv::IsFlipped(const AActor* Car) const
{
	return Car && FVector::DotProduct(Car->GetActorUpVector(), FVector::UpVector) < FlipUpDot;
}
