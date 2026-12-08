#include "RL/OvertakeTracker.h"
#include "Vehicle/DrivingPawn.h"
#include "Track/TrackSpline.h"

int32 FOvertakeTracker::Update(const ADrivingPawn& Me, float MyTrackDistance, double Now, TConstArrayView<FTrackedCar> Others, const ATrackSpline& Track, int32& OutDirty)
{
	int32 Clean = 0;

	for (const FTrackedCar& Other : Others)
	{
		if (!Other.Car || Other.Car == &Me)
		{
			continue;
		}

		const float Gap = Track.SignedDelta(MyTrackDistance, Other.TrackDistance);
		FPair* Pair = Pairs.Find(FObjectKey(Other.Car));
		if (!Pair)
		{
			Pairs.Add(FObjectKey(Other.Car), FPair{ Gap, -1.0, 0.0 });
			continue;
		}

		const bool bNear = FMath::Abs(Pair->LastGap) < Window && FMath::Abs(Gap) < Window;

		// Passed: it was ahead, now it is level or behind.
		if (Pair->PendingSince < 0.0 && bNear && Pair->LastGap > 0.0f && Gap <= 0.0f && Now >= Pair->CooldownUntil)
		{
			Pair->PendingSince = Now;
		}

		if (Pair->PendingSince >= 0.0)
		{
			// A real car can't move 10 m relative to another in one decision step (100 m/s): that's a respawn.
			const bool bTeleported = FMath::Abs(Gap - Pair->LastGap) > 1000.0f;
			if (Gap > 0.0f || bTeleported)
			{
				// It got back in front, or one of us was teleported: no overtake.
				Pair->PendingSince = -1.0;
			}
			else if (Now - Pair->PendingSince >= ConfirmTime)
			{
				const bool bClean = Me.GetLastHitTime() < Pair->PendingSince - CleanMargin;
				bClean ? ++Clean : ++OutDirty;
				Pair->CooldownUntil = Now + Cooldown;
				Pair->PendingSince = -1.0;
			}
		}

		Pair->LastGap = Gap;
	}

	return Clean;
}
