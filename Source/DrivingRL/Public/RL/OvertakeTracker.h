#pragma once

#include "CoreMinimal.h"
#include "UObject/ObjectKey.h"

class ADrivingPawn;
class ATrackSpline;

/** A car and its distance along the track this step. */
struct FTrackedCar
{
	const ADrivingPawn* Car = nullptr;
	float TrackDistance = 0.0f;
};

/**
 * Detects when one car passes others along the track.
 * An overtake = another car within Window along the track goes from ahead of us to behind us,
 * and stays behind for ConfirmTime (however far it drops back). It is clean if we had no car contact from CleanMargin before the pass
 * until it was confirmed. The same pair can't count again for Cooldown seconds (no pass-repass farming).
 * One tracker per car. Plain C++, used by the training environment (reward) and the eval harness (metric).
 */
struct DRIVINGRL_API FOvertakeTracker
{
	float Window = 1200.0f;      // cm along the track
	float ConfirmTime = 1.5f;    // s
	float Cooldown = 20.0f;      // s
	float CleanMargin = 1.0f;    // s

	/** Call once per decision step. Returns clean overtakes confirmed now; dirty ones are added to OutDirty. */
	int32 Update(const ADrivingPawn& Me, float MyTrackDistance, double Now, TConstArrayView<FTrackedCar> Others, const ATrackSpline& Track, int32& OutDirty);

	/** After a teleport/respawn. */
	void Reset() { Pairs.Reset(); }

private:
	struct FPair
	{
		float LastGap = 0.0f;       // + = other is ahead of us
		double PendingSince = -1.0; // time of the pass waiting for confirmation
		double CooldownUntil = 0.0;
	};

	TMap<FObjectKey, FPair> Pairs;
};
