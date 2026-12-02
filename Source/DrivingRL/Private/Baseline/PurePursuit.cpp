#include "Baseline/PurePursuit.h"
#include "Vehicle/DrivingPawn.h"
#include "Track/TrackSpline.h"

FDriveCommand PurePursuit::Compute(const ADrivingPawn& Car, const ATrackSpline& Track, const FPurePursuitSettings& S)
{
	FDriveCommand Cmd;

	const FTransform CarTransform = Car.GetActorTransform();
	const float Speed = Car.GetForwardSpeed();
	const float ClosestDistance = Track.GetClosestDistance(CarTransform.GetLocation());

	// --- Steering: aim at a point Ld ahead along the centre line.
	const float Lookahead = FMath::Clamp(FMath::Abs(Speed) * S.LookaheadTime, S.LookaheadMin, S.LookaheadMax);
	Cmd.TargetPoint = Track.GetLocationAtDistance(ClosestDistance + Lookahead);

	const FVector Local = CarTransform.InverseTransformPosition(Cmd.TargetPoint);
	const float Alpha = FMath::Atan2(Local.Y, Local.X); // > 0: target is to the right
	const float WheelAngle = FMath::Atan(2.0f * Car.GetWheelBase() * FMath::Sin(Alpha) / Lookahead);

	// Cross-track correction: closest centre-line point in the car frame; Y > 0 means the line is to the right.
	const FVector ClosestLocal = CarTransform.InverseTransformPosition(Track.GetLocationAtDistance(ClosestDistance));
	const float CrossTrack = S.CrossTrackGain * static_cast<float>(ClosestLocal.Y) / 100.0f;

	Cmd.Steer = FMath::Clamp(S.SteerGain * WheelAngle / FMath::DegreesToRadians(S.MaxSteerAngle) + CrossTrack, -1.0f, 1.0f);

	// --- Speed: slow down for the sharpest heading change in the preview window.
	const FVector HeadingNow = Track.GetDirectionAtDistance(ClosestDistance);
	float MaxTurn = 0.0f;
	const float Preview = FMath::Max(S.CornerPreview, FMath::Abs(Speed) * S.CornerPreviewSeconds);
	constexpr int32 PreviewSamples = 8;
	for (int32 i = 1; i <= PreviewSamples; ++i)
	{
		const FVector Heading = Track.GetDirectionAtDistance(ClosestDistance + Preview * i / PreviewSamples);
		const float Turn = FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(FVector::DotProduct(HeadingNow, Heading), -1.0f, 1.0f)));
		MaxTurn = FMath::Max(MaxTurn, Turn);
	}

	const float CornerAlpha = FMath::Clamp(MaxTurn / S.CornerAngleForMinSpeed, 0.0f, 1.0f);
	Cmd.TargetSpeed = FMath::Lerp(S.MaxSpeed, S.MinSpeed, CornerAlpha);
	Cmd.ThrottleBrake = FMath::Clamp((Cmd.TargetSpeed - Speed) * S.SpeedGain, -1.0f, 1.0f);

	return Cmd;
}
