#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "TrackSpline.generated.h"

class USplineComponent;

/**
 * Closed-loop centre line of the race track.
 * Place at (0,0,0) and edit the spline points to follow the road (tutorial: ~20 points).
 * All distance helpers wrap around the loop.
 */
UCLASS()
class DRIVINGRL_API ATrackSpline : public AActor
{
	GENERATED_BODY()

public:
	ATrackSpline();

	USplineComponent* GetSpline() const { return Spline; }

	float GetLength() const;

	/** Wrap any distance into [0, Length). */
	float WrapDistance(float Distance) const;

	/** Shortest signed distance from A to B along the loop, in (-Length/2, Length/2]. */
	float SignedDelta(float From, float To) const;

	/** Distance along the spline of the point closest to a world location. */
	float GetClosestDistance(const FVector& WorldLocation) const;

	/** 3D distance from a world location to the closest spline point (tutorial's off-track measure). */
	float GetDistanceFromTrack(const FVector& WorldLocation) const;

	/** true if the location is more than Depth below the closest centre-line point (car fell through the ground). */
	bool IsBelowTrack(const FVector& WorldLocation, float Depth = 500.0f) const;

	FVector GetLocationAtDistance(float Distance) const;
	FVector GetDirectionAtDistance(float Distance) const;

	/** Tutorial reset: random point on the loop, +-SpawnPositionJitter on world X/Y, +SpawnHeight, yaw +-SpawnYawJitter. */
	FTransform SampleSpawnTransform(const FRandomStream& Rng) const;

	UPROPERTY(EditAnywhere, Category = "Spawn", meta = (Units = "cm"))
	float SpawnPositionJitter = 600.0f;

	UPROPERTY(EditAnywhere, Category = "Spawn", meta = (Units = "deg"))
	float SpawnYawJitter = 45.0f;

	UPROPERTY(EditAnywhere, Category = "Spawn", meta = (Units = "cm"))
	float SpawnHeight = 50.0f;

	// --- Editor helper: build a circular track.

	/** Replace all spline points with a circle (world space). Each point is snapped down onto the ground. */
	/** Editor: a tall red pillar at Highlight Distance along the track, a red bar 10.8 m to each side (the road the perception
	 *  inputs assume), a yellow bar 8 m to each side (the eval's off-track limit), and cyan pillars every Marker Spacing. */
	UFUNCTION(CallInEditor, Category = "Track|Distance Markers")
	void ShowDistanceMarkers();

	UFUNCTION(CallInEditor, Category = "Track|Distance Markers")
	void ClearDistanceMarkers();

	UPROPERTY(EditAnywhere, Category = "Track|Distance Markers", meta = (Units = "m", ClampMin = 0))
	float HighlightDistanceM = 700.0f;

	UPROPERTY(EditAnywhere, Category = "Track|Distance Markers", meta = (Units = "m", ClampMin = 10))
	float MarkerSpacingM = 100.0f;

	UFUNCTION(CallInEditor, Category = "Track|Make Circle")
	void MakeCircle();

	UPROPERTY(EditAnywhere, Category = "Track|Make Circle")
	FVector CircleCenter = FVector::ZeroVector;

	UPROPERTY(EditAnywhere, Category = "Track|Make Circle", meta = (Units = "cm", ClampMin = 100))
	float CircleRadius = 4500.0f;

	UPROPERTY(EditAnywhere, Category = "Track|Make Circle", meta = (ClampMin = 4, ClampMax = 128))
	int32 CirclePoints = 16;

	// --- Editor helper: copy the centre line from another actor's spline (e.g. the Time Trial BP_SplineMesh road).

	/**
	 * Replace all spline points with SourceActor's centre line (world space).
	 * Works with a normal spline component, or a landscape spline (LandscapeSplineActor / Landscape roads).
	 */
	UFUNCTION(CallInEditor, Category = "Track|Copy From Actor")
	void CopyFromActor();

	UPROPERTY(EditAnywhere, Category = "Track|Copy From Actor")
	TObjectPtr<AActor> SourceActor;

	/** If the source spline is open, close it when its ends are at most this far apart. */
	UPROPERTY(EditAnywhere, Category = "Track|Copy From Actor", meta = (Units = "cm"))
	float CloseGapTolerance = 1000.0f;

	/** Landscape splines only: spacing of the copied centre-line points. */
	UPROPERTY(EditAnywhere, Category = "Track|Copy From Actor", meta = (Units = "cm", ClampMin = 100))
	float LandscapePointSpacing = 500.0f;

private:
	bool CopyFromLandscapeSpline(AActor* Actor);
	static class ULandscapeSplinesComponent* FindLandscapeSplines(AActor* Actor);
	static bool BuildLandscapeCentreLine(const class ULandscapeSplinesComponent* Splines, TArray<FVector>& OutCentre,
		int32& OutChained, bool& bOutClosed, float& OutWidthAvg, float& OutWidthMin);

public:

	/** Height above the ground for each point after snapping. */
	UPROPERTY(EditAnywhere, Category = "Track|Make Circle", meta = (Units = "cm"))
	float CircleGroundOffset = 0.0f;

protected:
	UPROPERTY(VisibleAnywhere, Category = "Track")
	TObjectPtr<USplineComponent> Spline;
};
