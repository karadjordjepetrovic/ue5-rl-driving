#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "Capture/DrivingCameraRig.h"
#include "DrivingDatasetRecorder.generated.h"

class ADrivingPawn;
class ATrackSpline;
class UDrivingCameraRig;

/**
 * Phase 5A: records a camera dataset while the trained agents drive (Training Manager in Infer mode).
 * Puts camera rigs on a few cars and records SEQUENCES of consecutive frames at a fixed time step
 * (temporal models need frame t and t-1), with a pause between sequences. Every frame gets:
 *   <input>.png (low-res, jittered, no AA), <target>.png (supersampled high-res), <depth>.f16 (cm), <meta>.json
 * Output: Saved/Datasets/<DatasetName>_<time>/<camera>_car<k>/seq_<n>/f<frame>_{input,target,depth,meta}.
 * Format: docs/dataset_format.md.
 */
UCLASS()
class DRIVINGRL_API ADrivingDatasetRecorder : public AActor
{
	GENERATED_BODY()

public:
	ADrivingDatasetRecorder();

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;
	virtual void Tick(float DeltaSeconds) override;

	UPROPERTY(EditAnywhere, Category = "Dataset")
	bool bRunOnPlay = true;

	UPROPERTY(EditAnywhere, Category = "Dataset")
	FString DatasetName = TEXT("drive");

	/** How many of the driving cars carry cameras (policy-driven cars first, then traffic). */
	UPROPERTY(EditAnywhere, Category = "Dataset", meta = (ClampMin = 1, ClampMax = 16))
	int32 NumCameraCars = 2;

	/** Cameras on each camera car. One front camera by default; add entries for more angles. */
	UPROPERTY(EditAnywhere, Category = "Dataset")
	TArray<FDrivingCameraSettings> Cameras;

	/** Consecutive frames per sequence (at the fixed time step). */
	UPROPERTY(EditAnywhere, Category = "Dataset", meta = (ClampMin = 1, ClampMax = 64))
	int32 SequenceLength = 8;

	/** Simulated seconds from one sequence start to the next. */
	UPROPERTY(EditAnywhere, Category = "Dataset", meta = (ClampMin = 0.1))
	float SequenceIntervalSeconds = 2.0f;

	/** Stop after this many sequences (per camera car). */
	UPROPERTY(EditAnywhere, Category = "Dataset", meta = (ClampMin = 1))
	int32 MaxSequences = 300;

	/** Let the cars get going before recording. Simulated seconds. */
	UPROPERTY(EditAnywhere, Category = "Dataset", meta = (ClampMin = 0))
	float WarmupSeconds = 5.0f;

	/** Fixed simulation step, so consecutive frames are exactly 1/Hz apart however slow capturing is. */
	UPROPERTY(EditAnywhere, Category = "Dataset", meta = (ClampMin = 10, ClampMax = 120))
	float FixedTimeStepHz = 30.0f;

	UPROPERTY(EditAnywhere, Category = "Dataset")
	bool bQuitWhenDone = false;

	// --- Exposure: input and target must match

	UPROPERTY(EditAnywhere, Category = "Dataset|Exposure")
	bool bFixExposure = true;

	/** Brightness in stops (gain 2^Stops, +1 = twice as bright, 0 = engine default). With per-sequence exposure on, this is the starting guess. */
	UPROPERTY(EditAnywhere, Category = "Dataset|Exposure", meta = (EditCondition = "bFixExposure"))
	float ExposureStops = 0.0f;

	/** Pick the brightness at the start of every sequence (like auto exposure, but locked for all frames of the sequence and shared by input and target). Fixes tunnels and low sun. */
	UPROPERTY(EditAnywhere, Category = "Dataset|Exposure", meta = (EditCondition = "bFixExposure"))
	bool bExposurePerSequence = true;

	/** Log-average luminance (linear) the exposure aims for. 0.18 = photographic middle grey; lower keeps skies from clipping. */
	UPROPERTY(EditAnywhere, Category = "Dataset|Exposure", meta = (EditCondition = "bFixExposure && bExposurePerSequence", ClampMin = 0.02, ClampMax = 0.5))
	float ExposureTargetLuminance = 0.12f;

	UPROPERTY(EditAnywhere, Category = "Dataset|Exposure", meta = (EditCondition = "bFixExposure && bExposurePerSequence"))
	float ExposureMinStops = -6.0f;

	UPROPERTY(EditAnywhere, Category = "Dataset|Exposure", meta = (EditCondition = "bFixExposure && bExposurePerSequence"))
	float ExposureMaxStops = 8.0f;

	/** Turn off sensor debug drawing (ray lines) while recording: debug lines are world geometry and end up in the images. */
	UPROPERTY(EditAnywhere, Category = "Dataset")
	bool bHideDebugDrawing = true;

	// --- Domain randomisation

	UPROPERTY(EditAnywhere, Category = "Dataset|Randomisation")
	bool bRandomizeLighting = true;

	/** Change sun and fog every this many sequences. */
	UPROPERTY(EditAnywhere, Category = "Dataset|Randomisation", meta = (ClampMin = 1))
	int32 RandomizeEverySequences = 10;

	/** Sun elevation range (negative = above the horizon). */
	UPROPERTY(EditAnywhere, Category = "Dataset|Randomisation")
	float SunPitchMin = -70.0f;

	UPROPERTY(EditAnywhere, Category = "Dataset|Randomisation")
	float SunPitchMax = -8.0f;

	UPROPERTY(EditAnywhere, Category = "Dataset|Randomisation")
	float FogDensityMin = 0.0f;

	UPROPERTY(EditAnywhere, Category = "Dataset|Randomisation")
	float FogDensityMax = 0.03f;

	UPROPERTY(EditAnywhere, Category = "Dataset")
	int32 Seed = 7;

	// --- Labels

	/** Lane centre points reported ahead of each frame (every LaneSpacing up to LaneRange). */
	UPROPERTY(EditAnywhere, Category = "Dataset|Labels", meta = (Units = "cm"))
	float LaneRange = 8000.0f;

	UPROPERTY(EditAnywhere, Category = "Dataset|Labels", meta = (Units = "cm"))
	float LaneSpacing = 500.0f;

	UPROPERTY(EditAnywhere, Category = "Dataset|Labels", meta = (Units = "cm"))
	float RoadHalfWidth = 1080.0f;

	/** Other cars within this distance are listed. */
	UPROPERTY(EditAnywhere, Category = "Dataset|Labels", meta = (Units = "cm"))
	float CarLabelRange = 10000.0f;

	/** Half size of the car body (all cars use the same model). */
	UPROPERTY(EditAnywhere, Category = "Dataset|Labels", meta = (Units = "cm"))
	FVector CarHalfExtent = FVector(230.0f, 95.0f, 70.0f);

private:
	struct FRigState
	{
		TWeakObjectPtr<ADrivingPawn> Car;
		TWeakObjectPtr<UDrivingCameraRig> Rig;
		int32 CarIndex = 0;
		FString Folder;
		FVector LastLocation = FVector::ZeroVector;
		float Stops = 0.0f;
	};

	UPROPERTY(Transient)
	TObjectPtr<ATrackSpline> Track;

	TArray<FRigState> Rigs;
	TMap<TWeakObjectPtr<AActor>, int32> CarIds;
	FString OutputDir;
	FRandomStream Rng;

	double StartTime = 0.0;
	double NextSequenceTime = 0.0;
	int32 SequenceIndex = 0;
	int32 FrameInSequence = 0;
	bool bInSequence = false;
	bool bRigsReady = false;
	bool bDone = false;
	int64 FramesWritten = 0;
	TSharedPtr<FThreadSafeCounter> PendingWrites;

	float SunPitch = 0.0f, SunYaw = 0.0f, FogDensity = 0.0f;

	// Restored in EndPlay
	bool bPrevUseFixedTimeStep = false;
	double PrevFixedDeltaTime = 0.0;
	float PrevMaxPhysicsDeltaTime = 0.0f;
	bool bChangedTimeStep = false;

	bool SetupRigs();
	void RandomizeLighting();
	void CaptureAll();
	void UpdateExposure();
	void HideDebugDrawing();
	int32 GetCarId(const AActor* Car);
	FString BuildMeta(const FRigState& State, const UDrivingCameraRig& Rig, const FDrivingCapturedFrame& Frame, bool bTeleported);
	void WriteDatasetInfo() const;
};
