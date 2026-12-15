#pragma once

#include "CoreMinimal.h"
#include "Components/SceneComponent.h"
#include "Math/Float16.h"
#include "DrivingCameraRig.generated.h"

class USceneCaptureComponent2D;
class UTextureRenderTarget2D;

/** One camera on the car. Add more entries for more cameras (rear, sides...). */
USTRUCT(BlueprintType)
struct DRIVINGRL_API FDrivingCameraSettings
{
	GENERATED_BODY()

	/** Folder name for this camera's frames. */
	UPROPERTY(EditAnywhere, Category = "Camera")
	FName Name = TEXT("front");

	/** Position relative to the car's origin (X forward, Y right, Z up). */
	UPROPERTY(EditAnywhere, Category = "Camera", meta = (Units = "cm"))
	FVector Offset = FVector(40.0f, 0.0f, 120.0f);

	UPROPERTY(EditAnywhere, Category = "Camera")
	FRotator Rotation = FRotator(-4.0f, 0.0f, 0.0f);

	/** Horizontal field of view. */
	UPROPERTY(EditAnywhere, Category = "Camera", meta = (ClampMin = 30, ClampMax = 150, Units = "deg"))
	float FOV = 90.0f;

	/** High-resolution TARGET size (what an upscaler should produce). */
	UPROPERTY(EditAnywhere, Category = "Camera", meta = (ClampMin = 64))
	int32 Width = 1280;

	UPROPERTY(EditAnywhere, Category = "Camera", meta = (ClampMin = 64))
	int32 Height = 720;

	/** Low-resolution INPUT = target / this (2 = 640x360 for a 1280x720 target). */
	UPROPERTY(EditAnywhere, Category = "Camera", meta = (ClampMin = 1, ClampMax = 4))
	int32 InputDivisor = 2;

	/** The target is rendered at this many times its size and box-filtered down (clean, anti-aliased reference). */
	UPROPERTY(EditAnywhere, Category = "Camera", meta = (ClampMin = 1, ClampMax = 4))
	int32 Supersample = 2;

	/** Sub-pixel jitter on the input (Halton 2,3), as temporal upscalers use. */
	UPROPERTY(EditAnywhere, Category = "Camera")
	bool bJitterInput = true;

	UPROPERTY(EditAnywhere, Category = "Camera")
	bool bCaptureTarget = true;

	/** Scene depth (cm) at input resolution. */
	UPROPERTY(EditAnywhere, Category = "Camera")
	bool bCaptureDepth = true;

	int32 InputWidth() const { return FMath::Max(16, Width / FMath::Max(1, InputDivisor)); }
	int32 InputHeight() const { return FMath::Max(16, Height / FMath::Max(1, InputDivisor)); }
};

/** One captured frame, read back to the CPU. */
struct FDrivingCapturedFrame
{
	TArray<FColor> Input;     // InputWidth x InputHeight, BGRA
	TArray<FColor> Target;    // Width x Height, BGRA (already downsampled)
	TArray<FFloat16> Depth;   // InputWidth x InputHeight, cm
	FVector2D JitterPixels = FVector2D::ZeroVector; // in input pixels, +x right, +y down
	FTransform CameraTransform;
};

/**
 * Camera on a car for dataset capture: a low-res input (jittered, no anti-aliasing), a supersampled
 * high-res target and depth, all from the same viewpoint. Captures only when asked (CaptureFrame),
 * never every frame, so an idle rig costs nothing.
 */
UCLASS(ClassGroup = (Driving))
class DRIVINGRL_API UDrivingCameraRig : public USceneComponent
{
	GENERATED_BODY()

public:
	/** Create the capture components. Call once after the rig is attached and registered. */
	void Setup(const FDrivingCameraSettings& InSettings, bool bFixExposure, float ExposureStops);

	/** Render and read back the input, target and depth for the current world state. JitterIndex picks the Halton sample. */
	void CaptureFrame(int32 JitterIndex, FDrivingCapturedFrame& Out);

	const FDrivingCameraSettings& GetSettings() const { return Settings; }

	/**
	 * Render the input (jittered), depth and, if enabled, target, without reading anything back: the
	 * results stay in the render targets for GPU passes. Returns the jitter used, in input pixels.
	 */
	FVector2D RenderGPU(int32 JitterIndex);

	UTextureRenderTarget2D* GetInputRT() const { return InputRT.Get(); }
	UTextureRenderTarget2D* GetDepthRT() const { return DepthRT.Get(); }
	UTextureRenderTarget2D* GetTargetRT() const { return TargetRT.Get(); }

	/** Set the same brightness on the input and target captures, in stops (gain 2^Stops; +1 = twice as bright). */
	void SetExposure(float Stops);

	/** Render the input once and return its log-average luminance (linear, 0..1). Used to pick a per-sequence exposure. */
	float MeasureLogAverageLuminance();

private:
	FDrivingCameraSettings Settings;

	UPROPERTY(Transient)
	TObjectPtr<USceneCaptureComponent2D> InputCapture;

	UPROPERTY(Transient)
	TObjectPtr<USceneCaptureComponent2D> TargetCapture;

	UPROPERTY(Transient)
	TObjectPtr<USceneCaptureComponent2D> DepthCapture;

	UPROPERTY(Transient)
	TObjectPtr<UTextureRenderTarget2D> InputRT;

	UPROPERTY(Transient)
	TObjectPtr<UTextureRenderTarget2D> TargetRT;

	UPROPERTY(Transient)
	TObjectPtr<UTextureRenderTarget2D> DepthRT;

	static void ApplyExposure(USceneCaptureComponent2D* Capture, float Stops);
	FVector2D ApplyJitter(int32 JitterIndex);
	USceneCaptureComponent2D* MakeCapture(const TCHAR* Name, UTextureRenderTarget2D* Target, bool bColor, bool bFixExposure, float ExposureStops);
};
