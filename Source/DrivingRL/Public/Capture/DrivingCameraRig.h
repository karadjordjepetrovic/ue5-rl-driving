#pragma once

#include "CoreMinimal.h"
#include "Components/SceneComponent.h"
#include "Math/Float16.h"
#include "DrivingCameraRig.generated.h"

class USceneCaptureComponent2D;
class UTextureRenderTarget2D;
class UPrimitiveComponent;

/**
 * Phase 6A segmentation classes (the value stored in the _seg.png mask and the LiDAR files).
 * Road = spline-mesh road pieces or anything tagged "Road"; Car = other driving cars; Obstacle = anything
 * tagged "Obstacle"; everything else (terrain, kerbs tagged "NotRoad", sky, own bonnet) = Background.
 */
UENUM(BlueprintType)
enum class EDrivingSegClass : uint8
{
	Background = 0,
	Road = 1,
	Car = 2,
	Obstacle = 3,
};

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

	// --- Phase 6A: labels for perception

	/** Per-pixel class mask (EDrivingSegClass) at target resolution, aligned with the target image. */
	UPROPERTY(EditAnywhere, Category = "Camera|Perception")
	bool bCaptureSegmentation = true;

	/** 3D LiDAR scan (points with class and object) for camera-LiDAR fusion. */
	UPROPERTY(EditAnywhere, Category = "Camera|Perception")
	bool bCaptureLidar = true;

	/** LiDAR position relative to the car's origin (roof by default). */
	UPROPERTY(EditAnywhere, Category = "Camera|Perception", meta = (Units = "cm"))
	FVector LidarOffset = FVector(0.0f, 0.0f, 180.0f);

	/** Vertical beams, evenly spaced from LidarLowerDeg to LidarUpperDeg. */
	UPROPERTY(EditAnywhere, Category = "Camera|Perception", meta = (ClampMin = 1, ClampMax = 128))
	int32 LidarChannels = 32;

	UPROPERTY(EditAnywhere, Category = "Camera|Perception", meta = (Units = "deg"))
	float LidarUpperDeg = 5.0f;

	UPROPERTY(EditAnywhere, Category = "Camera|Perception", meta = (Units = "deg"))
	float LidarLowerDeg = -25.0f;

	/** Horizontal step between beams. */
	UPROPERTY(EditAnywhere, Category = "Camera|Perception", meta = (Units = "deg", ClampMin = 0.05, ClampMax = 5.0))
	float LidarAzimuthStepDeg = 0.4f;

	/** Half of the horizontal sweep around straight ahead. 0 = the camera's FOV / 2 + 5 degrees (only what the camera can see). */
	UPROPERTY(EditAnywhere, Category = "Camera|Perception", meta = (Units = "deg", ClampMin = 0, ClampMax = 180))
	float LidarAzimuthHalfDeg = 0.0f;

	UPROPERTY(EditAnywhere, Category = "Camera|Perception", meta = (Units = "cm", ClampMin = 100))
	float LidarRange = 8000.0f;

	int32 InputWidth() const { return FMath::Max(16, Width / FMath::Max(1, InputDivisor)); }
	int32 InputHeight() const { return FMath::Max(16, Height / FMath::Max(1, InputDivisor)); }
};

/** One LiDAR return. */
struct FDrivingLidarPoint
{
	FVector3f Local = FVector3f::ZeroVector; // in the LiDAR frame (car-aligned at the mount), cm
	uint8 Class = 0;                         // EDrivingSegClass of what was hit
	const AActor* Actor = nullptr;           // what was hit (for object ids); valid only on the game thread
};

/** One captured frame, read back to the CPU. */
struct FDrivingCapturedFrame
{
	TArray<FColor> Input;     // InputWidth x InputHeight, BGRA
	TArray<FColor> Target;    // Width x Height, BGRA (already downsampled)
	TArray<FFloat16> Depth;   // InputWidth x InputHeight, cm
	FVector2D JitterPixels = FVector2D::ZeroVector; // in input pixels, +x right, +y down
	FTransform CameraTransform;
	TArray<uint8> Seg;                 // Width x Height, EDrivingSegClass per pixel (empty if off)
	TArray<FDrivingLidarPoint> Lidar;  // hits only
	FTransform LidarTransform;         // LiDAR frame -> world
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

	/** Phase 6A/6C: cast the LiDAR beams now (hits in the LiDAR frame) and return the LiDAR's world pose. */
	void ScanLidar(TArray<FDrivingLidarPoint>& Out, FTransform& OutLidarToWorld) const;

	/** Phase 6A: which class a scene component belongs to (same rule for the mask and for LiDAR hits). */
	static EDrivingSegClass ClassifyComponent(const UPrimitiveComponent* Component);

	/** Number of road pieces found at Setup (0 = tag your road actor "Road"). */
	int32 GetNumRoadComponents() const { return RoadComponents.Num(); }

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

	// Phase 6A: segmentation = a full depth capture plus one depth capture per class that shows only that
	// class; a pixel belongs to the class whose depth matches the full scene's depth there.
	UPROPERTY(Transient)
	TObjectPtr<USceneCaptureComponent2D> SegDepthCapture;

	UPROPERTY(Transient)
	TObjectPtr<UTextureRenderTarget2D> SegDepthRT;

	UPROPERTY(Transient)
	TObjectPtr<USceneCaptureComponent2D> SegNormalCapture;

	UPROPERTY(Transient)
	TObjectPtr<UTextureRenderTarget2D> SegNormalRT;

	/** Index = EDrivingSegClass - 1 (Road, Car, Obstacle). */
	UPROPERTY(Transient)
	TArray<TObjectPtr<USceneCaptureComponent2D>> SegClassCaptures;

	UPROPERTY(Transient)
	TArray<TObjectPtr<UTextureRenderTarget2D>> SegClassRTs;

	TArray<TWeakObjectPtr<UPrimitiveComponent>> RoadComponents;

	void SetupSegmentation();
	void CaptureSegmentation(TArray<uint8>& Out);

	static void ApplyExposure(USceneCaptureComponent2D* Capture, float Stops);
	FVector2D ApplyJitter(int32 JitterIndex);
	USceneCaptureComponent2D* MakeCapture(const TCHAR* Name, UTextureRenderTarget2D* Target, bool bColor, bool bFixExposure, float ExposureStops);
};
