#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "Capture/DrivingCameraRig.h"
#include "Inference/DrivingNNEModel.h"
#include "Perception/DrivingPerception.h"
#include "DrivingLiveUpscaler.generated.h"

class ADrivingPawn;
class UCanvas;
class UTexture2D;
class APlayerController;
class UTexture;
class UTextureRenderTarget2D;
class UNNEModelData;
struct FDrivingUpscalerGpuState;

UENUM()
enum class EDrivingUpscalerView : uint8
{
	SideBySide,  // left: low-res input (bilinear), right: model
	Model,       // model output, full screen
	Input,       // low-res input stretched, full screen
	Native,      // supersampled native 1280x720 (needs bCaptureNative)
	Segmentation // Phase 6B: model output with the segmentation classes painted over it (GPU path, bSegmentation)
};

/**
 * Phase 5C: the temporal upscaler running live in the game.
 *
 * Puts a camera rig on a driving car. Every frame: render the low-res jittered input and depth,
 * compute motion vectors in C++ (depth + camera poses + other cars' poses, same maths as ml/drivedata.py),
 * run the ONNX model through NNE with its previous output as history, and draw the result over the
 * game view with per-stage timings. Optionally saves every frame as PNG for a demo video.
 */
UCLASS()
class DRIVINGRL_API ADrivingLiveUpscaler : public AActor
{
	GENERATED_BODY()

public:
	ADrivingLiveUpscaler();

	UPROPERTY(EditAnywhere, Category = "Upscaler")
	bool bRunOnPlay = true;

	UPROPERTY(EditAnywhere, Category = "Upscaler")
	FString ModelPath = TEXT("ml/exports/tu2/tu2_fp16.onnx");

	UPROPERTY(EditAnywhere, Category = "Upscaler")
	FString RuntimeName = TEXT("NNERuntimeORTDml");

	/**
	 * Everything on the GPU: the captures stay in render targets, compute shaders build the model's
	 * inputs and motion vectors, the model runs as a render-graph (RDG) pass and its output goes straight
	 * to a texture. No CPU readbacks (except the exposure measurement once a second). Needs NNERuntimeORTDml.
	 * Off = the CPU path (readbacks, C++ motion vectors, RunSync), which can also record frames.
	 */
	UPROPERTY(EditAnywhere, Category = "Upscaler")
	bool bGPU = true;

	/** GPU path: re-encode the input texture to sRGB values (as in the PNGs). Toggle if colours look washed out or too dark. */
	UPROPERTY(EditAnywhere, AdvancedDisplay, Category = "Upscaler")
	bool bInputSrgbEncode = true;

	/** GPU path: write linear colour into the float output texture. Toggle if the model image looks too bright or too dark. */
	UPROPERTY(EditAnywhere, AdvancedDisplay, Category = "Upscaler")
	bool bOutputLinearize = true;

	/** Same camera as the dataset (must match the model: 640x360 in, 1280x720 out). */
	UPROPERTY(EditAnywhere, Category = "Upscaler")
	FDrivingCameraSettings Camera;

	/** Which car carries the camera: 0 = first policy-driven car. */
	UPROPERTY(EditAnywhere, Category = "Upscaler", meta = (ClampMin = 0))
	int32 CarIndex = 0;

	UPROPERTY(EditAnywhere, Category = "Upscaler")
	float WarmupSeconds = 2.0f;

	/** Can be changed while playing (select the actor in the Outliner). */
	UPROPERTY(EditAnywhere, Category = "Upscaler|View")
	EDrivingUpscalerView View = EDrivingUpscalerView::SideBySide;

	/** Also render the supersampled native image (for View = Native). Costs a 2560x1440 render per frame. */
	UPROPERTY(EditAnywhere, Category = "Upscaler|View")
	bool bCaptureNative = false;

	UPROPERTY(EditAnywhere, Category = "Upscaler|View")
	bool bShowTimings = true;

	/** Model off: show what the input looks like with history reset every frame. */
	UPROPERTY(EditAnywhere, Category = "Upscaler|View")
	bool bPaused = false;

	// --- Phase 6B: segmentation on the upscaled frame

	/**
	 * Run the segmentation network on every upscaled frame (GPU path only): it reads the upscaler's output
	 * buffer directly, so nothing leaves the GPU. Shown with View = Segmentation.
	 */
	UPROPERTY(EditAnywhere, Category = "Upscaler|Segmentation")
	bool bSegmentation = true;

	UPROPERTY(EditAnywhere, Category = "Upscaler|Segmentation", meta = (EditCondition = "bSegmentation"))
	FString SegModelPath = TEXT("ml/exports/seg2_ts1/seg2_ts1_fp16.onnx");

	/** How strongly the class colours cover the image (road purple, car red, obstacle yellow). */
	UPROPERTY(EditAnywhere, Category = "Upscaler|Segmentation", meta = (EditCondition = "bSegmentation", ClampMin = 0, ClampMax = 1))
	float SegOpacity = 0.5f;

	// --- Phase 6C: perception (camera-LiDAR fusion, tracking, road-edge rays)

	/**
	 * Fuse the segmentation with a LiDAR scan every frame: tracked cars and obstacles with position, velocity and
	 * distance, plus road-edge rays (GPU path with segmentation only). The class mask is read back from the GPU
	 * asynchronously, so results lag the image by 1-3 frames. Read them with GetPerception().
	 */
	UPROPERTY(EditAnywhere, Category = "Upscaler|Perception", meta = (EditCondition = "bSegmentation"))
	bool bPerception = true;

	/** The own car's bonnet in the image (written by ml/seg_data.py for the dataset the network learned from). Same camera placement needed. */
	UPROPERTY(EditAnywhere, Category = "Upscaler|Perception", meta = (EditCondition = "bPerception"))
	FString EgoMaskPath = TEXT("Saved/Datasets/drive_20261216_142049/ego_mask.png");

	/** Top-down map in the corner: road-edge rays, tracked objects with id and distance. */
	UPROPERTY(EditAnywhere, Category = "Upscaler|Perception", meta = (EditCondition = "bPerception"))
	bool bShowPerception = true;

	const FDrivingPerceptionOutput& GetPerception() const { return PerceptionOut; }

	/** The car carrying the camera (null before it has started). */
	const ADrivingPawn* GetCameraCar() const { return Car.Get(); }

	// --- Exposure: picked like the dataset (log-average luminance), adapted slowly

	UPROPERTY(EditAnywhere, Category = "Upscaler|Exposure")
	float ExposureTargetLuminance = 0.12f;

	UPROPERTY(EditAnywhere, Category = "Upscaler|Exposure")
	float ExposureIntervalSeconds = 1.0f;

	// --- Recording frames for a video

	/** Write input / model (/ native) PNGs of every frame to Saved/LiveUpscaler/<time>/. Can be switched on and off while playing; each time on = a new folder. */
	UPROPERTY(EditAnywhere, Category = "Upscaler|Record")
	bool bRecordFrames = false;

	UPROPERTY(EditAnywhere, Category = "Upscaler|Record", meta = (ClampMin = 0))
	int32 MaxRecordedFrames = 600;

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;
	virtual void Tick(float DeltaSeconds) override;

private:
	bool Setup();
	bool SetupGPU(const FString& File);
	void TickGPU(float DeltaSeconds);
	void ComputeMotion(const FTransform& Cam, const FTransform& PrevCam);
	void UpdateExposure();
	void HideDebugDrawing();
	void DrawOverlay(UCanvas* Canvas, APlayerController* PC);
	void WriteFrame(const TArray<FColor>& Pixels, int32 W, int32 H, const FString& Name);
	void LoadEgoMask();
	void RunPerception();
	void DrawPerception(UCanvas* Canvas);

	// Phase 6C
	struct FPerceptionPacket
	{
		TArray<FVector3f> Lidar;
		FTransform LidarToWorld, Camera;
		double Time = 0.0;
	};
	TMap<int32, FPerceptionPacket> Packets; // by frame index, until that frame's mask comes back from the GPU
	FDrivingPerception Perception;
	FDrivingPerceptionOutput PerceptionOut;
	TBitArray<> EgoMask;
	int32 ProcessedFrame = -1;
	int32 MaskW = 0, MaskH = 0;
	float MsPerception = 0.0f, MsLidar = 0.0f;

	FDrivingNNEModel Model;
	bool bReady = false;
	bool bFailed = false;
	double StartTime = 0.0;

	UPROPERTY(Transient)
	TObjectPtr<UDrivingCameraRig> Rig;

	TWeakObjectPtr<ADrivingPawn> Car;
	int32 FrameIndex = 0;
	bool bHaveHistory = false;
	FTransform PrevCamera;
	FTransform PrevOwn;
	TMap<TWeakObjectPtr<ADrivingPawn>, FTransform> PrevCars;
	TArray<TPair<FTransform, FTransform>> CarPoses; // current, previous (this frame)

	// Model tensors (planar, float32)
	TArray<float> InInput, InDepth, InMotion, InValid, InJitter, InPrev, Out;
	TArray<float> PrevDepth;
	int32 IW = 640, IH = 360, OW = 1280, OH = 720;
	float Focal = 320.0f;

	// Exposure
	float Stops = 0.0f;
	double LastExposureTime = -1.0;

	// Display
	UPROPERTY(Transient)
	TObjectPtr<UTexture2D> InputTex;
	UPROPERTY(Transient)
	TObjectPtr<UTexture2D> ModelTex;
	UPROPERTY(Transient)
	TObjectPtr<UTexture2D> NativeTex;

	// GPU path
	UPROPERTY(Transient)
	TObjectPtr<UTextureRenderTarget2D> OutputRT;
	UPROPERTY(Transient)
	TObjectPtr<UNNEModelData> RdgModelData;
	UPROPERTY(Transient)
	TObjectPtr<UNNEModelData> SegModelData;
	UPROPERTY(Transient)
	TObjectPtr<UTextureRenderTarget2D> SegRT;
	TSharedPtr<FDrivingUpscalerGpuState> Gpu;
	float MsGameThread = 0.0f;
	FDelegateHandle DrawHandle;

	// Timings (ms, smoothed)
	float MsCapture = 0.0f, MsMotion = 0.0f, MsModel = 0.0f, MsDisplay = 0.0f, MsFrame = 0.0f;
	double LastLogTime = 0.0;

	// Recording
	FString RecordDir;
	int32 Recorded = 0;
	TSharedPtr<FThreadSafeCounter> PendingWrites;
};
