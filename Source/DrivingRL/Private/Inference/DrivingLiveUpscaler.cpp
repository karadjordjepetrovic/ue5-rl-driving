#include "Inference/DrivingLiveUpscaler.h"
#include "Vehicle/DrivingPawn.h"
#include "Sensors/RaySensorComponent.h"
#include "DrivingRL.h"

#include "DrivingUpscalerPasses.h"
#include "NNE.h"
#include "NNEModelData.h"
#include "NNERuntimeRDG.h"
#include "NNETypes.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "RenderingThread.h"
#include "Engine/TextureRenderTarget2D.h"
#include "TextureResource.h"
#include "Async/Async.h"
#include "Async/ParallelFor.h"
#include "CanvasItem.h"
#include "Debug/DebugDrawService.h"
#include "Engine/Canvas.h"
#include "Engine/Engine.h"
#include "Engine/Texture2D.h"
#include "EngineUtils.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformTime.h"
#include "IImageWrapper.h"
#include "IImageWrapperModule.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "RHIGPUReadback.h"

namespace
{
	constexpr float SkyDepthCm = 60000.0f;
	const FVector CarHalf(230.0f, 95.0f, 70.0f);

	/** Same generous car box as ml/drivedata.py (_inside_car): the actor origin may sit at the floor. */
	bool InsideCar(const FVector& L)
	{
		return FMath::Abs(L.X) <= CarHalf.X + 30.0f && FMath::Abs(L.Y) <= CarHalf.Y + 30.0f &&
			L.Z >= -CarHalf.Z - 40.0f && L.Z <= 2.0f * CarHalf.Z + 40.0f;
	}

	UTexture2D* MakeTexture(int32 W, int32 H)
	{
		UTexture2D* T = UTexture2D::CreateTransient(W, H, PF_B8G8R8A8);
		T->SRGB = true;
		T->Filter = TF_Bilinear;
		T->UpdateResource();
		return T;
	}

	void UploadTexture(UTexture2D* Tex, const TArray<FColor>& Pixels, int32 W, int32 H)
	{
		if (!Tex || Pixels.Num() != W * H)
		{
			return;
		}
		TArray<FColor>* Copy = new TArray<FColor>(Pixels);
		FUpdateTextureRegion2D* Region = new FUpdateTextureRegion2D(0, 0, 0, 0, W, H);
		Tex->UpdateTextureRegions(0, 1, Region, W * sizeof(FColor), sizeof(FColor), reinterpret_cast<uint8*>(Copy->GetData()),
			[Copy](uint8*, const FUpdateTextureRegion2D* R) { delete Copy; delete R; });
	}

	float Smooth(float Old, float New) { return Old <= 0.0f ? New : Old * 0.9f + New * 0.1f; }
}

/** Lives on the render thread once created: the model instance and the persistent GPU buffers. */
struct FDrivingUpscalerGpuState
{
	TSharedPtr<UE::NNE::IModelRDG> Model;
	TSharedPtr<UE::NNE::IModelInstanceRDG> Instance;
	TArray<UE::NNE::FTensorShape> Shapes;
	bool bShapesSet = false;
	bool bFailed = false;
	TRefCountPtr<FRDGPooledBuffer> Inp, Depth[2], Motion, Valid, Out[2];
	int32 Cur = 0;

	// Phase 6B: segmentation network, run on the upscaler's output buffer
	TSharedPtr<UE::NNE::IModelRDG> SegModel;
	TSharedPtr<UE::NNE::IModelInstanceRDG> SegInstance;
	TArray<UE::NNE::FTensorShape> SegShapes;
	bool bSegShapesSet = false;
	bool bSegFailed = false;
	TRefCountPtr<FRDGPooledBuffer> Classes;

	// Phase 6C: half-resolution class mask, read back to the CPU asynchronously (ring of 3, no stalls)
	TRefCountPtr<FRDGPooledBuffer> Packed;
	TUniquePtr<FRHIGPUBufferReadback> Readback[3];
	int32 ReadbackFrame[3] = { -1, -1, -1 };
	FCriticalSection MaskLock;
	TArray<uint8> LatestMask; // guarded by MaskLock
	int32 LatestFrame = -1;   // guarded by MaskLock
};

ADrivingLiveUpscaler::ADrivingLiveUpscaler()
{
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.TickGroup = TG_PostUpdateWork; // after the cars moved this frame
	Camera.bCaptureTarget = false;
	Camera.Offset = FVector(40.0f, 0.0f, 120.0f); // as in dataset v2 (dataset.json), which the segmentation network learned from
	Camera.Rotation = FRotator(-4.0f, 0.0f, 0.0f);
	PendingWrites = MakeShared<FThreadSafeCounter>();
}

void ADrivingLiveUpscaler::BeginPlay()
{
	Super::BeginPlay();
	if (!bRunOnPlay)
	{
		SetActorTickEnabled(false);
		return;
	}
	StartTime = GetWorld()->GetTimeSeconds();
	DrawHandle = UDebugDrawService::Register(TEXT("Game"), FDebugDrawDelegate::CreateUObject(this, &ADrivingLiveUpscaler::DrawOverlay));
}

void ADrivingLiveUpscaler::EndPlay(const EEndPlayReason::Type Reason)
{
	if (DrawHandle.IsValid())
	{
		UDebugDrawService::Unregister(DrawHandle);
	}
	if (Gpu.IsValid())
	{
		// GPU buffers are released on the render thread.
		ENQUEUE_RENDER_COMMAND(DrivingLiveUpscalerRelease)([State = MoveTemp(Gpu)](FRHICommandListImmediate&) mutable { State.Reset(); });
		FlushRenderingCommands();
	}
	const double Wait = FPlatformTime::Seconds() + 10.0;
	while (PendingWrites->GetValue() > 0 && FPlatformTime::Seconds() < Wait)
	{
		FPlatformProcess::Sleep(0.01f);
	}
	Super::EndPlay(Reason);
}

bool ADrivingLiveUpscaler::Setup()
{
	// Car: policy-driven cars first, then traffic.
	TArray<ADrivingPawn*> Cars;
	for (TActorIterator<ADrivingPawn> It(GetWorld()); It; ++It)
	{
		if (!It->HasAutopilot()) Cars.Add(*It);
	}
	for (TActorIterator<ADrivingPawn> It(GetWorld()); It; ++It)
	{
		if (It->HasAutopilot()) Cars.Add(*It);
	}
	if (!Cars.IsValidIndex(CarIndex))
	{
		return false; // not spawned yet
	}
	Car = Cars[CarIndex];

	// Model
	const FString File = FPaths::IsRelative(ModelPath) ? FPaths::ConvertRelativePathToFull(FPaths::ProjectDir() / ModelPath) : ModelPath;
	IW = Camera.InputWidth();
	IH = Camera.InputHeight();
	OW = Camera.Width;
	OH = Camera.Height;
	if (bGPU)
	{
		if (!SetupGPU(File))
		{
			bFailed = true;
			return false;
		}
	}
	else
	{
		FString Error;
		if (!Model.Load(File, RuntimeName, Error))
		{
			UE_LOG(LogDrivingRL, Error, TEXT("LiveUpscaler: %s"), *Error);
			bFailed = true;
			return false;
		}
	}
	const TArray<TArray<uint32>>& ModelShapes = Model.InputShapes;
	const TArray<uint32> Expect[] = { {1, 3, (uint32)IH, (uint32)IW}, {1, 1, (uint32)IH, (uint32)IW}, {1, 2, (uint32)IH, (uint32)IW},
		{1, 1, (uint32)IH, (uint32)IW}, {1, 2}, {1, 3, (uint32)OH, (uint32)OW} };
	if (ModelShapes.Num() != 6)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("LiveUpscaler: expected 6 model inputs, got %d"), ModelShapes.Num());
		bFailed = true;
		return false;
	}
	for (int32 i = 0; i < 6; ++i)
	{
		if (ModelShapes[i] != Expect[i])
		{
			UE_LOG(LogDrivingRL, Error, TEXT("LiveUpscaler: model input %s has another size than the camera (%dx%d -> %dx%d)"),
				*Model.InputNames[i], IW, IH, OW, OH);
			bFailed = true;
			return false;
		}
	}
	Focal = 0.5f * IW / FMath::Tan(FMath::DegreesToRadians(Camera.FOV) * 0.5f);

	InInput.SetNumZeroed(3 * IW * IH);
	InDepth.SetNumZeroed(IW * IH);
	InMotion.SetNumZeroed(2 * IW * IH);
	InValid.SetNumZeroed(IW * IH);
	InJitter.SetNumZeroed(2);
	InPrev.SetNumZeroed(3 * OW * OH);
	Out.SetNumZeroed(3 * OW * OH);

	// Camera rig on the car (same settings as the dataset; the target capture only if we show it).
	FDrivingCameraSettings S = Camera;
	S.bCaptureTarget = bCaptureNative;
	S.bCaptureDepth = true;
	S.bJitterInput = true;
	S.bCaptureSegmentation = false; // labels are for datasets; live, the network provides the classes
	Rig = NewObject<UDrivingCameraRig>(Car.Get(), TEXT("LiveUpscalerRig"));
	Rig->SetupAttachment(Car->GetRootComponent());
	Rig->RegisterComponent();
	Rig->AttachToComponent(Car->GetRootComponent(), FAttachmentTransformRules::KeepRelativeTransform);
	Rig->Setup(S, true, Stops);

	if (bGPU)
	{
		OutputRT = NewObject<UTextureRenderTarget2D>(this);
		OutputRT->bCanCreateUAV = true;
		OutputRT->ClearColor = FLinearColor::Black;
		OutputRT->InitCustomFormat(OW, OH, PF_FloatRGBA, true);
		OutputRT->UpdateResourceImmediate(true);
		if (Gpu.IsValid() && Gpu->SegInstance.IsValid())
		{
			SegRT = NewObject<UTextureRenderTarget2D>(this);
			SegRT->bCanCreateUAV = true;
			SegRT->ClearColor = FLinearColor::Black;
			SegRT->InitCustomFormat(OW, OH, PF_FloatRGBA, true);
			SegRT->UpdateResourceImmediate(true);
		}
		if (bRecordFrames)
		{
			UE_LOG(LogDrivingRL, Warning, TEXT("LiveUpscaler: recording frames needs the CPU path (Use GPU off)"));
		}
	}
	InputTex = MakeTexture(IW, IH);
	ModelTex = MakeTexture(OW, OH);
	NativeTex = MakeTexture(OW, OH);

	HideDebugDrawing();
	if (bPerception && Gpu.IsValid() && Gpu->SegInstance.IsValid())
	{
		MaskW = OW / 2;
		MaskH = OH / 2;
		LoadEgoMask();
		UE_LOG(LogDrivingRL, Display, TEXT("LiveUpscaler: perception on (%dx%d class mask, LiDAR %d beams)"), MaskW, MaskH, Camera.LidarChannels);
	}
	UE_LOG(LogDrivingRL, Display, TEXT("LiveUpscaler: %s on %s (%s), camera on %s, %dx%d -> %dx%d"),
		*FPaths::GetCleanFilename(File), *RuntimeName, bGPU ? TEXT("GPU path, RDG") : TEXT("CPU path, RunSync"), *Car->GetName(), IW, IH, OW, OH);
	return true;
}

bool ADrivingLiveUpscaler::SetupGPU(const FString& File)
{
	using namespace UE::NNE;
	TArray<uint8> Bytes;
	if (!FFileHelper::LoadFileToArray(Bytes, *File))
	{
		UE_LOG(LogDrivingRL, Error, TEXT("LiveUpscaler: cannot read %s"), *File);
		return false;
	}
	RdgModelData = NewObject<UNNEModelData>(this);
	RdgModelData->Init(TEXT("onnx"), TConstArrayView64<uint8>(Bytes.GetData(), Bytes.Num()));
	TWeakInterfacePtr<INNERuntimeRDG> Runtime = GetRuntime<INNERuntimeRDG>(RuntimeName);
	if (!Runtime.IsValid() || Runtime->CanCreateModelRDG(RdgModelData) != EResultStatus::Ok)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("LiveUpscaler: %s has no RDG interface or cannot create the model (GPU path needs NNERuntimeORTDml on D3D12)"), *RuntimeName);
		return false;
	}
	Gpu = MakeShared<FDrivingUpscalerGpuState>();
	Gpu->Model = Runtime->CreateModelRDG(RdgModelData);
	Gpu->Instance = Gpu->Model.IsValid() ? Gpu->Model->CreateModelInstanceRDG() : nullptr;
	if (!Gpu->Instance.IsValid())
	{
		UE_LOG(LogDrivingRL, Error, TEXT("LiveUpscaler: could not create the RDG model instance"));
		return false;
	}
	Model.InputShapes.Reset();
	for (const FTensorDesc& D : Gpu->Instance->GetInputTensorDescs())
	{
		Gpu->Shapes.Add(FTensorShape::MakeFromSymbolic(D.GetShape()));
		Model.InputShapes.Add(TArray<uint32>(Gpu->Shapes.Last().GetData()));
		Model.InputNames.Add(D.GetName());
	}

	// Phase 6B: segmentation network (optional; the upscaler runs without it).
	if (bSegmentation)
	{
		const FString SegFile = FPaths::IsRelative(SegModelPath) ? FPaths::ConvertRelativePathToFull(FPaths::ProjectDir() / SegModelPath) : SegModelPath;
		TArray<uint8> SegBytes;
		if (!FFileHelper::LoadFileToArray(SegBytes, *SegFile))
		{
			UE_LOG(LogDrivingRL, Warning, TEXT("LiveUpscaler: segmentation model %s not found (ml/seg_export.py): running without segmentation"), *SegFile);
		}
		else
		{
			SegModelData = NewObject<UNNEModelData>(this);
			SegModelData->Init(TEXT("onnx"), TConstArrayView64<uint8>(SegBytes.GetData(), SegBytes.Num()));
			if (Runtime->CanCreateModelRDG(SegModelData) == EResultStatus::Ok)
			{
				Gpu->SegModel = Runtime->CreateModelRDG(SegModelData);
				Gpu->SegInstance = Gpu->SegModel.IsValid() ? Gpu->SegModel->CreateModelInstanceRDG() : nullptr;
			}
			bool bShapeOk = false;
			if (Gpu->SegInstance.IsValid())
			{
				for (const FTensorDesc& D : Gpu->SegInstance->GetInputTensorDescs())
				{
					Gpu->SegShapes.Add(FTensorShape::MakeFromSymbolic(D.GetShape()));
				}
				const TArray<uint32> Expect = { 1u, 3u, (uint32)Camera.Height, (uint32)Camera.Width };
				bShapeOk = Gpu->SegShapes.Num() == 1 && TArray<uint32>(Gpu->SegShapes[0].GetData()) == Expect;
			}
			if (!bShapeOk)
			{
				UE_LOG(LogDrivingRL, Warning, TEXT("LiveUpscaler: segmentation model %s could not be created or doesn't take 1x3x%dx%d: running without segmentation"),
					*FPaths::GetCleanFilename(SegFile), Camera.Height, Camera.Width);
				Gpu->SegInstance.Reset();
				Gpu->SegModel.Reset();
			}
			else
			{
				UE_LOG(LogDrivingRL, Display, TEXT("LiveUpscaler: segmentation %s on the upscaled frame (View = Segmentation)"), *FPaths::GetCleanFilename(SegFile));
			}
		}
	}
	return true;
}

void ADrivingLiveUpscaler::TickGPU(float DeltaSeconds)
{
	const double T0 = FPlatformTime::Seconds();
	UpdateExposure(); // one small readback per second

	// Previous poses of the other cars (for their motion).
	TArray<FDrivingCarMotionGPU> Cars;
	const double RadiusSq = FMath::Square(CarHalf.Size() + 150.0);
	for (TActorIterator<ADrivingPawn> It(GetWorld()); It; ++It)
	{
		if (*It == Car.Get()) continue;
		if (const FTransform* Prev = PrevCars.Find(*It))
		{
			const FTransform Cur = It->GetActorTransform();
			const FVector Centre = Cur.GetLocation() + Cur.GetRotation().GetUpVector() * CarHalf.Z * 0.5;
			Cars.Add({ FMatrix44f(Cur.ToInverseMatrixWithScale()), FMatrix44f(Prev->ToMatrixWithScale()),
				FVector4f(FVector3f(Centre), static_cast<float>(RadiusSq)) });
		}
	}

	// Phase 6C: results of an earlier frame whose class mask has come back; then this frame's LiDAR scan.
	const bool bDoPerception = MaskW > 0;
	if (bDoPerception)
	{
		RunPerception();
		const double TL = FPlatformTime::Seconds();
		TArray<FDrivingLidarPoint> Hits;
		FPerceptionPacket& Packet = Packets.Add(FrameIndex);
		Rig->ScanLidar(Hits, Packet.LidarToWorld);
		Packet.Lidar.Reserve(Hits.Num());
		for (const FDrivingLidarPoint& H : Hits) Packet.Lidar.Add(H.Local);
		Packet.Camera = Rig->GetComponentTransform();
		Packet.Time = GetWorld()->GetTimeSeconds();
		Packets.Remove(FrameIndex - 10); // frames whose mask never came back
		MsLidar = Smooth(MsLidar, static_cast<float>((FPlatformTime::Seconds() - TL) * 1000.0));
	}

	// Render the captures (no readback), then the GPU passes on the render thread, in this order.
	const FVector2D Jitter = Rig->RenderGPU(FrameIndex);
	const FTransform Cam = Rig->GetComponentTransform();
	const FTransform Own = Car->GetActorTransform();
	const bool bTeleported = bHaveHistory && FVector::Dist(Own.GetLocation(), PrevOwn.GetLocation()) > 1000.0;

	FDrivingUpscalerFrameGPU Frame;
	Frame.Size = FIntPoint(IW, IH);
	Frame.Focal = Focal;
	Frame.bHistory = bHaveHistory && !bTeleported && !bPaused;
	Frame.bColorIsSrgbTexture = bInputSrgbEncode;
	Frame.CamToWorld = FMatrix44f(Cam.ToMatrixWithScale());
	Frame.WorldToPrevCam = FMatrix44f(PrevCamera.ToInverseMatrixWithScale());
	Frame.OwnWorldToLocal = FMatrix44f(Own.ToInverseMatrixWithScale());
	Frame.OwnPrevLocalToWorld = FMatrix44f(PrevOwn.ToMatrixWithScale());
	Frame.Cars = MoveTemp(Cars);

	FTextureRenderTargetResource* ColorRes = Rig->GetInputRT()->GameThread_GetRenderTargetResource();
	FTextureRenderTargetResource* DepthRes = Rig->GetDepthRT()->GameThread_GetRenderTargetResource();
	FTextureRenderTargetResource* OutRes = OutputRT->GameThread_GetRenderTargetResource();
	FTextureRenderTargetResource* SegRes = SegRT ? SegRT->GameThread_GetRenderTargetResource() : nullptr;
	const float SegAlpha = SegOpacity;
	const float JitterData[2] = { static_cast<float>(Jitter.X), static_cast<float>(Jitter.Y) };
	const int32 N = IW * IH, M = OW * OH;
	const FIntPoint OutSize(OW, OH);
	const bool bLinearize = bOutputLinearize;

	ENQUEUE_RENDER_COMMAND(DrivingLiveUpscalerGPU)(
		[State = Gpu, Frame = MoveTemp(Frame), ColorRes, DepthRes, OutRes, SegRes, SegAlpha, J0 = JitterData[0], J1 = JitterData[1], N, M, OutSize, bLinearize,
		 bDoPerception, FrameIdx = FrameIndex]
		(FRHICommandListImmediate& RHICmdList) mutable
	{
		using namespace UE::NNE;
		FDrivingUpscalerGpuState& S = *State;
		if (S.bFailed)
		{
			return;
		}
		if (!S.bShapesSet)
		{
			// Must happen on the thread that calls EnqueueRDG.
			if (S.Instance->SetInputTensorShapes(S.Shapes) != EResultStatus::Ok)
			{
				UE_LOG(LogDrivingRL, Error, TEXT("LiveUpscaler: SetInputTensorShapes failed"));
				S.bFailed = true;
				return;
			}
			S.bShapesSet = true;
		}

		FRDGBuilder GraphBuilder(RHICmdList);
		auto Buffer = [&GraphBuilder](TRefCountPtr<FRDGPooledBuffer>& Pooled, int32 Count, const TCHAR* Name) -> FRDGBufferRef
		{
			if (Pooled.IsValid())
			{
				return GraphBuilder.RegisterExternalBuffer(Pooled);
			}
			FRDGBufferDesc Desc = FRDGBufferDesc::CreateBufferDesc(sizeof(float), Count);
			Desc.Usage |= EBufferUsageFlags::UnorderedAccess | EBufferUsageFlags::ShaderResource;
			FRDGBufferRef B = GraphBuilder.CreateBuffer(Desc, Name);
			AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(B, PF_R32_FLOAT), 0u); // no garbage (NaN) in a first history
			Pooled = GraphBuilder.ConvertToExternalBuffer(B);
			return B;
		};
		const int32 Cur = S.Cur;
		FRDGBufferRef Inp = Buffer(S.Inp, 3 * N, TEXT("Upscaler.Input"));
		FRDGBufferRef DepthCur = Buffer(S.Depth[Cur], N, TEXT("Upscaler.Depth"));
		FRDGBufferRef DepthPrev = Buffer(S.Depth[1 - Cur], N, TEXT("Upscaler.Depth"));
		FRDGBufferRef Motion = Buffer(S.Motion, 2 * N, TEXT("Upscaler.Motion"));
		FRDGBufferRef Valid = Buffer(S.Valid, N, TEXT("Upscaler.Valid"));
		FRDGBufferRef Prev = Buffer(S.Out[1 - Cur], 3 * M, TEXT("Upscaler.Output"));
		FRDGBufferRef Out = Buffer(S.Out[Cur], 3 * M, TEXT("Upscaler.Output"));

		FRDGBufferDesc JitterDesc = FRDGBufferDesc::CreateBufferDesc(sizeof(float), 2);
		JitterDesc.Usage |= EBufferUsageFlags::UnorderedAccess | EBufferUsageFlags::ShaderResource;
		FRDGBufferRef JitterBuf = GraphBuilder.CreateBuffer(JitterDesc, TEXT("Upscaler.Jitter"));
		const float JitterValues[2] = { J0, J1 };
		GraphBuilder.QueueBufferUpload(JitterBuf, JitterValues, sizeof(JitterValues)); // copied by RDG

		Frame.Color = RegisterExternalTexture(GraphBuilder, ColorRes->GetRenderTargetTexture(), TEXT("Upscaler.Color"));
		Frame.Depth = RegisterExternalTexture(GraphBuilder, DepthRes->GetRenderTargetTexture(), TEXT("Upscaler.DepthTex"));
		FRDGTextureRef OutTex = RegisterExternalTexture(GraphBuilder, OutRes->GetRenderTargetTexture(), TEXT("Upscaler.OutTex"));

		AddUpscalerInputPasses(GraphBuilder, Frame, Inp, DepthCur, DepthPrev, Motion, Valid);
		const FTensorBindingRDG Inputs[] = { { Inp }, { DepthCur }, { Motion }, { Valid }, { JitterBuf }, { Prev } };
		const FTensorBindingRDG Output{ Out };
		if (S.Instance->EnqueueRDG(GraphBuilder, Inputs, MakeArrayView(&Output, 1)) != EResultStatus::Ok)
		{
			UE_LOG(LogDrivingRL, Error, TEXT("LiveUpscaler: EnqueueRDG failed"));
			S.bFailed = true;
		}
		AddUpscalerOutputPass(GraphBuilder, Out, OutTex, OutSize, bLinearize);

		// Phase 6B: segmentation reads the upscaler's output buffer directly (planar RGB, 1x3xHxW).
		if (S.SegInstance.IsValid() && !S.bSegFailed && SegRes)
		{
			if (!S.bSegShapesSet)
			{
				S.bSegFailed = S.SegInstance->SetInputTensorShapes(S.SegShapes) != EResultStatus::Ok;
				S.bSegShapesSet = true;
			}
			if (!S.bSegFailed)
			{
				FRDGBufferRef Classes = Buffer(S.Classes, M, TEXT("Segmentation.Classes"));
				const FTensorBindingRDG SegIn{ Out };
				const FTensorBindingRDG SegOut{ Classes };
				if (S.SegInstance->EnqueueRDG(GraphBuilder, MakeArrayView(&SegIn, 1), MakeArrayView(&SegOut, 1)) != EResultStatus::Ok)
				{
					UE_LOG(LogDrivingRL, Error, TEXT("LiveUpscaler: segmentation EnqueueRDG failed"));
					S.bSegFailed = true;
				}
				else
				{
					FRDGTextureRef SegTex = RegisterExternalTexture(GraphBuilder, SegRes->GetRenderTargetTexture(), TEXT("Segmentation.Tex"));
					AddSegOverlayPass(GraphBuilder, Out, Classes, SegTex, OutSize, bLinearize, SegAlpha);

					// Phase 6C: pack the classes into a half-resolution byte mask and start copying it to the CPU.
					const int32 Slot = FrameIdx % 3;
					if (bDoPerception && S.ReadbackFrame[Slot] < 0)
					{
						const int32 NumUints = (OutSize.X / 2) * (OutSize.Y / 2) / 4;
						FRDGBufferRef PackedBuf = Buffer(S.Packed, NumUints, TEXT("Perception.PackedMask"));
						AddPackMaskPass(GraphBuilder, Classes, PackedBuf, OutSize);
						if (!S.Readback[Slot].IsValid())
						{
							S.Readback[Slot] = MakeUnique<FRHIGPUBufferReadback>(TEXT("Perception.MaskReadback"));
						}
						AddEnqueueCopyPass(GraphBuilder, S.Readback[Slot].Get(), PackedBuf, NumUints * sizeof(uint32));
						S.ReadbackFrame[Slot] = FrameIdx;
					}
				}
			}
		}
		GraphBuilder.Execute();
		S.Cur = 1 - Cur;

		// Phase 6C: hand finished readbacks (from this or earlier frames) to the game thread.
		const uint32 MaskBytes = (OutSize.X / 2) * (OutSize.Y / 2);
		for (int32 k = 0; k < 3; ++k)
		{
			if (S.ReadbackFrame[k] >= 0 && S.Readback[k].IsValid() && S.Readback[k]->IsReady())
			{
				const uint8* Data = static_cast<const uint8*>(S.Readback[k]->Lock(MaskBytes));
				{
					FScopeLock Lock(&S.MaskLock);
					if (S.ReadbackFrame[k] > S.LatestFrame)
					{
						S.LatestMask.SetNumUninitialized(MaskBytes);
						FMemory::Memcpy(S.LatestMask.GetData(), Data, MaskBytes);
						S.LatestFrame = S.ReadbackFrame[k];
					}
				}
				S.Readback[k]->Unlock();
				S.ReadbackFrame[k] = -1;
			}
		}
	});

	// Remember this frame for the next one.
	PrevCamera = Cam;
	PrevOwn = Own;
	PrevCars.Reset();
	for (TActorIterator<ADrivingPawn> It(GetWorld()); It; ++It)
	{
		PrevCars.Add(*It, It->GetActorTransform());
	}
	bHaveHistory = !bPaused;
	++FrameIndex;

	MsGameThread = Smooth(MsGameThread, static_cast<float>((FPlatformTime::Seconds() - T0) * 1000.0));
	MsFrame = Smooth(MsFrame, DeltaSeconds * 1000.0f);
	const double Now = FPlatformTime::Seconds();
	if (Now - LastLogTime > 5.0)
	{
		LastLogTime = Now;
		UE_LOG(LogDrivingRL, Display, TEXT("LiveUpscaler (GPU): game thread %.1f ms | frame %.1f ms (%.0f fps) | exposure %+.1f stops | GPU cost: console 'stat gpu' -> Driving upscaler + FModelInstanceORTDmlRDG"),
			MsGameThread, MsFrame, MsFrame > 0 ? 1000.0f / MsFrame : 0.0f, Stops);
		if (MaskW > 0)
		{
			int32 NumPerceivedCars = 0;
			for (const FDrivingPerceivedObject& O : PerceptionOut.Objects) NumPerceivedCars += O.Class == DrivingSeg::Car;
			UE_LOG(LogDrivingRL, Display, TEXT("LiveUpscaler perception: %d cars, %d objects (%d detections this frame), %d visible LiDAR points | LiDAR %.1f ms, fusion %.1f ms | result is %d frames old"),
				NumPerceivedCars, PerceptionOut.Objects.Num(), PerceptionOut.Detections, PerceptionOut.VisiblePoints, MsLidar, MsPerception, FrameIndex - 1 - PerceptionOut.Frame);
		}
	}
}

void ADrivingLiveUpscaler::HideDebugDrawing()
{
	for (TActorIterator<AActor> It(GetWorld()); It; ++It)
	{
		TArray<URaySensorComponent*> Sensors;
		It->GetComponents(Sensors);
		for (URaySensorComponent* Sensor : Sensors)
		{
			Sensor->bDrawDebug = false;
		}
	}
}

void ADrivingLiveUpscaler::UpdateExposure()
{
	const double Now = GetWorld()->GetTimeSeconds();
	if (LastExposureTime >= 0.0 && Now - LastExposureTime < ExposureIntervalSeconds)
	{
		return;
	}
	LastExposureTime = Now;
	Rig->SetExposure(Stops);
	const float L = Rig->MeasureLogAverageLuminance();
	// Half a correction per update: adapts within a few seconds, no sudden jumps in the history.
	Stops = FMath::Clamp(Stops + 0.5f * FMath::Clamp(FMath::Log2(ExposureTargetLuminance / FMath::Max(L, 1e-4f)), -3.0f, 3.0f), -6.0f, 8.0f);
	Rig->SetExposure(Stops);
}

void ADrivingLiveUpscaler::ComputeMotion(const FTransform& Cam, const FTransform& PrevCam)
{
	// Same maths as ml/drivedata.py motion_vectors(), in world space: unproject with depth, follow the
	// static world / the car the point belongs to / our own car, project into the previous camera.
	const FTransform Own = Car->GetActorTransform();
	struct FCarMotion { FTransform Cur, Prev; FVector Centre; };
	TArray<FCarMotion> Others;
	for (const TPair<FTransform, FTransform>& P : CarPoses)
	{
		Others.Add({ P.Key, P.Value, P.Key.GetLocation() + P.Key.GetRotation().GetUpVector() * CarHalf.Z * 0.5f });
	}
	const double BroadRadiusSq = FMath::Square(CarHalf.Size() + 150.0);
	const float HalfW = IW * 0.5f, HalfH = IH * 0.5f;
	const int32 N = IW * IH;

	ParallelFor(IH, [&](int32 Y)
	{
		for (int32 X = 0; X < IW; ++X)
		{
			const int32 i = Y * IW + X;
			const float D = InDepth[i];
			const float U = X + 0.5f, V = Y + 0.5f;
			const FVector P(D, (U - HalfW) * D / Focal, -(V - HalfH) * D / Focal);
			const FVector World = Cam.TransformPosition(P);

			FVector PrevWorld = World;
			if (InsideCar(Own.InverseTransformPosition(World)))
			{
				PrevWorld = PrevOwn.TransformPosition(Own.InverseTransformPosition(World));
			}
			else
			{
				for (const FCarMotion& C : Others)
				{
					if (FVector::DistSquared(World, C.Centre) > BroadRadiusSq) continue;
					const FVector L = C.Cur.InverseTransformPosition(World);
					if (InsideCar(L))
					{
						PrevWorld = C.Prev.TransformPosition(L);
						break;
					}
				}
			}

			const FVector Pp = PrevCam.InverseTransformPosition(PrevWorld);
			const float Xp = FMath::Max(static_cast<float>(Pp.X), 1e-3f);
			const float Up = HalfW + Focal * static_cast<float>(Pp.Y) / Xp;
			const float Vp = HalfH - Focal * static_cast<float>(Pp.Z) / Xp;
			bool bValid = Pp.X > 1.0 && Up >= 0.0f && Up < IW && Vp >= 0.0f && Vp < IH;
			if (bValid)
			{
				const float Seen = PrevDepth[FMath::Clamp((int32)Vp, 0, IH - 1) * IW + FMath::Clamp((int32)Up, 0, IW - 1)];
				bValid = D >= SkyDepthCm ? Seen >= SkyDepthCm : FMath::Abs(Seen - Xp) <= 0.05f * Xp + 20.0f;
			}
			InMotion[i] = bValid ? Up - U : 0.0f;
			InMotion[N + i] = bValid ? Vp - V : 0.0f;
			InValid[i] = bValid ? 1.0f : 0.0f;
		}
	});
}

void ADrivingLiveUpscaler::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);
	if (bFailed)
	{
		return;
	}
	if (!bReady)
	{
		if (GetWorld()->GetTimeSeconds() - StartTime < WarmupSeconds)
		{
			return;
		}
		bReady = Setup();
		if (!bReady)
		{
			return;
		}
	}
	if (!Car.IsValid() || !Rig)
	{
		return;
	}
	if (bGPU)
	{
		TickGPU(DeltaSeconds);
		return;
	}
	const double T0 = FPlatformTime::Seconds();

	// 1. Render the low-res jittered frame and depth.
	UpdateExposure();
	FDrivingCapturedFrame Frame;
	Rig->CaptureFrame(FrameIndex, Frame);
	const int32 N = IW * IH;
	if (Frame.Input.Num() != N || Frame.Depth.Num() != N)
	{
		return;
	}
	ParallelFor(IH, [&](int32 Y)
	{
		for (int32 i = Y * IW, End = i + IW; i < End; ++i)
		{
			InInput[i] = Frame.Input[i].R / 255.0f;
			InInput[N + i] = Frame.Input[i].G / 255.0f;
			InInput[2 * N + i] = Frame.Input[i].B / 255.0f;
			InDepth[i] = Frame.Depth[i].GetFloat();
		}
	});
	InJitter[0] = static_cast<float>(Frame.JitterPixels.X);
	InJitter[1] = static_cast<float>(Frame.JitterPixels.Y);
	const double T1 = FPlatformTime::Seconds();

	// 2. Motion vectors from the previous frame (history is reset after a respawn or when paused).
	CarPoses.Reset();
	for (TActorIterator<ADrivingPawn> It(GetWorld()); It; ++It)
	{
		if (*It == Car.Get()) continue;
		if (const FTransform* Prev = PrevCars.Find(*It))
		{
			CarPoses.Add({ It->GetActorTransform(), *Prev });
		}
	}
	const bool bTeleported = bHaveHistory && FVector::Dist(Car->GetActorLocation(), PrevOwn.GetLocation()) > 1000.0f;
	if (bHaveHistory && !bTeleported && !bPaused)
	{
		ComputeMotion(Frame.CameraTransform, PrevCamera);
	}
	else
	{
		FMemory::Memzero(InMotion.GetData(), InMotion.Num() * sizeof(float));
		FMemory::Memzero(InValid.GetData(), InValid.Num() * sizeof(float));
	}
	const double T2 = FPlatformTime::Seconds();

	// 3. The model.
	const bool bOk = Model.Run({ InInput.GetData(), InDepth.GetData(), InMotion.GetData(), InValid.GetData(), InJitter.GetData(), InPrev.GetData() }, Out.GetData());
	const double T3 = FPlatformTime::Seconds();
	if (!bOk)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("LiveUpscaler: model run failed"));
		bFailed = true;
		return;
	}
	Swap(InPrev, Out); // this output is the next frame's history

	// 4. Display (and record).
	const int32 M = OW * OH;
	TArray<FColor> ModelPixels;
	ModelPixels.SetNumUninitialized(M);
	ParallelFor(OH, [&](int32 Y)
	{
		auto To8 = [](float V) { return static_cast<uint8>(FMath::Clamp(FMath::RoundToInt(V * 255.0f), 0, 255)); };
		for (int32 i = Y * OW, End = i + OW; i < End; ++i)
		{
			ModelPixels[i] = FColor(To8(InPrev[i]), To8(InPrev[M + i]), To8(InPrev[2 * M + i]), 255);
		}
	});
	UploadTexture(ModelTex, ModelPixels, OW, OH);
	UploadTexture(InputTex, Frame.Input, IW, IH);
	if (bCaptureNative)
	{
		UploadTexture(NativeTex, Frame.Target, OW, OH);
	}
	if (bRecordFrames && RecordDir.IsEmpty())
	{
		// Created when recording is switched on, also in the middle of a session.
		RecordDir = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("LiveUpscaler") / FDateTime::Now().ToString(TEXT("%Y%m%d_%H%M%S")));
		IFileManager::Get().MakeDirectory(*RecordDir, true);
		Recorded = 0;
		UE_LOG(LogDrivingRL, Display, TEXT("LiveUpscaler: recording to %s"), *RecordDir);
	}
	else if (!bRecordFrames && !RecordDir.IsEmpty())
	{
		UE_LOG(LogDrivingRL, Display, TEXT("LiveUpscaler: recorded %d frames to %s"), Recorded, *RecordDir);
		RecordDir.Reset(); // switching it on again starts a new folder
	}
	if (bRecordFrames && Recorded < MaxRecordedFrames)
	{
		WriteFrame(Frame.Input, IW, IH, FString::Printf(TEXT("input_%05d.png"), Recorded));
		WriteFrame(ModelPixels, OW, OH, FString::Printf(TEXT("model_%05d.png"), Recorded));
		if (bCaptureNative)
		{
			WriteFrame(Frame.Target, OW, OH, FString::Printf(TEXT("native_%05d.png"), Recorded));
		}
		++Recorded;
	}
	const double T4 = FPlatformTime::Seconds();

	// Remember this frame for the next one.
	PrevDepth = InDepth;
	PrevCamera = Frame.CameraTransform;
	PrevOwn = Car->GetActorTransform();
	PrevCars.Reset();
	for (TActorIterator<ADrivingPawn> It(GetWorld()); It; ++It)
	{
		PrevCars.Add(*It, It->GetActorTransform());
	}
	bHaveHistory = !bPaused;
	++FrameIndex;

	MsCapture = Smooth(MsCapture, static_cast<float>((T1 - T0) * 1000.0));
	MsMotion = Smooth(MsMotion, static_cast<float>((T2 - T1) * 1000.0));
	MsModel = Smooth(MsModel, static_cast<float>((T3 - T2) * 1000.0));
	MsDisplay = Smooth(MsDisplay, static_cast<float>((T4 - T3) * 1000.0));
	MsFrame = Smooth(MsFrame, DeltaSeconds * 1000.0f);
	if (T4 - LastLogTime > 5.0)
	{
		LastLogTime = T4;
		UE_LOG(LogDrivingRL, Display, TEXT("LiveUpscaler: capture %.1f ms, motion %.1f ms, model %.1f ms, display %.1f ms | frame %.1f ms | exposure %+.1f stops"),
			MsCapture, MsMotion, MsModel, MsDisplay, MsFrame, Stops);
	}
}

void ADrivingLiveUpscaler::WriteFrame(const TArray<FColor>& Pixels, int32 W, int32 H, const FString& Name)
{
	const FString File = RecordDir / Name;
	PendingWrites->Increment();
	TSharedPtr<FThreadSafeCounter> Counter = PendingWrites;
	AsyncTask(ENamedThreads::AnyBackgroundThreadNormalTask, [File, Pixels, W, H, Counter]()
	{
		IImageWrapperModule& Module = FModuleManager::GetModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
		TSharedPtr<IImageWrapper> Png = Module.CreateImageWrapper(EImageFormat::PNG);
		if (Png.IsValid() && Png->SetRaw(Pixels.GetData(), Pixels.Num() * sizeof(FColor), W, H, ERGBFormat::BGRA, 8))
		{
			const TArray64<uint8>& Data = Png->GetCompressed();
			FFileHelper::SaveArrayToFile(TArrayView64<const uint8>(Data.GetData(), Data.Num()), *File);
		}
		Counter->Decrement();
	});
}

void ADrivingLiveUpscaler::DrawOverlay(UCanvas* Canvas, APlayerController* PC)
{
	if (!Canvas || !bReady || (!ModelTex && !OutputRT))
	{
		return;
	}
	const float CW = Canvas->ClipX, CH = Canvas->ClipY;
	auto DrawImage = [Canvas](UTexture* Tex, float X, float Y, float W, float H)
	{
		if (!Tex || !Tex->GetResource()) return;
		FCanvasTileItem Tile(FVector2D(X, Y), Tex->GetResource(), FVector2D(W, H), FLinearColor::White);
		Tile.BlendMode = SE_BLEND_Opaque;
		Canvas->DrawItem(Tile);
	};
	auto Label = [Canvas](const FString& Text, float X, float Y)
	{
		FCanvasTextItem Item(FVector2D(X, Y), FText::FromString(Text), GEngine->GetMediumFont(), FLinearColor::White);
		Item.EnableShadow(FLinearColor::Black);
		Canvas->DrawItem(Item);
	};

	// Black background, then the images at 16:9.
	FCanvasTileItem Back(FVector2D(0, 0), FVector2D(CW, CH), FLinearColor::Black);
	Canvas->DrawItem(Back);
	UTexture* InTex = bGPU && Rig ? static_cast<UTexture*>(Rig->GetInputRT()) : static_cast<UTexture*>(InputTex.Get());
	UTexture* OutTex = bGPU ? static_cast<UTexture*>(OutputRT.Get()) : static_cast<UTexture*>(ModelTex.Get());
	UTexture* NatTex = bGPU && Rig ? static_cast<UTexture*>(Rig->GetTargetRT()) : static_cast<UTexture*>(NativeTex.Get());
	if (View == EDrivingUpscalerView::SideBySide)
	{
		const float W = CW * 0.5f, H = W * OH / OW, Y = (CH - H) * 0.5f;
		DrawImage(InTex, 0, Y, W, H);
		DrawImage(OutTex, W, Y, W, H);
		Label(FString::Printf(TEXT("Input %dx%d (bilinear)"), IW, IH), 10, Y + 8);
		Label(FString::Printf(TEXT("Neural upscaler %dx%d"), OW, OH), W + 10, Y + 8);
	}
	else
	{
		UTexture* Tex = View == EDrivingUpscalerView::Model ? OutTex : View == EDrivingUpscalerView::Input ? InTex
			: View == EDrivingUpscalerView::Segmentation ? (SegRT ? static_cast<UTexture*>(SegRT.Get()) : OutTex) : NatTex;
		const float H = FMath::Min(CH, CW * OH / OW), W = H * OW / OH;
		DrawImage(Tex, (CW - W) * 0.5f, (CH - H) * 0.5f, W, H);
		const TCHAR* Names[] = { TEXT(""), TEXT("Neural upscaler"), TEXT("Input (bilinear)"), TEXT("Native (supersampled)"),
			SegRT ? TEXT("Segmentation on the upscaled frame: road purple, car red, obstacle yellow") : TEXT("Segmentation off (see Output Log)") };
		Label(Names[(int32)View], (CW - W) * 0.5f + 10, (CH - H) * 0.5f + 8);
	}
	if (bShowPerception && PerceptionOut.Frame >= 0)
	{
		DrawPerception(Canvas);
	}
	if (bShowTimings && bGPU)
	{
		Label(FString::Printf(TEXT("%s, GPU path (RDG) | game thread %.1f ms | frame %.1f ms (%.0f fps) | GPU passes: 'stat gpu'"),
			*RuntimeName, MsGameThread, MsFrame, MsFrame > 0 ? 1000.0f / MsFrame : 0.0f), 10, CH - 30);
	}
	else if (bShowTimings)
	{
		Label(FString::Printf(TEXT("%s | capture %.1f ms  motion %.1f ms  model %.1f ms  display %.1f ms | frame %.1f ms (%.0f fps)%s"),
			*RuntimeName, MsCapture, MsMotion, MsModel, MsDisplay, MsFrame, MsFrame > 0 ? 1000.0f / MsFrame : 0.0f,
			bRecordFrames ? *FString::Printf(TEXT(" | recorded %d"), Recorded) : TEXT("")), 10, CH - 30);
	}
}

// ---------------------------------------------------------------- Phase 6C: perception

void ADrivingLiveUpscaler::LoadEgoMask()
{
	EgoMask.Init(false, MaskW * MaskH);
	const FString File = FPaths::IsRelative(EgoMaskPath) ? FPaths::ConvertRelativePathToFull(FPaths::ProjectDir() / EgoMaskPath) : EgoMaskPath;
	TArray<uint8> Bytes;
	IImageWrapperModule& Module = FModuleManager::LoadModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
	TSharedPtr<IImageWrapper> Png = Module.CreateImageWrapper(EImageFormat::PNG);
	TArray64<uint8> Raw;
	if (!FFileHelper::LoadFileToArray(Bytes, *File) || !Png.IsValid() || !Png->SetCompressed(Bytes.GetData(), Bytes.Num())
		|| !Png->GetRaw(ERGBFormat::Gray, 8, Raw) || Png->GetWidth() != MaskW * 2 || Png->GetHeight() != MaskH * 2)
	{
		UE_LOG(LogDrivingRL, Warning, TEXT("LiveUpscaler: no ego mask %s (or not %dx%d): the own bonnet's pixels will be used too"), *File, MaskW * 2, MaskH * 2);
		return;
	}
	const int32 FW = MaskW * 2;
	int32 Count = 0;
	for (int32 y = 0; y < MaskH; ++y)
	{
		for (int32 x = 0; x < MaskW; ++x)
		{
			const int32 i = (2 * y) * FW + 2 * x;
			const bool bEgo = Raw[i] > 127 || Raw[i + 1] > 127 || Raw[i + FW] > 127 || Raw[i + FW + 1] > 127;
			EgoMask[y * MaskW + x] = bEgo;
			Count += bEgo;
		}
	}
	UE_LOG(LogDrivingRL, Display, TEXT("LiveUpscaler: ego mask %s (%.1f%% of the image)"), *FPaths::GetCleanFilename(File), 100.0f * Count / (MaskW * MaskH));
}

void ADrivingLiveUpscaler::RunPerception()
{
	if (!Gpu.IsValid())
	{
		return;
	}
	TArray<uint8> Mask;
	int32 MaskFrame = -1;
	{
		FScopeLock Lock(&Gpu->MaskLock);
		if (Gpu->LatestFrame > ProcessedFrame)
		{
			Mask = Gpu->LatestMask;
			MaskFrame = Gpu->LatestFrame;
		}
	}
	if (MaskFrame < 0 || Mask.Num() != MaskW * MaskH)
	{
		return;
	}
	ProcessedFrame = MaskFrame;
	const FPerceptionPacket* Packet = Packets.Find(MaskFrame);
	if (Packet)
	{
		FDrivingPerceptionInput In;
		In.Mask = Mask.GetData();
		In.MaskW = MaskW;
		In.MaskH = MaskH;
		In.Focal = 0.5f * MaskW / FMath::Tan(FMath::DegreesToRadians(Camera.FOV) * 0.5f);
		In.Ego = EgoMask.Num() == MaskW * MaskH ? &EgoMask : nullptr;
		In.CameraToWorld = Packet->Camera;
		In.LidarToWorld = Packet->LidarToWorld;
		In.Lidar = &Packet->Lidar;
		In.Time = Packet->Time;
		Perception.Process(In, PerceptionOut);
		PerceptionOut.Frame = MaskFrame;
		MsPerception = Smooth(MsPerception, PerceptionOut.Ms);
	}
	// Drop this frame's packet and anything older.
	for (auto It = Packets.CreateIterator(); It; ++It)
	{
		if (It.Key() <= MaskFrame) It.RemoveCurrent();
	}
}

void ADrivingLiveUpscaler::DrawPerception(UCanvas* Canvas)
{
	// Top-down map, bottom right: forward = up, 60 m tall. Road-edge rays white, cars red, obstacles yellow.
	const float Size = FMath::Min(Canvas->ClipY * 0.45f, 360.0f);
	const float X0 = Canvas->ClipX - Size - 20.0f, Y0 = Canvas->ClipY - Size - 50.0f;
	const float Scale = Size / DrivingRoadRays::MaxRange; // px per cm
	const FVector2D Origin(X0 + Size * 0.5f, Y0 + Size);
	auto ToScreen = [&](float Fwd, float Right) { return Origin + FVector2D(Right * Scale, -Fwd * Scale); };

	FCanvasTileItem Back(FVector2D(X0, Y0), FVector2D(Size, Size), FLinearColor(0.0f, 0.0f, 0.0f, 0.6f));
	Back.BlendMode = SE_BLEND_Translucent;
	Canvas->DrawItem(Back);

	const FDrivingPerceptionOutput& P = PerceptionOut;
	for (int32 i = 0; i < P.RoadRays.Num(); ++i)
	{
		const float A = FMath::DegreesToRadians(P.RayAnglesDeg[i]);
		FCanvasLineItem Line(ToScreen(0, 0), ToScreen(P.RoadRays[i] * FMath::Cos(A), P.RoadRays[i] * FMath::Sin(A)));
		Line.SetColor(FLinearColor(0.75f, 0.55f, 1.0f, 1.0f));
		Canvas->DrawItem(Line);
	}
	for (const FDrivingPerceivedObject& O : P.Objects)
	{
		const bool bCar = O.Class == DrivingSeg::Car;
		const FVector2D Half = bCar ? FVector2D(95.0f, 230.0f) * Scale : FVector2D(30.0f, 30.0f) * Scale; // (right, forward) in px
		const FVector2D C = ToScreen(static_cast<float>(O.Local.X), static_cast<float>(O.Local.Y));
		FCanvasBoxItem Box(C - FVector2D(FMath::Max(Half.X, 3.0f), FMath::Max(Half.Y, 3.0f)), FVector2D(FMath::Max(2 * Half.X, 6.0f), FMath::Max(2 * Half.Y, 6.0f)));
		Box.SetColor(bCar ? FLinearColor(1.0f, 0.2f, 0.2f) : FLinearColor(1.0f, 0.85f, 0.0f));
		Box.LineThickness = O.bCoasting ? 1.0f : 2.0f;
		Canvas->DrawItem(Box);
		if (bCar)
		{
			FCanvasTextItem T(C + FVector2D(8, -8), FText::FromString(FString::Printf(TEXT("#%d %.0fm"), O.TrackId, O.Nearest / 100.0f)),
				GEngine->GetSmallFont(), FLinearColor::White);
			Canvas->DrawItem(T);
		}
	}
	FCanvasBoxItem Ego(ToScreen(0, 0) - FVector2D(4, 0), FVector2D(8, 10));
	Ego.SetColor(FLinearColor(0.2f, 1.0f, 0.4f));
	Canvas->DrawItem(Ego);

	int32 Cars = 0, Obst = 0;
	for (const FDrivingPerceivedObject& O : P.Objects) (O.Class == DrivingSeg::Car ? Cars : Obst)++;
	FCanvasTextItem Info(FVector2D(X0 + 6, Y0 + 4), FText::FromString(FString::Printf(
		TEXT("Perception: %d cars, %d obstacles | LiDAR %.1f ms, fusion %.1f ms | %d frames behind"),
		Cars, Obst, MsLidar, MsPerception, FrameIndex - 1 - P.Frame)), GEngine->GetSmallFont(), FLinearColor::White);
	Info.EnableShadow(FLinearColor::Black);
	Canvas->DrawItem(Info);
}
