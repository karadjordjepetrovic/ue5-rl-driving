#include "Capture/DrivingCameraRig.h"
#include "DrivingRL.h"

#include "Components/SceneCaptureComponent2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "TextureResource.h"
#include "Math/PerspectiveMatrix.h"
#include "Components/SplineMeshComponent.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "Vehicle/DrivingPawn.h"
#include "Async/ParallelFor.h"

namespace
{
	float Halton(int32 Index, int32 Base)
	{
		float F = 1.0f, R = 0.0f;
		for (int32 I = Index; I > 0; I /= Base)
		{
			F /= Base;
			R += F * (I % Base);
		}
		return R;
	}

	UTextureRenderTarget2D* MakeRenderTarget(UObject* Outer, int32 W, int32 H, EPixelFormat Format, bool bLinear)
	{
		UTextureRenderTarget2D* RT = NewObject<UTextureRenderTarget2D>(Outer);
		RT->ClearColor = FLinearColor::Black;
		RT->InitCustomFormat(W, H, Format, bLinear);
		RT->UpdateResourceImmediate(true);
		return RT;
	}
}

USceneCaptureComponent2D* UDrivingCameraRig::MakeCapture(const TCHAR* Name, UTextureRenderTarget2D* Target, bool bColor, bool bFixExposure, float ExposureStops)
{
	USceneCaptureComponent2D* Capture = NewObject<USceneCaptureComponent2D>(GetOwner(), Name);
	Capture->SetupAttachment(this);
	Capture->RegisterComponent();
	Capture->AttachToComponent(this, FAttachmentTransformRules::SnapToTargetNotIncludingScale);

	Capture->TextureTarget = Target;
	Capture->FOVAngle = Settings.FOV;
	Capture->bCaptureEveryFrame = false;
	Capture->bCaptureOnMovement = false;
	Capture->CaptureSource = bColor ? ESceneCaptureSource::SCS_FinalColorLDR : ESceneCaptureSource::SCS_SceneDepth;

	// Clean, deterministic images: no motion blur, no temporal AA (a capture has no stable history),
	// no spatial AA on the input (the upscaler must learn that) -- the target is anti-aliased by supersampling.
	Capture->ShowFlags.SetMotionBlur(false);
	Capture->ShowFlags.SetTemporalAA(false);
	Capture->ShowFlags.SetAntiAliasing(false);
	if (!bColor)
	{
		// Depth only: skip the expensive sky work (volumetric clouds are traced per capture, with no
		// history to reuse); scene depth doesn't include them anyway.
		Capture->ShowFlags.SetCloud(false);
		Capture->ShowFlags.SetVolumetricFog(false);
		Capture->ShowFlags.SetFog(false);
		Capture->ShowFlags.SetAtmosphere(false);
	}

	Capture->ShowFlags.SetDepthOfField(false);

	if (bColor && bFixExposure)
	{
		// Same fixed exposure for input and target, so they only differ in resolution and sampling.
		ApplyExposure(Capture, ExposureStops);
	}
	return Capture;
}

void UDrivingCameraRig::Setup(const FDrivingCameraSettings& InSettings, bool bFixExposure, float ExposureStops)
{
	Settings = InSettings;
	SetRelativeLocationAndRotation(Settings.Offset, Settings.Rotation);

	const int32 IW = Settings.InputWidth();
	const int32 IH = Settings.InputHeight();

	InputRT = MakeRenderTarget(this, IW, IH, PF_B8G8R8A8, false);
	InputCapture = MakeCapture(*FString::Printf(TEXT("%s_Input"), *Settings.Name.ToString()), InputRT, true, bFixExposure, ExposureStops);

	if (Settings.bCaptureTarget)
	{
		const int32 SS = FMath::Max(1, Settings.Supersample);
		TargetRT = MakeRenderTarget(this, Settings.Width * SS, Settings.Height * SS, PF_B8G8R8A8, false);
		TargetCapture = MakeCapture(*FString::Printf(TEXT("%s_Target"), *Settings.Name.ToString()), TargetRT, true, bFixExposure, ExposureStops);
	}

	if (Settings.bCaptureDepth)
	{
		DepthRT = MakeRenderTarget(this, IW, IH, PF_R32_FLOAT, true);
		DepthCapture = MakeCapture(*FString::Printf(TEXT("%s_Depth"), *Settings.Name.ToString()), DepthRT, false, false, 0.0f);
	}

	if (Settings.bCaptureSegmentation)
	{
		SetupSegmentation();
	}
}

// ---------------------------------------------------------------- Phase 6A: segmentation and LiDAR

namespace
{
	const FName TagRoad(TEXT("Road"));
	const FName TagNotRoad(TEXT("NotRoad"));
	const FName TagObstacle(TEXT("Obstacle"));
	constexpr float SegSkyDepthCm = 60000.0f; // beyond this a pixel is sky / too far to label (same as the Python side)
	constexpr float DrivableMinUpZ = 0.5f;    // surface within 60 degrees of horizontal: road, kerbs, banking (not arches or walls)
}

EDrivingSegClass UDrivingCameraRig::ClassifyComponent(const UPrimitiveComponent* Component)
{
	if (!Component)
	{
		return EDrivingSegClass::Background;
	}
	const AActor* Actor = Component->GetOwner();
	if (Actor && Actor->IsA<ADrivingPawn>())
	{
		return EDrivingSegClass::Car;
	}
	auto Has = [Component, Actor](FName Tag) { return Component->ComponentHasTag(Tag) || (Actor && Actor->ActorHasTag(Tag)); };
	if (Has(TagObstacle))
	{
		return EDrivingSegClass::Obstacle;
	}
	if (Has(TagNotRoad))
	{
		return EDrivingSegClass::Background;
	}
	if (Has(TagRoad) || Component->IsA<USplineMeshComponent>())
	{
		return EDrivingSegClass::Road;
	}
	return EDrivingSegClass::Background;
}

void UDrivingCameraRig::SetupSegmentation()
{
	const int32 W = Settings.Width, H = Settings.Height;
	const FString Name = Settings.Name.ToString();

	SegDepthRT = MakeRenderTarget(this, W, H, PF_R32_FLOAT, true);
	SegDepthCapture = MakeCapture(*FString::Printf(TEXT("%s_SegDepth"), *Name), SegDepthRT, false, false, 0.0f);

	// World-space surface normals (GBuffer), to keep only up-facing parts of road pieces.
	SegNormalRT = MakeRenderTarget(this, W, H, PF_FloatRGBA, true);
	SegNormalCapture = MakeCapture(*FString::Printf(TEXT("%s_SegNormal"), *Name), SegNormalRT, false, false, 0.0f);
	SegNormalCapture->CaptureSource = ESceneCaptureSource::SCS_Normal;

	static const TCHAR* ClassNames[] = { TEXT("Road"), TEXT("Car"), TEXT("Obstacle") };
	for (int32 c = 0; c < 3; ++c)
	{
		UTextureRenderTarget2D* RT = MakeRenderTarget(this, W, H, PF_R32_FLOAT, true);
		USceneCaptureComponent2D* Capture = MakeCapture(*FString::Printf(TEXT("%s_Seg%s"), *Name, ClassNames[c]), RT, false, false, 0.0f);
		Capture->PrimitiveRenderMode = ESceneCapturePrimitiveRenderMode::PRM_UseShowOnlyList;
		SegClassRTs.Add(RT);
		SegClassCaptures.Add(Capture);
	}

	// The road doesn't move: collect its pieces once.
	RoadComponents.Reset();
	TMap<FString, int32> OwnerClasses;
	for (TActorIterator<AActor> It(GetWorld()); It; ++It)
	{
		TArray<UPrimitiveComponent*> Prims;
		It->GetComponents(Prims);
		for (UPrimitiveComponent* Prim : Prims)
		{
			if (ClassifyComponent(Prim) == EDrivingSegClass::Road)
			{
				RoadComponents.Add(Prim);
				OwnerClasses.FindOrAdd(It->GetClass()->GetName())++;
			}
		}
	}
	SegClassCaptures[0]->ShowOnlyComponents = RoadComponents;

	FString Owners;
	for (const TPair<FString, int32>& Pair : OwnerClasses)
	{
		Owners += FString::Printf(TEXT(" %s x%d"), *Pair.Key, Pair.Value);
	}
	if (RoadComponents.Num() == 0)
	{
		UE_LOG(LogDrivingRL, Warning, TEXT("CameraRig %s: no road found for segmentation. Add the tag \"Road\" to the road actor(s) (Details > Actor > Tags)."), *Name);
	}
	else
	{
		UE_LOG(LogDrivingRL, Display, TEXT("CameraRig %s: segmentation road = %d components from:%s"), *Name, RoadComponents.Num(), *Owners);
	}
}

void UDrivingCameraRig::CaptureSegmentation(TArray<uint8>& Out)
{
	const int32 W = Settings.Width, H = Settings.Height, N = W * H;
	const AActor* Self = GetOwner();

	// Cars move and respawn: refresh every frame. Own car excluded (its bonnet is background).
	USceneCaptureComponent2D* CarCapture = SegClassCaptures[1];
	CarCapture->ShowOnlyActors.Reset();
	USceneCaptureComponent2D* ObstacleCapture = SegClassCaptures[2];
	ObstacleCapture->ShowOnlyComponents.Reset();
	for (TActorIterator<AActor> It(GetWorld()); It; ++It)
	{
		AActor* Actor = *It;
		if (Actor == Self)
		{
			continue;
		}
		if (Actor->IsA<ADrivingPawn>())
		{
			CarCapture->ShowOnlyActors.Add(Actor);
			continue;
		}
		if (Actor->ActorHasTag(TagObstacle))
		{
			TArray<UPrimitiveComponent*> Prims;
			Actor->GetComponents(Prims);
			for (UPrimitiveComponent* Prim : Prims)
			{
				ObstacleCapture->ShowOnlyComponents.Add(Prim);
			}
		}
	}

	auto Read = [](USceneCaptureComponent2D* Capture, UTextureRenderTarget2D* RT, TArray<FLinearColor>& Pixels)
	{
		Capture->CaptureScene();
		RT->GameThread_GetRenderTargetResource()->ReadLinearColorPixels(Pixels);
	};

	TArray<FLinearColor> Full;
	Read(SegDepthCapture, SegDepthRT, Full);
	Out.SetNumZeroed(N);
	if (Full.Num() != N)
	{
		Out.Reset();
		return;
	}

	// Up component of the world normal per pixel. The capture may store normals raw (-1..1) or encoded
	// (0..1 = n * 0.5 + 0.5): pick whichever gives unit-length vectors.
	TArray<float> UpZ;
	{
		TArray<FLinearColor> Normals;
		Read(SegNormalCapture, SegNormalRT, Normals);
		if (Normals.Num() == N)
		{
			double RawErr = 0.0, EncErr = 0.0;
			for (int32 i = 0; i < N; i += 97)
			{
				const FVector Raw(Normals[i].R, Normals[i].G, Normals[i].B);
				RawErr += FMath::Abs(Raw.Size() - 1.0);
				EncErr += FMath::Abs((Raw * 2.0 - FVector::OneVector).Size() - 1.0);
			}
			const bool bEncoded = EncErr < RawErr;
			UpZ.SetNumUninitialized(N);
			for (int32 i = 0; i < N; ++i)
			{
				UpZ[i] = bEncoded ? Normals[i].B * 2.0f - 1.0f : Normals[i].B;
			}
		}
	}

	// Lower priority first: road, then obstacles and cars drawn over it.
	const bool bHasClass[3] = { RoadComponents.Num() > 0, ObstacleCapture->ShowOnlyComponents.Num() > 0, CarCapture->ShowOnlyActors.Num() > 0 };
	const int32 Order[3] = { 0, 2, 1 }; // capture index: road, obstacle, car
	TArray<FLinearColor> Only;
	for (int32 k = 0; k < 3; ++k)
	{
		const int32 c = Order[k];
		if (!bHasClass[k])
		{
			continue;
		}
		Read(SegClassCaptures[c], SegClassRTs[c], Only);
		if (Only.Num() != N)
		{
			continue;
		}
		const uint8 Value = static_cast<uint8>(c + 1);
		const bool bRoad = c == 0;
		for (int32 i = 0; i < N; ++i)
		{
			const float D = Full[i].R;
			// The class is what the full scene shows here if its own depth matches (it isn't hidden behind something).
			if (D < SegSkyDepthCm && FMath::Abs(Only[i].R - D) <= 2.0f + 0.003f * D
				// Road pieces include more than the driving surface (tunnel arches, walls): keep up-facing surfaces only.
				&& (!bRoad || UpZ.Num() != N || UpZ[i] >= DrivableMinUpZ))
			{
				Out[i] = Value;
			}
		}
	}
}


void UDrivingCameraRig::ScanLidar(TArray<FDrivingLidarPoint>& Out, FTransform& OutLidarToWorld) const
{
	Out.Reset();
	const USceneComponent* CarRoot = GetAttachParent();
	const AActor* Self = GetOwner();
	if (!CarRoot || !GetWorld())
	{
		return;
	}
	FTransform CarToWorld = CarRoot->GetComponentTransform();
	CarToWorld.SetScale3D(FVector::OneVector);
	OutLidarToWorld = FTransform(FQuat::Identity, Settings.LidarOffset) * CarToWorld;

	const float HalfAz = Settings.LidarAzimuthHalfDeg > 0.0f ? Settings.LidarAzimuthHalfDeg : Settings.FOV * 0.5f + 5.0f;
	const float Step = FMath::Max(0.05f, Settings.LidarAzimuthStepDeg);
	const int32 NumAz = FMath::FloorToInt(2.0f * HalfAz / Step) + 1;
	const int32 NumCh = FMath::Max(1, Settings.LidarChannels);

	FCollisionQueryParams Params(SCENE_QUERY_STAT(DrivingLidar), true /* complex: exact road surface */, Self);
	const FVector Origin = OutLidarToWorld.GetLocation();
	UWorld* World = GetWorld();

	// One beam (channel) per task: scene queries only read the physics scene, so they can run in parallel.
	TArray<TArray<FDrivingLidarPoint>> PerChannel;
	PerChannel.SetNum(NumCh);
	ParallelFor(NumCh, [&](int32 ch)
	{
		TArray<FDrivingLidarPoint>& ChOut = PerChannel[ch];
		ChOut.Reserve(NumAz);
		const float Elev = NumCh == 1 ? Settings.LidarLowerDeg
			: FMath::Lerp(Settings.LidarLowerDeg, Settings.LidarUpperDeg, static_cast<float>(ch) / (NumCh - 1));
		const float CE = FMath::Cos(FMath::DegreesToRadians(Elev)), SE = FMath::Sin(FMath::DegreesToRadians(Elev));
		for (int32 a = 0; a < NumAz; ++a)
		{
			const float Az = FMath::DegreesToRadians(-HalfAz + a * Step); // + = right
			const FVector LocalDir(CE * FMath::Cos(Az), CE * FMath::Sin(Az), SE);
			const FVector End = Origin + OutLidarToWorld.TransformVectorNoScale(LocalDir) * Settings.LidarRange;

			FHitResult Hit;
			if (World->LineTraceSingleByChannel(Hit, Origin, End, ECC_Visibility, Params))
			{
				FDrivingLidarPoint& P = ChOut.AddDefaulted_GetRef();
				P.Local = FVector3f(OutLidarToWorld.InverseTransformPositionNoScale(Hit.ImpactPoint));
				P.Class = static_cast<uint8>(ClassifyComponent(Hit.GetComponent()));
				// Same rule as the mask: road pieces count as road only where the surface faces up (not tunnel arches or walls).
				if (P.Class == static_cast<uint8>(EDrivingSegClass::Road) && Hit.ImpactNormal.Z < DrivableMinUpZ)
				{
					P.Class = static_cast<uint8>(EDrivingSegClass::Background);
				}
				P.Actor = Hit.GetActor();
			}
		}
	});
	Out.Reserve(NumAz * NumCh);
	for (const TArray<FDrivingLidarPoint>& ChOut : PerChannel)
	{
		Out.Append(ChOut);
	}
}

void UDrivingCameraRig::ApplyExposure(USceneCaptureComponent2D* Capture, float Stops)
{
	// Engine exposure settings (auto exposure clamped, or manual bias) had no reliable effect in scene
	// captures: the per-sequence search ran to its limits. So exposure is pinned to a fixed manual value and
	// brightness is set with the colour-grading gain instead, which is applied in linear light before the
	// tone curve, immediately and identically in every capture. Gain = 2^Stops (0 = engine default).
	FPostProcessSettings& PP = Capture->PostProcessSettings;
	PP.bOverride_AutoExposureMethod = true;
	PP.AutoExposureMethod = EAutoExposureMethod::AEM_Manual;
	PP.bOverride_AutoExposureApplyPhysicalCameraExposure = true;
	PP.AutoExposureApplyPhysicalCameraExposure = 0;
	PP.bOverride_AutoExposureBias = true;
	PP.AutoExposureBias = 0.0f;
	PP.bOverride_ColorGain = true;
	PP.ColorGain = FVector4(1.0f, 1.0f, 1.0f, FMath::Pow(2.0f, Stops));
	Capture->PostProcessBlendWeight = 1.0f;
}

void UDrivingCameraRig::SetExposure(float Stops)
{
	for (USceneCaptureComponent2D* Capture : { InputCapture.Get(), TargetCapture.Get() })
	{
		if (Capture)
		{
			ApplyExposure(Capture, Stops);
		}
	}
}

float UDrivingCameraRig::MeasureLogAverageLuminance()
{
	if (!InputCapture || !InputRT)
	{
		return 0.18f;
	}
	InputCapture->CaptureScene();
	TArray<FColor> Pixels;
	InputRT->GameThread_GetRenderTargetResource()->ReadPixels(Pixels);
	if (Pixels.Num() == 0)
	{
		return 0.18f;
	}
	// sRGB -> linear (approximate gamma 2.2 is enough here), Rec.709 luminance, geometric mean.
	double SumLog = 0.0;
	for (const FColor& C : Pixels)
	{
		const float R = FMath::Pow(C.R / 255.0f, 2.2f);
		const float G = FMath::Pow(C.G / 255.0f, 2.2f);
		const float B = FMath::Pow(C.B / 255.0f, 2.2f);
		const float L = 0.2126f * R + 0.7152f * G + 0.0722f * B;
		SumLog += FMath::Loge(FMath::Max(L, 1e-3f));
	}
	return static_cast<float>(FMath::Exp(SumLog / Pixels.Num()));
}

FVector2D UDrivingCameraRig::ApplyJitter(int32 JitterIndex)
{
	if (!InputCapture || !Settings.bJitterInput)
	{
		return FVector2D::ZeroVector;
	}
	const int32 IW = Settings.InputWidth();
	const int32 IH = Settings.InputHeight();
	// Halton(2,3) in [-0.5, 0.5) pixels, starting at index 1 (index 0 is all zeros).
	const float JX = Halton(JitterIndex + 1, 2) - 0.5f;
	const float JY = Halton(JitterIndex + 1, 3) - 0.5f;

	const float HalfFOV = FMath::DegreesToRadians(Settings.FOV) * 0.5f;
	FMatrix Projection = FReversedZPerspectiveMatrix(HalfFOV, static_cast<float>(IW), static_cast<float>(IH), 10.0f); // 10 cm = UE's default near plane
	// Shift the image by (JX, JY) pixels: NDC offset = 2 * pixels / size; NDC y points up, pixel y down.
	Projection.M[2][0] += 2.0f * JX / IW;
	Projection.M[2][1] -= 2.0f * JY / IH;
	InputCapture->bUseCustomProjectionMatrix = true;
	InputCapture->CustomProjectionMatrix = Projection;
	return FVector2D(JX, JY);
}

FVector2D UDrivingCameraRig::RenderGPU(int32 JitterIndex)
{
	const FVector2D Jitter = ApplyJitter(JitterIndex);
	if (InputCapture) InputCapture->CaptureScene();
	if (DepthCapture) DepthCapture->CaptureScene();
	if (TargetCapture) TargetCapture->CaptureScene();
	return Jitter;
}

void UDrivingCameraRig::CaptureFrame(int32 JitterIndex, FDrivingCapturedFrame& Out)
{
	Out.CameraTransform = GetComponentTransform();

	// 1. Input: optional sub-pixel jitter through a custom projection matrix.
	if (InputCapture)
	{
		Out.JitterPixels = ApplyJitter(JitterIndex);
		InputCapture->CaptureScene();
		InputRT->GameThread_GetRenderTargetResource()->ReadPixels(Out.Input);
	}

	// 2. Target: rendered larger, then box-filtered to Width x Height.
	if (TargetCapture)
	{
		TargetCapture->CaptureScene();
		TArray<FColor> Big;
		TargetRT->GameThread_GetRenderTargetResource()->ReadPixels(Big);

		const int32 SS = FMath::Max(1, Settings.Supersample);
		const int32 W = Settings.Width, H = Settings.Height, BW = W * SS;
		Out.Target.SetNumUninitialized(W * H);
		if (Big.Num() == BW * H * SS)
		{
			const int32 N = SS * SS;
			for (int32 Y = 0; Y < H; ++Y)
			{
				for (int32 X = 0; X < W; ++X)
				{
					int32 R = 0, G = 0, B = 0;
					for (int32 SY = 0; SY < SS; ++SY)
					{
						const FColor* Row = &Big[(Y * SS + SY) * BW + X * SS];
						for (int32 SX = 0; SX < SS; ++SX)
						{
							R += Row[SX].R; G += Row[SX].G; B += Row[SX].B;
						}
					}
					Out.Target[Y * W + X] = FColor(static_cast<uint8>(R / N), static_cast<uint8>(G / N), static_cast<uint8>(B / N), 255);
				}
			}
		}
		else
		{
			UE_LOG(LogDrivingRL, Warning, TEXT("CameraRig %s: unexpected target size %d"), *Settings.Name.ToString(), Big.Num());
			Out.Target.Reset();
		}
	}

	// 3. Depth (cm), stored as half floats.
	if (DepthCapture)
	{
		DepthCapture->CaptureScene();
		TArray<FLinearColor> Linear;
		DepthRT->GameThread_GetRenderTargetResource()->ReadLinearColorPixels(Linear);
		Out.Depth.SetNumUninitialized(Linear.Num());
		for (int32 i = 0; i < Linear.Num(); ++i)
		{
			Out.Depth[i] = FFloat16(FMath::Min(Linear[i].R, 65000.0f));
		}
	}

	// 4. Phase 6A labels: class mask (target resolution, unjittered) and LiDAR scan.
	if (SegDepthCapture)
	{
		CaptureSegmentation(Out.Seg);
	}
	if (Settings.bCaptureLidar)
	{
		ScanLidar(Out.Lidar, Out.LidarTransform);
	}
}
