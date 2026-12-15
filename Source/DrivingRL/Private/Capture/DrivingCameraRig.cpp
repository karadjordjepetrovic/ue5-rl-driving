#include "Capture/DrivingCameraRig.h"
#include "DrivingRL.h"

#include "Components/SceneCaptureComponent2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "TextureResource.h"
#include "Math/PerspectiveMatrix.h"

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
}
