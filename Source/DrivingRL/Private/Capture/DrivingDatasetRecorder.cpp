#include "Capture/DrivingDatasetRecorder.h"
#include "Capture/DrivingCameraRig.h"
#include "Vehicle/DrivingPawn.h"
#include "Track/TrackSpline.h"
#include "Sensors/RaySensorComponent.h"
#include "DrawDebugHelpers.h"
#include "DrivingRL.h"

#include "Async/Async.h"
#include "Components/ExponentialHeightFogComponent.h"
#include "Components/LightComponent.h"
#include "Engine/DirectionalLight.h"
#include "Engine/ExponentialHeightFog.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "HAL/FileManager.h"
#include "IImageWrapper.h"
#include "IImageWrapperModule.h"
#include "Kismet/KismetSystemLibrary.h"
#include "Misc/App.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "PhysicsEngine/PhysicsSettings.h"

namespace
{
	FString Vec(const FVector& V) { return FString::Printf(TEXT("[%.2f, %.2f, %.2f]"), V.X, V.Y, V.Z); }
	FString Quat(const FQuat& Q) { return FString::Printf(TEXT("[%.6f, %.6f, %.6f, %.6f]"), Q.X, Q.Y, Q.Z, Q.W); }

	void WritePng(const FString& Path, TArray<FColor>&& Pixels, int32 W, int32 H)
	{
		if (Pixels.Num() != W * H)
		{
			return;
		}
		IImageWrapperModule& Module = FModuleManager::GetModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
		TSharedPtr<IImageWrapper> Png = Module.CreateImageWrapper(EImageFormat::PNG);
		if (Png.IsValid() && Png->SetRaw(Pixels.GetData(), Pixels.Num() * sizeof(FColor), W, H, ERGBFormat::BGRA, 8))
		{
			FFileHelper::SaveArrayToFile(Png->GetCompressed(), *Path);
		}
	}

	/** 8-bit single-channel PNG (class ids). */
	void WritePngGray(const FString& Path, const TArray<uint8>& Pixels, int32 W, int32 H)
	{
		if (Pixels.Num() != W * H)
		{
			return;
		}
		IImageWrapperModule& Module = FModuleManager::GetModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
		TSharedPtr<IImageWrapper> Png = Module.CreateImageWrapper(EImageFormat::PNG);
		if (Png.IsValid() && Png->SetRaw(Pixels.GetData(), Pixels.Num(), W, H, ERGBFormat::Gray, 8))
		{
			FFileHelper::SaveArrayToFile(Png->GetCompressed(), *Path);
		}
	}
}

ADrivingDatasetRecorder::ADrivingDatasetRecorder()
{
	PrimaryActorTick.bCanEverTick = true;
	// After the cars have moved this frame.
	PrimaryActorTick.TickGroup = TG_PostUpdateWork;

	Cameras.AddDefaulted(); // one front camera
	PendingWrites = MakeShared<FThreadSafeCounter>();
}

void ADrivingDatasetRecorder::BeginPlay()
{
	Super::BeginPlay();

	if (!bRunOnPlay || Cameras.Num() == 0)
	{
		SetActorTickEnabled(false);
		return;
	}

	for (TActorIterator<ATrackSpline> It(GetWorld()); It; ++It)
	{
		Track = *It;
		break;
	}

	FModuleManager::LoadModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
	Rng.Initialize(Seed);

	// Fixed time step: consecutive frames are exactly 1/Hz apart, however long capturing takes.
	bPrevUseFixedTimeStep = FApp::UseFixedTimeStep();
	PrevFixedDeltaTime = FApp::GetFixedDeltaTime();
	FApp::SetUseFixedTimeStep(true);
	FApp::SetFixedDeltaTime(1.0 / FixedTimeStepHz);
	if (UPhysicsSettings* Physics = UPhysicsSettings::Get())
	{
		PrevMaxPhysicsDeltaTime = Physics->MaxPhysicsDeltaTime;
		Physics->MaxPhysicsDeltaTime = 1.0f / FixedTimeStepHz;
	}
	bChangedTimeStep = true;

	OutputDir = FPaths::ProjectSavedDir() / TEXT("Datasets") / FString::Printf(TEXT("%s_%s"), *DatasetName, *FDateTime::Now().ToString(TEXT("%Y%m%d_%H%M%S")));
	IFileManager::Get().MakeDirectory(*OutputDir, true);

	StartTime = GetWorld()->GetTimeSeconds();
	NextSequenceTime = StartTime + WarmupSeconds;

	UE_LOG(LogDrivingRL, Display, TEXT("DatasetRecorder: %d camera(s) x %d car(s), %d frames per sequence at %.0f Hz every %.1f s, max %d sequences -> %s"),
		Cameras.Num(), NumCameraCars, SequenceLength, FixedTimeStepHz, SequenceIntervalSeconds, MaxSequences, *OutputDir);
}

bool ADrivingDatasetRecorder::SetupRigs()
{
	// Policy-driven cars first (no autopilot), then traffic.
	TArray<ADrivingPawn*> Candidates;
	for (TActorIterator<ADrivingPawn> It(GetWorld()); It; ++It)
	{
		if (!It->HasAutopilot())
		{
			Candidates.Add(*It);
		}
	}
	for (TActorIterator<ADrivingPawn> It(GetWorld()); It; ++It)
	{
		if (It->HasAutopilot())
		{
			Candidates.Add(*It);
		}
	}
	if (Candidates.Num() == 0)
	{
		return false;
	}

	for (int32 c = 0; c < FMath::Min(NumCameraCars, Candidates.Num()); ++c)
	{
		ADrivingPawn* Car = Candidates[c];
		for (const FDrivingCameraSettings& Settings : Cameras)
		{
			UDrivingCameraRig* Rig = NewObject<UDrivingCameraRig>(Car, *FString::Printf(TEXT("CameraRig_%s"), *Settings.Name.ToString()));
			Rig->SetupAttachment(Car->GetRootComponent());
			Rig->RegisterComponent();
			Rig->AttachToComponent(Car->GetRootComponent(), FAttachmentTransformRules::KeepRelativeTransform);
			Rig->Setup(Settings, bFixExposure, ExposureStops);

			FRigState& State = Rigs.AddDefaulted_GetRef();
			State.Car = Car;
			State.Rig = Rig;
			State.CarIndex = c;
			State.Folder = OutputDir / FString::Printf(TEXT("%s_car%d"), *Settings.Name.ToString(), c);
			State.LastLocation = Car->GetActorLocation();
			State.Stops = ExposureStops;
		}
	}

	WriteDatasetInfo();
	UE_LOG(LogDrivingRL, Display, TEXT("DatasetRecorder: %d camera rigs on %d cars"), Rigs.Num(), FMath::Min(NumCameraCars, Candidates.Num()));
	return true;
}

void ADrivingDatasetRecorder::RandomizeLighting()
{
	if (!bRandomizeLighting)
	{
		return;
	}
	SunPitch = Rng.FRandRange(SunPitchMin, SunPitchMax);
	SunYaw = Rng.FRandRange(0.0f, 360.0f);
	FogDensity = Rng.FRandRange(FogDensityMin, FogDensityMax);

	for (TActorIterator<ADirectionalLight> It(GetWorld()); It; ++It)
	{
		if (ULightComponent* Light = It->GetLightComponent())
		{
			Light->SetMobility(EComponentMobility::Movable);
		}
		It->GetRootComponent()->SetMobility(EComponentMobility::Movable);
		It->SetActorRotation(FRotator(SunPitch, SunYaw, 0.0f));
		break;
	}
	for (TActorIterator<AExponentialHeightFog> It(GetWorld()); It; ++It)
	{
		It->GetComponent()->SetFogDensity(FogDensity);
		break;
	}
}

void ADrivingDatasetRecorder::HideDebugDrawing()
{
	if (!bHideDebugDrawing)
	{
		return;
	}
	for (TActorIterator<AActor> It(GetWorld()); It; ++It)
	{
		TArray<URaySensorComponent*> Sensors;
		It->GetComponents(Sensors);
		for (URaySensorComponent* Sensor : Sensors)
		{
			Sensor->bDrawDebug = false;
		}
	}
	FlushPersistentDebugLines(GetWorld()); // clears lines that are still alive
}

void ADrivingDatasetRecorder::UpdateExposure()
{
	if (!bFixExposure || !bExposurePerSequence)
	{
		return;
	}
	// Per rig: measure, correct, repeat. Tone mapping and 8-bit clipping make one step inexact.
	for (FRigState& State : Rigs)
	{
		UDrivingCameraRig* Rig = State.Rig.Get();
		if (!Rig)
		{
			continue;
		}
		float Stops = State.Stops;
		for (int32 Iter = 0; Iter < 6; ++Iter)
		{
			Rig->SetExposure(Stops);
			const float L = Rig->MeasureLogAverageLuminance();
			// Too dark (L < target) -> more gain. Damped (0.8) so clipping can't make it overshoot back and forth.
			const float Step = 0.8f * FMath::Clamp(FMath::Log2(ExposureTargetLuminance / FMath::Max(L, 1e-4f)), -4.0f, 4.0f);
			const float NewStops = FMath::Clamp(Stops + Step, ExposureMinStops, ExposureMaxStops);
			const bool bConverged = FMath::Abs(NewStops - Stops) < 0.15f;
			Stops = NewStops;
			if (bConverged)
			{
				break;
			}
		}
		State.Stops = Stops;
		Rig->SetExposure(Stops);
	}
}

int32 ADrivingDatasetRecorder::GetCarId(const AActor* Car)
{
	const TWeakObjectPtr<AActor> Key(const_cast<AActor*>(Car));
	if (const int32* Id = CarIds.Find(Key))
	{
		return *Id;
	}
	return CarIds.Add(Key, CarIds.Num());
}

void ADrivingDatasetRecorder::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);

	if (bDone)
	{
		return;
	}
	const double Now = GetWorld()->GetTimeSeconds();

	if (!bRigsReady)
	{
		if (Now - StartTime < WarmupSeconds)
		{
			return;
		}
		bRigsReady = SetupRigs();
		if (!bRigsReady)
		{
			return; // no cars yet
		}
		HideDebugDrawing();
		RandomizeLighting();
		NextSequenceTime = Now;
	}

	if (!bInSequence && Now >= NextSequenceTime)
	{
		if (SequenceIndex > 0 && SequenceIndex % FMath::Max(1, RandomizeEverySequences) == 0)
		{
			RandomizeLighting();
		}
		HideDebugDrawing();
		UpdateExposure();
		bInSequence = true;
		FrameInSequence = 0;
	}

	if (bInSequence)
	{
		CaptureAll();
		if (++FrameInSequence >= SequenceLength)
		{
			bInSequence = false;
			++SequenceIndex;
			NextSequenceTime = Now + SequenceIntervalSeconds;

			if (SequenceIndex % 25 == 0)
			{
				UE_LOG(LogDrivingRL, Display, TEXT("DatasetRecorder: %d / %d sequences, %lld frames written, %d writes pending"),
					SequenceIndex, MaxSequences, FramesWritten, PendingWrites->GetValue());
			}
			if (SequenceIndex >= MaxSequences)
			{
				bDone = true;
				UE_LOG(LogDrivingRL, Display, TEXT("DatasetRecorder: done, %lld frames in %s"), FramesWritten, *OutputDir);
				if (bQuitWhenDone)
				{
					UKismetSystemLibrary::QuitGame(GetWorld(), GetWorld()->GetFirstPlayerController(), EQuitPreference::Quit, false);
				}
			}
		}
	}
}

void ADrivingDatasetRecorder::CaptureAll()
{
	for (FRigState& State : Rigs)
	{
		ADrivingPawn* Car = State.Car.Get();
		UDrivingCameraRig* Rig = State.Rig.Get();
		if (!Car || !Rig)
		{
			continue;
		}

		// A respawn in the middle of a sequence breaks the motion between frames: flag it.
		const FVector Location = Car->GetActorLocation();
		const bool bTeleported = FrameInSequence > 0 && FVector::Dist(Location, State.LastLocation) > 1000.0f;
		State.LastLocation = Location;

		FDrivingCapturedFrame Frame;
		Rig->CaptureFrame(SequenceIndex * SequenceLength + FrameInSequence, Frame);

		const FDrivingCameraSettings& S = Rig->GetSettings();
		const FString Dir = State.Folder / FString::Printf(TEXT("seq_%05d"), SequenceIndex);
		const FString Base = Dir / FString::Printf(TEXT("f%02d"), FrameInSequence);
		FString Meta = BuildMeta(State, *Rig, Frame, bTeleported);

		// LiDAR: x, y, z (cm, LiDAR frame), class, object id (car id, -1 = not a car) as float32. Ids now, on the game thread.
		TArray<float> Lidar;
		Lidar.Reserve(Frame.Lidar.Num() * 5);
		for (const FDrivingLidarPoint& P : Frame.Lidar)
		{
			const bool bCar = P.Class == static_cast<uint8>(EDrivingSegClass::Car) && P.Actor;
			Lidar.Append({ P.Local.X, P.Local.Y, P.Local.Z, static_cast<float>(P.Class), bCar ? static_cast<float>(GetCarId(P.Actor)) : -1.0f });
		}
		const bool bWriteLidar = S.bCaptureLidar;

		const int32 IW = S.InputWidth(), IH = S.InputHeight(), TW = S.Width, TH = S.Height;
		PendingWrites->Increment();
		TSharedPtr<FThreadSafeCounter> Counter = PendingWrites;
		AsyncTask(ENamedThreads::AnyBackgroundThreadNormalTask,
			[Dir, Base, Meta = MoveTemp(Meta), Input = MoveTemp(Frame.Input), Target = MoveTemp(Frame.Target), Depth = MoveTemp(Frame.Depth),
			 Seg = MoveTemp(Frame.Seg), Lidar = MoveTemp(Lidar), bWriteLidar, IW, IH, TW, TH, Counter]() mutable
		{
			IFileManager::Get().MakeDirectory(*Dir, true);
			WritePng(Base + TEXT("_input.png"), MoveTemp(Input), IW, IH);
			if (Target.Num() > 0)
			{
				WritePng(Base + TEXT("_target.png"), MoveTemp(Target), TW, TH);
			}
			if (Depth.Num() > 0)
			{
				FFileHelper::SaveArrayToFile(TArrayView<const uint8>(reinterpret_cast<const uint8*>(Depth.GetData()), Depth.Num() * sizeof(FFloat16)), *(Base + TEXT("_depth.f16")));
			}
			if (Seg.Num() > 0)
			{
				WritePngGray(Base + TEXT("_seg.png"), Seg, TW, TH);
			}
			if (bWriteLidar)
			{
				FFileHelper::SaveArrayToFile(TArrayView<const uint8>(reinterpret_cast<const uint8*>(Lidar.GetData()), Lidar.Num() * sizeof(float)), *(Base + TEXT("_lidar.f32")));
			}
			FFileHelper::SaveStringToFile(Meta, *(Base + TEXT("_meta.json")));
			Counter->Decrement();
		});
		++FramesWritten;
	}
}

FString ADrivingDatasetRecorder::BuildMeta(const FRigState& State, const UDrivingCameraRig& Rig, const FDrivingCapturedFrame& Frame, bool bTeleported)
{
	const FDrivingCameraSettings& S = Rig.GetSettings();
	const ADrivingPawn* Car = State.Car.Get();
	const FTransform Cam = Frame.CameraTransform;
	const double Now = GetWorld()->GetTimeSeconds();

	FString J = TEXT("{\n");
	J += FString::Printf(TEXT("  \"sequence\": %d, \"frame\": %d, \"time_s\": %.4f, \"teleported\": %s,\n"),
		SequenceIndex, FrameInSequence, Now, bTeleported ? TEXT("true") : TEXT("false"));

	// Camera: world pose (UE: X forward, Y right, Z up, cm), intrinsics, jitter.
	const float FocalTarget = (S.Width * 0.5f) / FMath::Tan(FMath::DegreesToRadians(S.FOV) * 0.5f);
	const float FocalInput = (S.InputWidth() * 0.5f) / FMath::Tan(FMath::DegreesToRadians(S.FOV) * 0.5f);
	J += FString::Printf(TEXT("  \"camera\": {\"name\": \"%s\", \"car_id\": %d, \"location_cm\": %s, \"rotation_quat_xyzw\": %s, \"fov_deg\": %.3f,\n"),
		*S.Name.ToString(), GetCarId(Car), *Vec(Cam.GetLocation()), *Quat(Cam.GetRotation()), S.FOV);
	J += FString::Printf(TEXT("    \"target_size\": [%d, %d], \"input_size\": [%d, %d], \"focal_px_target\": %.4f, \"focal_px_input\": %.4f, \"jitter_px_input\": [%.5f, %.5f]},\n"),
		S.Width, S.Height, S.InputWidth(), S.InputHeight(), FocalTarget, FocalInput, Frame.JitterPixels.X, Frame.JitterPixels.Y);

	// Ego car.
	if (Car)
	{
		J += FString::Printf(TEXT("  \"ego\": {\"speed_kmh\": %.2f, \"steer\": %.4f, \"throttle_brake\": %.4f, \"speed_limit_kmh\": %.1f, \"velocity_world_cms\": %s},\n"),
			Car->GetForwardSpeed() * 0.036f, Car->GetLastSteer(), Car->GetLastThrottleBrake(), Car->GetSpeedLimit() * 0.036f, *Vec(Car->GetVelocity()));
	}

	// Lane: centre points ahead, in camera space (X forward, Y right, Z up, cm).
	J += TEXT("  \"lane\": {");
	if (Track && Car)
	{
		J += FString::Printf(TEXT("\"half_width_cm\": %.1f, \"centre_points_cam_cm\": ["), RoadHalfWidth);
		const float D0 = Track->GetClosestDistance(Car->GetActorLocation());
		const int32 N = FMath::FloorToInt(LaneRange / FMath::Max(LaneSpacing, 1.0f)) + 1;
		for (int32 i = 0; i < N; ++i)
		{
			const FVector P = Cam.InverseTransformPositionNoScale(Track->GetLocationAtDistance(D0 + i * LaneSpacing));
			J += (i ? TEXT(", ") : TEXT("")) + Vec(P);
		}
		J += TEXT("]");
	}
	J += TEXT("},\n");

	// Other cars nearby: pose in camera space, world velocity, size.
	J += TEXT("  \"cars\": [");
	bool bFirst = true;
	for (TActorIterator<ADrivingPawn> It(GetWorld()); It; ++It)
	{
		const ADrivingPawn* Other = *It;
		if (Other == Car || FVector::Dist(Other->GetActorLocation(), Cam.GetLocation()) > CarLabelRange)
		{
			continue;
		}
		const FVector P = Cam.InverseTransformPositionNoScale(Other->GetActorLocation());
		const FQuat R = Cam.GetRotation().Inverse() * Other->GetActorQuat();
		J += FString::Printf(TEXT("%s\n    {\"id\": %d, \"location_cam_cm\": %s, \"rotation_cam_quat_xyzw\": %s, \"velocity_world_cms\": %s, \"half_extent_cm\": %s, \"traffic\": %s}"),
			bFirst ? TEXT("") : TEXT(","), GetCarId(Other), *Vec(P), *Quat(R), *Vec(Other->GetVelocity()), *Vec(CarHalfExtent),
			Other->HasAutopilot() ? TEXT("true") : TEXT("false"));
		bFirst = false;
	}
	J += TEXT("\n  ],\n");

	// LiDAR pose (world). Points are in this frame: X forward, Y right, Z up, cm.
	if (S.bCaptureLidar)
	{
		J += FString::Printf(TEXT("  \"lidar\": {\"location_cm\": %s, \"rotation_quat_xyzw\": %s, \"points\": %d},\n"),
			*Vec(Frame.LidarTransform.GetLocation()), *Quat(Frame.LidarTransform.GetRotation()), Frame.Lidar.Num());
	}

	J += FString::Printf(TEXT("  \"lighting\": {\"sun_pitch_deg\": %.2f, \"sun_yaw_deg\": %.2f, \"fog_density\": %.5f, \"exposure_stops\": %.3f}\n"), SunPitch, SunYaw, FogDensity, State.Stops);
	J += TEXT("}\n");
	return J;
}

void ADrivingDatasetRecorder::WriteDatasetInfo() const
{
	FString J = TEXT("{\n");
	J += FString::Printf(TEXT("  \"name\": \"%s\", \"fixed_step_hz\": %.1f, \"sequence_length\": %d, \"sequence_interval_s\": %.2f, \"exposure_fixed\": %s, \"exposure_start_stops\": %.2f, \"exposure_per_sequence\": %s,\n"),
		*DatasetName, FixedTimeStepHz, SequenceLength, SequenceIntervalSeconds, bFixExposure ? TEXT("true") : TEXT("false"), ExposureStops, bExposurePerSequence ? TEXT("true") : TEXT("false"));
	J += TEXT("  \"cameras\": [");
	for (int32 i = 0; i < Cameras.Num(); ++i)
	{
		const FDrivingCameraSettings& S = Cameras[i];
		J += FString::Printf(TEXT("%s\n    {\"name\": \"%s\", \"offset_cm\": %s, \"rotation_pyr_deg\": [%.2f, %.2f, %.2f], \"fov_deg\": %.2f, \"target_size\": [%d, %d], \"input_size\": [%d, %d], \"supersample\": %d, \"jitter\": %s, \"depth\": %s, \"segmentation\": %s, \"lidar\": %s,\n     \"lidar_offset_cm\": %s, \"lidar_channels\": %d, \"lidar_elevation_deg\": [%.2f, %.2f], \"lidar_azimuth_step_deg\": %.3f, \"lidar_range_cm\": %.0f}"),
			i ? TEXT(",") : TEXT(""), *S.Name.ToString(), *Vec(S.Offset), S.Rotation.Pitch, S.Rotation.Yaw, S.Rotation.Roll, S.FOV,
			S.Width, S.Height, S.InputWidth(), S.InputHeight(), S.Supersample, S.bJitterInput ? TEXT("true") : TEXT("false"), S.bCaptureDepth ? TEXT("true") : TEXT("false"),
			S.bCaptureSegmentation ? TEXT("true") : TEXT("false"), S.bCaptureLidar ? TEXT("true") : TEXT("false"),
			*Vec(S.LidarOffset), S.LidarChannels, S.LidarLowerDeg, S.LidarUpperDeg, S.LidarAzimuthStepDeg, S.LidarRange);
	}
	J += TEXT("\n  ],\n  \"seg_classes\": [\"background\", \"road\", \"car\", \"obstacle\"],\n  \"format\": \"see docs/dataset_format.md\"\n}\n");
	FFileHelper::SaveStringToFile(J, *(OutputDir / TEXT("dataset.json")));
}

void ADrivingDatasetRecorder::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	if (!OutputDir.IsEmpty())
	{
		// Let background writes finish (bounded wait).
		for (int32 i = 0; i < 200 && PendingWrites->GetValue() > 0; ++i)
		{
			FPlatformProcess::Sleep(0.05f);
		}
		UE_LOG(LogDrivingRL, Display, TEXT("DatasetRecorder stopped: %d sequences, %lld frames, %d writes still pending -> %s"),
			SequenceIndex, FramesWritten, PendingWrites->GetValue(), *OutputDir);
	}

	if (bChangedTimeStep)
	{
		FApp::SetUseFixedTimeStep(bPrevUseFixedTimeStep);
		FApp::SetFixedDeltaTime(PrevFixedDeltaTime);
		if (UPhysicsSettings* Physics = UPhysicsSettings::Get())
		{
			Physics->MaxPhysicsDeltaTime = PrevMaxPhysicsDeltaTime;
		}
		bChangedTimeStep = false;
	}
	Super::EndPlay(EndPlayReason);
}
