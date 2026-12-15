#include "Inference/DrivingUpscalerBenchmark.h"
#include "DrivingRL.h"

#include "NNE.h"
#include "NNEModelData.h"
#include "NNERuntimeCPU.h"
#include "NNERuntimeGPU.h"
#include "NNERuntimeRunSync.h"
#include "NNETypes.h"

#include "HAL/FileManager.h"
#include "HAL/PlatformTime.h"
#include "IImageWrapper.h"
#include "IImageWrapperModule.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"

using namespace UE::NNE;

namespace
{
	FString ProjectPath(const FString& Path)
	{
		return FPaths::IsRelative(Path) ? FPaths::ConvertRelativePathToFull(FPaths::ProjectDir() / Path) : Path;
	}

	/** 1x3xHxW float [0,1] (planar RGB) -> PNG. */
	void SavePlanarRgbPng(const FString& File, const TArray<float>& Planar, int32 W, int32 H)
	{
		TArray<FColor> Pixels;
		Pixels.SetNumUninitialized(W * H);
		const int32 N = W * H;
		for (int32 i = 0; i < N; ++i)
		{
			auto To8 = [](float V) { return static_cast<uint8>(FMath::Clamp(FMath::RoundToInt(V * 255.0f), 0, 255)); };
			Pixels[i] = FColor(To8(Planar[i]), To8(Planar[N + i]), To8(Planar[2 * N + i]), 255);
		}
		IImageWrapperModule& Module = FModuleManager::LoadModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
		TSharedPtr<IImageWrapper> Png = Module.CreateImageWrapper(EImageFormat::PNG);
		if (Png.IsValid() && Png->SetRaw(Pixels.GetData(), Pixels.Num() * sizeof(FColor), W, H, ERGBFormat::BGRA, 8))
		{
			const TArray64<uint8>& Data = Png->GetCompressed();
			FFileHelper::SaveArrayToFile(TArrayView64<const uint8>(Data.GetData(), Data.Num()), *File);
		}
	}
}

ADrivingUpscalerBenchmark::ADrivingUpscalerBenchmark()
{
	PrimaryActorTick.bCanEverTick = false;
}

void ADrivingUpscalerBenchmark::BeginPlay()
{
	Super::BeginPlay();
	if (bRunOnPlay)
	{
		RunBenchmark();
	}
}

TSharedPtr<IModelInstanceRunSync> ADrivingUpscalerBenchmark::CreateInstance(const TArray<uint8>& OnnxBytes, FString& OutError)
{
	ModelData = NewObject<UNNEModelData>(this);
	ModelData->Init(TEXT("onnx"), TConstArrayView64<uint8>(OnnxBytes.GetData(), OnnxBytes.Num()));

	// GPU runtime first (DirectML), then CPU.
	if (TWeakInterfacePtr<INNERuntimeGPU> Gpu = GetRuntime<INNERuntimeGPU>(RuntimeName); Gpu.IsValid())
	{
		if (Gpu->CanCreateModelGPU(ModelData) != EResultStatus::Ok)
		{
			OutError = FString::Printf(TEXT("%s cannot create this model"), *RuntimeName);
			return nullptr;
		}
		GpuModel = Gpu->CreateModelGPU(ModelData);
		return GpuModel.IsValid() ? StaticCastSharedPtr<IModelInstanceRunSync>(GpuModel->CreateModelInstanceGPU()) : nullptr;
	}
	if (TWeakInterfacePtr<INNERuntimeCPU> Cpu = GetRuntime<INNERuntimeCPU>(RuntimeName); Cpu.IsValid())
	{
		if (Cpu->CanCreateModelCPU(ModelData) != EResultStatus::Ok)
		{
			OutError = FString::Printf(TEXT("%s cannot create this model"), *RuntimeName);
			return nullptr;
		}
		CpuModel = Cpu->CreateModelCPU(ModelData);
		return CpuModel.IsValid() ? StaticCastSharedPtr<IModelInstanceRunSync>(CpuModel->CreateModelInstanceCPU()) : nullptr;
	}
	OutError = FString::Printf(TEXT("runtime %s not found. Available: %s (enable the NNERuntimeORT plugin)"),
		*RuntimeName, *FString::Join(GetAllRuntimeNames(), TEXT(", ")));
	return nullptr;
}

void ADrivingUpscalerBenchmark::RunBenchmark()
{
	const FString ModelFile = ProjectPath(ModelPath);
	const FString SampleDir = ProjectPath(SamplePath);
	TArray<FString> Report;
	auto Log = [&Report](const FString& Line)
	{
		UE_LOG(LogDrivingRL, Display, TEXT("Upscaler: %s"), *Line);
		Report.Add(Line);
	};

	TArray<uint8> OnnxBytes;
	if (!FFileHelper::LoadFileToArray(OnnxBytes, *ModelFile))
	{
		UE_LOG(LogDrivingRL, Error, TEXT("Upscaler: cannot read %s"), *ModelFile);
		return;
	}
	const double T0 = FPlatformTime::Seconds();
	FString Error;
	TSharedPtr<IModelInstanceRunSync> Instance = CreateInstance(OnnxBytes, Error);
	if (!Instance.IsValid())
	{
		UE_LOG(LogDrivingRL, Error, TEXT("Upscaler: %s"), Error.IsEmpty() ? TEXT("could not create model instance") : *Error);
		return;
	}
	Log(FString::Printf(TEXT("%s on %s, model created in %.0f ms"), *FPaths::GetCleanFilename(ModelFile), *RuntimeName, (FPlatformTime::Seconds() - T0) * 1000.0));

	// Shapes: the export has static shapes, so the symbolic shapes are already concrete.
	TConstArrayView<FTensorDesc> InDescs = Instance->GetInputTensorDescs();
	TArray<FTensorShape> InShapes;
	TArray<uint64> InCounts;
	for (const FTensorDesc& D : InDescs)
	{
		if (!D.GetShape().IsConcrete())
		{
			UE_LOG(LogDrivingRL, Error, TEXT("Upscaler: input %s has a dynamic shape; export with static shapes"), *D.GetName());
			return;
		}
		InShapes.Add(FTensorShape::MakeFromSymbolic(D.GetShape()));
		InCounts.Add(InShapes.Last().Volume());
		Log(FString::Printf(TEXT("  input %-8s %llu floats"), *D.GetName(), InCounts.Last()));
	}
	if (Instance->SetInputTensorShapes(InShapes) != EResultStatus::Ok || InDescs.Num() != 6)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("Upscaler: SetInputTensorShapes failed (expected 6 inputs, got %d)"), InDescs.Num());
		return;
	}
	const uint64 OutCount = Instance->GetOutputTensorShapes()[0].Volume();
	const FTensorShape& PrevShape = InShapes[5];                 // 1x3xHxW
	const int32 H = static_cast<int32>(PrevShape.GetData()[2]), W = static_cast<int32>(PrevShape.GetData()[3]);

	// Buffers: inputs 0..4 come from the sample files, input 5 (prev_out) is our own previous output.
	TArray<TArray<float>> In;
	In.SetNum(6);
	for (int32 i = 0; i < 6; ++i)
	{
		In[i].SetNumZeroed(static_cast<int32>(InCounts[i]));
	}
	TArray<float> Out;
	Out.SetNumZeroed(static_cast<int32>(OutCount));
	auto RunOnce = [&]() -> bool
	{
		TArray<FTensorBindingCPU> InB, OutB;
		for (int32 i = 0; i < 6; ++i)
		{
			InB.Add({ In[i].GetData(), static_cast<uint64>(In[i].Num()) * sizeof(float) });
		}
		OutB.Add({ Out.GetData(), static_cast<uint64>(Out.Num()) * sizeof(float) });
		return Instance->RunSync(InB, OutB) == EResultStatus::Ok;
	};

	// 1. Correctness: the test sequence, recurrent, against PyTorch.
	int32 Frames = 0;
	for (int32 t = 0;; ++t)
	{
		const FString InFile = SampleDir / FString::Printf(TEXT("f%02d_in.bin"), t);
		const FString ExpFile = SampleDir / FString::Printf(TEXT("f%02d_expected.bin"), t);
		TArray<uint8> Raw, ExpRaw;
		if (!FFileHelper::LoadFileToArray(Raw, *InFile, FILEREAD_Silent) || !FFileHelper::LoadFileToArray(ExpRaw, *ExpFile, FILEREAD_Silent))
		{
			break;
		}
		const float* Src = reinterpret_cast<const float*>(Raw.GetData());
		uint64 Offset = 0;
		for (int32 i = 0; i < 5; ++i)
		{
			FMemory::Memcpy(In[i].GetData(), Src + Offset, InCounts[i] * sizeof(float));
			Offset += InCounts[i];
		}
		if (Offset * sizeof(float) != static_cast<uint64>(Raw.Num()) || ExpRaw.Num() != static_cast<int32>(OutCount * sizeof(float)))
		{
			UE_LOG(LogDrivingRL, Error, TEXT("Upscaler: %s does not match the model's input sizes"), *InFile);
			return;
		}
		if (!RunOnce())
		{
			UE_LOG(LogDrivingRL, Error, TEXT("Upscaler: RunSync failed on frame %d"), t);
			return;
		}
		const float* Exp = reinterpret_cast<const float*>(ExpRaw.GetData());
		double MaxErr = 0.0, Mse = 0.0;
		for (uint64 k = 0; k < OutCount; ++k)
		{
			const double E = FMath::Abs(static_cast<double>(Out[k]) - Exp[k]);
			MaxErr = FMath::Max(MaxErr, E);
			Mse += E * E;
		}
		Mse /= OutCount;
		const double Psnr = Mse > 1e-12 ? 10.0 * FMath::Loge(1.0 / Mse) / FMath::Loge(10.0) : 99.0;
		Log(FString::Printf(TEXT("  frame %d: max |UE - PyTorch| %.4f, PSNR vs PyTorch %.1f dB"), t, MaxErr, Psnr));
		SavePlanarRgbPng(SampleDir / FString::Printf(TEXT("f%02d_ue_%s.png"), t, *RuntimeName), Out, W, H);
		In[5] = Out; // history for the next frame
		++Frames;
	}
	if (Frames == 0)
	{
		Log(FString::Printf(TEXT("no sample frames in %s, timing only"), *SampleDir));
	}

	// 2. Timing: same inputs, repeated. RunSync includes uploading inputs and downloading the output.
	for (int32 i = 0; i < 10; ++i)
	{
		RunOnce();
	}
	TArray<double> Ms;
	Ms.Reserve(TimingRuns);
	for (int32 i = 0; i < TimingRuns; ++i)
	{
		const double S = FPlatformTime::Seconds();
		RunOnce();
		Ms.Add((FPlatformTime::Seconds() - S) * 1000.0);
	}
	Ms.Sort();
	double Sum = 0.0;
	for (double V : Ms)
	{
		Sum += V;
	}
	Log(FString::Printf(TEXT("timing over %d runs (%dx%d output): mean %.2f ms, median %.2f ms, min %.2f ms, p95 %.2f ms"),
		TimingRuns, W, H, Sum / Ms.Num(), Ms[Ms.Num() / 2], Ms[0], Ms[FMath::Min(Ms.Num() - 1, Ms.Num() * 95 / 100)]));

	const FString ReportFile = FPaths::GetPath(ModelFile) / FString::Printf(TEXT("ue_benchmark_%s_%s.txt"), *FPaths::GetBaseFilename(ModelFile), *RuntimeName);
	FFileHelper::SaveStringArrayToFile(Report, *ReportFile);
	UE_LOG(LogDrivingRL, Display, TEXT("Upscaler: report -> %s"), *ReportFile);
}
