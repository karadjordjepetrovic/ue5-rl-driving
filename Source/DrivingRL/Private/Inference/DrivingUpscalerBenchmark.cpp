#include "Inference/DrivingUpscalerBenchmark.h"
#include "DrivingRL.h"

#include "NNE.h"
#include "NNEModelData.h"
#include "NNERuntimeCPU.h"
#include "NNERuntimeGPU.h"
#include "NNERuntimeRDG.h"
#include "NNERuntimeRunSync.h"
#include "NNETypes.h"

#include "HAL/FileManager.h"
#include "HAL/PlatformTime.h"
#include "IImageWrapper.h"
#include "IImageWrapperModule.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "RenderingThread.h"
#include "RHIGPUReadback.h"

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
	if (bUseRDG)
	{
		RunBenchmarkRDG();
		return;
	}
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

namespace
{
	/** Everything the render-thread part of the RDG benchmark needs, and its results. */
	struct FRDGBenchState
	{
		TSharedPtr<IModelInstanceRDG> Instance;
		TArray<FTensorShape> Shapes;
		TArray<uint64> Counts;                  // floats per input
		uint64 OutCount = 0;
		TArray<TArray<float>> FrameInputs;      // per frame: inputs 0..4 concatenated
		TArray<TArray<float>> FrameExpected;    // per frame: PyTorch output
		int32 TimingRuns = 200;
		TArray<FString> Report;
		TArray<TArray<float>> Outputs;          // per frame: engine output (for PNGs)
		bool bOk = false;
	};

	TRefCountPtr<FRDGPooledBuffer> MakeFloatBuffer(FRDGBuilder& GraphBuilder, uint64 Count, const TCHAR* Name)
	{
		FRDGBufferDesc Desc = FRDGBufferDesc::CreateBufferDesc(sizeof(float), static_cast<uint32>(Count));
		Desc.Usage |= EBufferUsageFlags::UnorderedAccess | EBufferUsageFlags::ShaderResource;
		FRDGBufferRef Buffer = GraphBuilder.CreateBuffer(Desc, Name);
		return GraphBuilder.ConvertToExternalBuffer(Buffer);
	}

	void UploadFloats(FRHICommandListImmediate& RHICmdList, FRDGPooledBuffer* Buffer, const float* Data, uint64 Count)
	{
		void* Dst = RHICmdList.LockBuffer(Buffer->GetRHI(), 0, static_cast<uint32>(Count * sizeof(float)), RLM_WriteOnly);
		FMemory::Memcpy(Dst, Data, Count * sizeof(float));
		RHICmdList.UnlockBuffer(Buffer->GetRHI());
	}

	void RunRDGOnRenderThread(FRHICommandListImmediate& RHICmdList, FRDGBenchState& S)
	{
		auto Log = [&S](const FString& Line)
		{
			UE_LOG(LogDrivingRL, Display, TEXT("Upscaler RDG: %s"), *Line);
			S.Report.Add(Line);
		};
		// SetInputTensorShapes and EnqueueRDG must be called on the same thread (the render thread).
		if (S.Instance->SetInputTensorShapes(S.Shapes) != EResultStatus::Ok)
		{
			Log(TEXT("SetInputTensorShapes failed"));
			return;
		}

		// Persistent GPU buffers: 6 inputs, and two outputs used as ping-pong (one is the history).
		TArray<TRefCountPtr<FRDGPooledBuffer>> In;
		TRefCountPtr<FRDGPooledBuffer> OutBuf[2];
		{
			FRDGBuilder GraphBuilder(RHICmdList);
			for (int32 i = 0; i < 6; ++i)
			{
				In.Add(MakeFloatBuffer(GraphBuilder, S.Counts[i], TEXT("UpscalerInput")));
			}
			OutBuf[0] = MakeFloatBuffer(GraphBuilder, S.OutCount, TEXT("UpscalerOutputA"));
			OutBuf[1] = MakeFloatBuffer(GraphBuilder, S.OutCount, TEXT("UpscalerOutputB"));
			GraphBuilder.Execute();
		}
		TArray<float> Zeros;
		Zeros.SetNumZeroed(static_cast<int32>(S.OutCount));
		UploadFloats(RHICmdList, OutBuf[1], Zeros.GetData(), S.OutCount); // frame 0 history

		auto Enqueue = [&](FRDGBuilder& GraphBuilder, int32 Cur) -> FRDGBufferRef
		{
			TArray<FTensorBindingRDG, TInlineAllocator<6>> InB;
			for (int32 i = 0; i < 5; ++i)
			{
				InB.Add({ GraphBuilder.RegisterExternalBuffer(In[i]) });
			}
			InB.Add({ GraphBuilder.RegisterExternalBuffer(OutBuf[1 - Cur]) }); // history = previous output, never leaves the GPU
			FRDGBufferRef Out = GraphBuilder.RegisterExternalBuffer(OutBuf[Cur]);
			FTensorBindingRDG OutB{ Out };
			if (S.Instance->EnqueueRDG(GraphBuilder, InB, MakeArrayView(&OutB, 1)) != EResultStatus::Ok)
			{
				return nullptr;
			}
			return Out;
		};

		// 1. Correctness on the sample sequence: upload each frame's inputs, read the output back, compare.
		int32 Cur = 0;
		FRHIGPUBufferReadback Readback(TEXT("UpscalerReadback"));
		const uint32 OutBytes = static_cast<uint32>(S.OutCount * sizeof(float));
		for (int32 t = 0; t < S.FrameInputs.Num(); ++t)
		{
			uint64 Offset = 0;
			for (int32 i = 0; i < 5; ++i)
			{
				UploadFloats(RHICmdList, In[i], S.FrameInputs[t].GetData() + Offset, S.Counts[i]);
				Offset += S.Counts[i];
			}
			FRDGBuilder GraphBuilder(RHICmdList);
			FRDGBufferRef Out = Enqueue(GraphBuilder, Cur);
			if (!Out)
			{
				Log(TEXT("EnqueueRDG failed"));
				GraphBuilder.Execute();
				return;
			}
			AddEnqueueCopyPass(GraphBuilder, &Readback, Out, OutBytes);
			GraphBuilder.Execute();
			RHICmdList.BlockUntilGPUIdle();

			TArray<float>& Result = S.Outputs.AddDefaulted_GetRef();
			Result.SetNumUninitialized(static_cast<int32>(S.OutCount));
			FMemory::Memcpy(Result.GetData(), Readback.Lock(OutBytes), OutBytes);
			Readback.Unlock();

			double MaxErr = 0.0, Mse = 0.0;
			for (uint64 k = 0; k < S.OutCount; ++k)
			{
				const double E = FMath::Abs(static_cast<double>(Result[k]) - S.FrameExpected[t][k]);
				MaxErr = FMath::Max(MaxErr, E);
				Mse += E * E;
			}
			Mse /= S.OutCount;
			Log(FString::Printf(TEXT("  frame %d: max |UE - PyTorch| %.4f, PSNR vs PyTorch %.1f dB"), t, MaxErr,
				Mse > 1e-12 ? 10.0 * FMath::Loge(1.0 / Mse) / FMath::Loge(10.0) : 99.0));
			Cur = 1 - Cur;
		}

		// 2. Timing, everything already on the GPU. (a) throughput: many frames queued back to back;
		// (b) latency: one frame, then wait for the GPU, repeated.
		for (int32 i = 0; i < 10; ++i)
		{
			FRDGBuilder GraphBuilder(RHICmdList);
			Enqueue(GraphBuilder, Cur);
			GraphBuilder.Execute();
			Cur = 1 - Cur;
		}
		RHICmdList.BlockUntilGPUIdle();
		double T0 = FPlatformTime::Seconds();
		for (int32 i = 0; i < S.TimingRuns; ++i)
		{
			FRDGBuilder GraphBuilder(RHICmdList);
			Enqueue(GraphBuilder, Cur);
			GraphBuilder.Execute();
			Cur = 1 - Cur;
		}
		RHICmdList.BlockUntilGPUIdle();
		const double Throughput = (FPlatformTime::Seconds() - T0) * 1000.0 / S.TimingRuns;

		TArray<double> Ms;
		for (int32 i = 0; i < S.TimingRuns; ++i)
		{
			const double T = FPlatformTime::Seconds();
			FRDGBuilder GraphBuilder(RHICmdList);
			Enqueue(GraphBuilder, Cur);
			GraphBuilder.Execute();
			RHICmdList.BlockUntilGPUIdle();
			Ms.Add((FPlatformTime::Seconds() - T) * 1000.0);
			Cur = 1 - Cur;
		}
		Ms.Sort();
		Log(FString::Printf(TEXT("timing over %d runs, all data on the GPU: throughput %.2f ms/frame; latency median %.2f ms, min %.2f ms, p95 %.2f ms"),
			S.TimingRuns, Throughput, Ms[Ms.Num() / 2], Ms[0], Ms[FMath::Min(Ms.Num() - 1, Ms.Num() * 95 / 100)]));
		S.bOk = true;
	}
}

void ADrivingUpscalerBenchmark::RunBenchmarkRDG()
{
	const FString ModelFile = ProjectPath(ModelPath);
	const FString SampleDir = ProjectPath(SamplePath);
	TArray<uint8> OnnxBytes;
	if (!FFileHelper::LoadFileToArray(OnnxBytes, *ModelFile))
	{
		UE_LOG(LogDrivingRL, Error, TEXT("Upscaler RDG: cannot read %s"), *ModelFile);
		return;
	}
	ModelData = NewObject<UNNEModelData>(this);
	ModelData->Init(TEXT("onnx"), TConstArrayView64<uint8>(OnnxBytes.GetData(), OnnxBytes.Num()));

	TWeakInterfacePtr<INNERuntimeRDG> Runtime = GetRuntime<INNERuntimeRDG>(RuntimeName);
	if (!Runtime.IsValid() || Runtime->CanCreateModelRDG(ModelData) != EResultStatus::Ok)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("Upscaler RDG: %s has no RDG interface or cannot create this model (needs NNERuntimeORTDml on D3D12)"), *RuntimeName);
		return;
	}
	const double TCreate = FPlatformTime::Seconds();
	TSharedPtr<IModelRDG> RdgModel = Runtime->CreateModelRDG(ModelData);
	TSharedPtr<FRDGBenchState> S = MakeShared<FRDGBenchState>();
	S->Instance = RdgModel.IsValid() ? RdgModel->CreateModelInstanceRDG() : nullptr;
	if (!S->Instance.IsValid())
	{
		UE_LOG(LogDrivingRL, Error, TEXT("Upscaler RDG: could not create the model instance"));
		return;
	}
	S->Report.Add(FString::Printf(TEXT("%s on %s (RDG), model created in %.0f ms"), *FPaths::GetCleanFilename(ModelFile), *RuntimeName,
		(FPlatformTime::Seconds() - TCreate) * 1000.0));
	for (const FTensorDesc& D : S->Instance->GetInputTensorDescs())
	{
		S->Shapes.Add(FTensorShape::MakeFromSymbolic(D.GetShape()));
		S->Counts.Add(S->Shapes.Last().Volume());
	}
	if (S->Counts.Num() != 6)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("Upscaler RDG: expected 6 inputs"));
		return;
	}
	S->OutCount = S->Counts[5]; // output has the same shape as prev_out
	S->TimingRuns = TimingRuns;

	for (int32 t = 0;; ++t)
	{
		TArray<uint8> Raw, Exp;
		if (!FFileHelper::LoadFileToArray(Raw, *(SampleDir / FString::Printf(TEXT("f%02d_in.bin"), t)), FILEREAD_Silent) ||
			!FFileHelper::LoadFileToArray(Exp, *(SampleDir / FString::Printf(TEXT("f%02d_expected.bin"), t)), FILEREAD_Silent))
		{
			break;
		}
		TArray<float>& FIn = S->FrameInputs.AddDefaulted_GetRef();
		FIn.SetNumUninitialized(Raw.Num() / sizeof(float));
		FMemory::Memcpy(FIn.GetData(), Raw.GetData(), Raw.Num());
		TArray<float>& FExp = S->FrameExpected.AddDefaulted_GetRef();
		FExp.SetNumUninitialized(Exp.Num() / sizeof(float));
		FMemory::Memcpy(FExp.GetData(), Exp.GetData(), Exp.Num());
	}
	if (S->FrameInputs.Num() == 0)
	{
		UE_LOG(LogDrivingRL, Error, TEXT("Upscaler RDG: no sample frames in %s"), *SampleDir);
		return;
	}

	ENQUEUE_RENDER_COMMAND(DrivingUpscalerRDGBenchmark)([S, RdgModel](FRHICommandListImmediate& RHICmdList)
	{
		RunRDGOnRenderThread(RHICmdList, *S);
	});
	FlushRenderingCommands(); // wait for the render thread: it's a benchmark

	const FTensorShape& Prev = S->Shapes[5];
	const int32 H = static_cast<int32>(Prev.GetData()[2]), W = static_cast<int32>(Prev.GetData()[3]);
	for (int32 t = 0; t < S->Outputs.Num(); ++t)
	{
		SavePlanarRgbPng(SampleDir / FString::Printf(TEXT("f%02d_ue_rdg.png"), t), S->Outputs[t], W, H);
	}
	const FString ReportFile = FPaths::GetPath(ModelFile) / FString::Printf(TEXT("ue_benchmark_%s_%s_rdg.txt"), *FPaths::GetBaseFilename(ModelFile), *RuntimeName);
	FFileHelper::SaveStringArrayToFile(S->Report, *ReportFile);
	UE_LOG(LogDrivingRL, Display, TEXT("Upscaler RDG: %s -> %s"), S->bOk ? TEXT("done") : TEXT("FAILED"), *ReportFile);
}
