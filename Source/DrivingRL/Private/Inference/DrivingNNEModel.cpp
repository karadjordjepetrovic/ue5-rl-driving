#include "Inference/DrivingNNEModel.h"

#include "NNE.h"
#include "NNEModelData.h"
#include "NNERuntimeCPU.h"
#include "NNERuntimeGPU.h"
#include "NNERuntimeRunSync.h"
#include "NNETypes.h"
#include "Misc/FileHelper.h"

using namespace UE::NNE;

bool FDrivingNNEModel::Load(const FString& OnnxFile, const FString& RuntimeName, FString& OutError)
{
	TArray<uint8> Bytes;
	if (!FFileHelper::LoadFileToArray(Bytes, *OnnxFile))
	{
		OutError = FString::Printf(TEXT("cannot read %s"), *OnnxFile);
		return false;
	}
	ModelData.Reset(NewObject<UNNEModelData>());
	ModelData->Init(TEXT("onnx"), TConstArrayView64<uint8>(Bytes.GetData(), Bytes.Num()));
	TObjectPtr<UNNEModelData> Data = ModelData.Get();

	if (TWeakInterfacePtr<INNERuntimeGPU> Gpu = GetRuntime<INNERuntimeGPU>(RuntimeName); Gpu.IsValid())
	{
		if (Gpu->CanCreateModelGPU(Data) == EResultStatus::Ok)
		{
			GpuModel = Gpu->CreateModelGPU(Data);
			if (GpuModel.IsValid())
			{
				Instance = GpuModel->CreateModelInstanceGPU();
			}
		}
	}
	else if (TWeakInterfacePtr<INNERuntimeCPU> Cpu = GetRuntime<INNERuntimeCPU>(RuntimeName); Cpu.IsValid())
	{
		if (Cpu->CanCreateModelCPU(Data) == EResultStatus::Ok)
		{
			CpuModel = Cpu->CreateModelCPU(Data);
			if (CpuModel.IsValid())
			{
				Instance = CpuModel->CreateModelInstanceCPU();
			}
		}
	}
	else
	{
		OutError = FString::Printf(TEXT("runtime %s not found. Available: %s (enable the NNERuntimeORT plugin)"),
			*RuntimeName, *FString::Join(GetAllRuntimeNames(), TEXT(", ")));
		return false;
	}
	if (!Instance.IsValid())
	{
		OutError = FString::Printf(TEXT("%s could not create the model"), *RuntimeName);
		return false;
	}

	TArray<FTensorShape> Shapes;
	for (const FTensorDesc& D : Instance->GetInputTensorDescs())
	{
		if (!D.GetShape().IsConcrete())
		{
			OutError = FString::Printf(TEXT("input %s has a dynamic shape"), *D.GetName());
			Instance.Reset();
			return false;
		}
		Shapes.Add(FTensorShape::MakeFromSymbolic(D.GetShape()));
		InputNames.Add(D.GetName());
		InputCounts.Add(Shapes.Last().Volume());
		InputShapes.Add(TArray<uint32>(Shapes.Last().GetData()));
	}
	if (Instance->SetInputTensorShapes(Shapes) != EResultStatus::Ok)
	{
		OutError = TEXT("SetInputTensorShapes failed");
		Instance.Reset();
		return false;
	}
	OutputCount = Instance->GetOutputTensorShapes()[0].Volume();
	OutputShape = TArray<uint32>(Instance->GetOutputTensorShapes()[0].GetData());
	return true;
}

bool FDrivingNNEModel::Run(const TArray<const float*>& Inputs, float* Output)
{
	if (!Instance.IsValid() || Inputs.Num() != InputCounts.Num())
	{
		return false;
	}
	TArray<FTensorBindingCPU, TInlineAllocator<8>> In;
	for (int32 i = 0; i < Inputs.Num(); ++i)
	{
		In.Add({ const_cast<float*>(Inputs[i]), InputCounts[i] * sizeof(float) });
	}
	FTensorBindingCPU Out{ Output, OutputCount * sizeof(float) };
	return Instance->RunSync(In, MakeArrayView(&Out, 1)) == EResultStatus::Ok;
}
