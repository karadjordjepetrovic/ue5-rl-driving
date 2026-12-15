#pragma once

#include "CoreMinimal.h"
#include "UObject/StrongObjectPtr.h"
#include "NNEModelData.h" // TStrongObjectPtr needs the complete type

namespace UE::NNE { class IModelInstanceRunSync; class IModelGPU; class IModelCPU; }

/**
 * A float32 ONNX model with static shapes, run through NNE (CPU buffers in and out).
 * Load() picks the runtime by name: NNERuntimeORTDml (GPU, DirectML) or NNERuntimeORTCpu.
 */
class DRIVINGRL_API FDrivingNNEModel
{
public:
	bool Load(const FString& OnnxFile, const FString& RuntimeName, FString& OutError);
	bool IsLoaded() const { return Instance.IsValid(); }

	/** Inputs in the model's input order, each with exactly InputCounts[i] floats; Output gets OutputCount floats. */
	bool Run(const TArray<const float*>& Inputs, float* Output);

	TArray<FString> InputNames;
	TArray<uint64> InputCounts;
	TArray<TArray<uint32>> InputShapes;
	uint64 OutputCount = 0;
	TArray<uint32> OutputShape;

private:
	TStrongObjectPtr<UNNEModelData> ModelData;
	TSharedPtr<UE::NNE::IModelGPU> GpuModel;
	TSharedPtr<UE::NNE::IModelCPU> CpuModel;
	TSharedPtr<UE::NNE::IModelInstanceRunSync> Instance;
};
