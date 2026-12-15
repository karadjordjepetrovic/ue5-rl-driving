#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "DrivingUpscalerBenchmark.generated.h"

class UNNEModelData;
namespace UE::NNE { class IModelInstanceRunSync; class IModelGPU; class IModelCPU; }

/**
 * Phase 5C: runs the exported temporal upscaler (ml/export_onnx.py) inside Unreal through NNE.
 *
 * On Play it loads the .onnx file, runs the exported test sequence frame by frame (feeding its own
 * output back as history, like the game would), checks every frame against PyTorch's output,
 * writes the engine's frames as PNG next to the sample, and then times repeated inference.
 * Results go to the log and to <export folder>/ue_benchmark_<runtime>.txt.
 */
UCLASS()
class DRIVINGRL_API ADrivingUpscalerBenchmark : public AActor
{
	GENERATED_BODY()

public:
	ADrivingUpscalerBenchmark();

	UPROPERTY(EditAnywhere, Category = "Upscaler")
	bool bRunOnPlay = true;

	/** .onnx file, relative to the project folder (or absolute). */
	UPROPERTY(EditAnywhere, Category = "Upscaler")
	FString ModelPath = TEXT("ml/exports/tu2/tu2_fp16.onnx");

	/** Folder with fNN_in.bin / fNN_expected.bin written by export_onnx.py. */
	UPROPERTY(EditAnywhere, Category = "Upscaler")
	FString SamplePath = TEXT("ml/exports/tu2/sample");

	/** NNERuntimeORTDml = GPU (DirectX 12), NNERuntimeORTCpu = CPU. */
	UPROPERTY(EditAnywhere, Category = "Upscaler")
	FString RuntimeName = TEXT("NNERuntimeORTDml");

	/** Timed inferences after the correctness check (plus 10 warm-up runs). */
	UPROPERTY(EditAnywhere, Category = "Upscaler", meta = (ClampMin = 1))
	int32 TimingRuns = 200;

	/**
	 * Use the render-graph (RDG) interface: inputs, history and output stay in GPU buffers and the model
	 * runs as a pass in Unreal's render graph (no CPU copies). Off = RunSync with CPU buffers.
	 */
	UPROPERTY(EditAnywhere, Category = "Upscaler")
	bool bUseRDG = true;

	UFUNCTION(CallInEditor, Category = "Upscaler")
	void RunBenchmark();

protected:
	virtual void BeginPlay() override;

private:
	void RunBenchmarkRDG();

	/** Kept alive while the instance exists. */
	UPROPERTY(Transient)
	TObjectPtr<UNNEModelData> ModelData;

	TSharedPtr<UE::NNE::IModelGPU> GpuModel;
	TSharedPtr<UE::NNE::IModelCPU> CpuModel;

	TSharedPtr<UE::NNE::IModelInstanceRunSync> CreateInstance(const TArray<uint8>& OnnxBytes, FString& OutError);
};
