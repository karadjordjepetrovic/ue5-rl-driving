#include "DrivingUpscalerPasses.h"

#include "GlobalShader.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "ShaderCore.h"
#include "ShaderParameterStruct.h"
#include "ProfilingDebugging/RealtimeGPUProfiler.h"

class FDrivingRLShadersModule : public IModuleInterface
{
public:
	virtual void StartupModule() override
	{
		// <Project>/Shaders/*.usf are addressed as /DrivingRL/*.usf
		AddShaderSourceDirectoryMapping(TEXT("/DrivingRL"), FPaths::ConvertRelativePathToFull(FPaths::Combine(FPaths::ProjectDir(), TEXT("Shaders"))));
	}
};
IMPLEMENT_MODULE(FDrivingRLShadersModule, DrivingRLShaders);

DECLARE_GPU_STAT_NAMED(DrivingUpscalerInputs, TEXT("Driving upscaler: inputs + motion"));
DECLARE_GPU_STAT_NAMED(DrivingUpscalerOutput, TEXT("Driving upscaler: output"));
DECLARE_GPU_STAT_NAMED(DrivingSegOverlay, TEXT("Driving segmentation: overlay"));
DECLARE_GPU_STAT_NAMED(DrivingPackMask, TEXT("Driving perception: pack mask"));

class FDrivingPackInputsCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FDrivingPackInputsCS);
	SHADER_USE_PARAMETER_STRUCT(FDrivingPackInputsCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER(FIntPoint, Size)
		SHADER_PARAMETER(uint32, bSrgbEncode)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, ColorTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, DepthTex)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<float>, Inp)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<float>, DepthOut)
	END_SHADER_PARAMETER_STRUCT()
};
IMPLEMENT_GLOBAL_SHADER(FDrivingPackInputsCS, "/DrivingRL/DrivingUpscaler.usf", "PackInputsCS", SF_Compute);

class FDrivingMotionCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FDrivingMotionCS);
	SHADER_USE_PARAMETER_STRUCT(FDrivingMotionCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER(FIntPoint, Size)
		SHADER_PARAMETER(float, Focal)
		SHADER_PARAMETER(uint32, bHistory)
		SHADER_PARAMETER(uint32, NumCars)
		SHADER_PARAMETER(FMatrix44f, CamToWorld)
		SHADER_PARAMETER(FMatrix44f, WorldToPrevCam)
		SHADER_PARAMETER(FMatrix44f, OwnWorldToLocal)
		SHADER_PARAMETER(FMatrix44f, OwnPrevLocalToWorld)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FDrivingCarMotionGPU>, Cars)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<float>, DepthCur)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<float>, DepthPrev)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<float>, Motion)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<float>, Valid)
	END_SHADER_PARAMETER_STRUCT()
};
IMPLEMENT_GLOBAL_SHADER(FDrivingMotionCS, "/DrivingRL/DrivingUpscaler.usf", "MotionCS", SF_Compute);

class FDrivingUnpackOutputCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FDrivingUnpackOutputCS);
	SHADER_USE_PARAMETER_STRUCT(FDrivingUnpackOutputCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER(FIntPoint, OutSize)
		SHADER_PARAMETER(uint32, bLinearize)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<float>, Output)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, OutTex)
	END_SHADER_PARAMETER_STRUCT()
};
IMPLEMENT_GLOBAL_SHADER(FDrivingUnpackOutputCS, "/DrivingRL/DrivingUpscaler.usf", "UnpackOutputCS", SF_Compute);

void AddUpscalerInputPasses(FRDGBuilder& GraphBuilder, const FDrivingUpscalerFrameGPU& Frame,
	FRDGBufferRef Inp, FRDGBufferRef DepthCur, FRDGBufferRef DepthPrev, FRDGBufferRef Motion, FRDGBufferRef Valid)
{
	RDG_EVENT_SCOPE_STAT(GraphBuilder, DrivingUpscalerInputs, "DrivingUpscalerInputs");
	FGlobalShaderMap* ShaderMap = GetGlobalShaderMap(GMaxRHIFeatureLevel);
	const FIntVector Groups = FComputeShaderUtils::GetGroupCount(Frame.Size, FIntPoint(8, 8));

	{
		FDrivingPackInputsCS::FParameters* P = GraphBuilder.AllocParameters<FDrivingPackInputsCS::FParameters>();
		P->Size = Frame.Size;
		P->bSrgbEncode = Frame.bColorIsSrgbTexture ? 1u : 0u;
		P->ColorTex = Frame.Color;
		P->DepthTex = Frame.Depth;
		P->Inp = GraphBuilder.CreateUAV(Inp, PF_R32_FLOAT);
		P->DepthOut = GraphBuilder.CreateUAV(DepthCur, PF_R32_FLOAT);
		FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("DrivingUpscaler.PackInputs"),
			TShaderMapRef<FDrivingPackInputsCS>(ShaderMap), P, Groups);
	}
	{
		TArray<FDrivingCarMotionGPU> Cars = Frame.Cars;
		const uint32 NumCars = Cars.Num();
		if (Cars.Num() == 0)
		{
			Cars.AddZeroed(); // a structured buffer can't be empty
		}
		FRDGBufferRef CarBuffer = CreateStructuredBuffer(GraphBuilder, TEXT("DrivingUpscaler.Cars"), sizeof(FDrivingCarMotionGPU), Cars.Num(),
			Cars.GetData(), Cars.Num() * sizeof(FDrivingCarMotionGPU));

		FDrivingMotionCS::FParameters* P = GraphBuilder.AllocParameters<FDrivingMotionCS::FParameters>();
		P->Size = Frame.Size;
		P->Focal = Frame.Focal;
		P->bHistory = Frame.bHistory ? 1u : 0u;
		P->NumCars = NumCars;
		P->CamToWorld = Frame.CamToWorld;
		P->WorldToPrevCam = Frame.WorldToPrevCam;
		P->OwnWorldToLocal = Frame.OwnWorldToLocal;
		P->OwnPrevLocalToWorld = Frame.OwnPrevLocalToWorld;
		P->Cars = GraphBuilder.CreateSRV(CarBuffer);
		P->DepthCur = GraphBuilder.CreateSRV(DepthCur, PF_R32_FLOAT);
		P->DepthPrev = GraphBuilder.CreateSRV(DepthPrev, PF_R32_FLOAT);
		P->Motion = GraphBuilder.CreateUAV(Motion, PF_R32_FLOAT);
		P->Valid = GraphBuilder.CreateUAV(Valid, PF_R32_FLOAT);
		FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("DrivingUpscaler.Motion"),
			TShaderMapRef<FDrivingMotionCS>(ShaderMap), P, Groups);
	}
}

void AddUpscalerOutputPass(FRDGBuilder& GraphBuilder, FRDGBufferRef Output, FRDGTextureRef OutTexture, FIntPoint OutSize, bool bLinearize)
{
	RDG_EVENT_SCOPE_STAT(GraphBuilder, DrivingUpscalerOutput, "DrivingUpscalerOutput");
	FGlobalShaderMap* ShaderMap = GetGlobalShaderMap(GMaxRHIFeatureLevel);
	FDrivingUnpackOutputCS::FParameters* P = GraphBuilder.AllocParameters<FDrivingUnpackOutputCS::FParameters>();
	P->OutSize = OutSize;
	P->bLinearize = bLinearize ? 1u : 0u;
	P->Output = GraphBuilder.CreateSRV(Output, PF_R32_FLOAT);
	P->OutTex = GraphBuilder.CreateUAV(OutTexture);
	FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("DrivingUpscaler.UnpackOutput"),
		TShaderMapRef<FDrivingUnpackOutputCS>(ShaderMap), P, FComputeShaderUtils::GetGroupCount(OutSize, FIntPoint(8, 8)));
}

class FDrivingSegOverlayCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FDrivingSegOverlayCS);
	SHADER_USE_PARAMETER_STRUCT(FDrivingSegOverlayCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER(FIntPoint, OutSize)
		SHADER_PARAMETER(uint32, bLinearize)
		SHADER_PARAMETER(float, SegOpacity)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<float>, Output)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<float>, Classes)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, SegTex)
	END_SHADER_PARAMETER_STRUCT()
};
IMPLEMENT_GLOBAL_SHADER(FDrivingSegOverlayCS, "/DrivingRL/DrivingUpscaler.usf", "SegOverlayCS", SF_Compute);

void AddSegOverlayPass(FRDGBuilder& GraphBuilder, FRDGBufferRef Output, FRDGBufferRef Classes, FRDGTextureRef OutTexture,
	FIntPoint OutSize, bool bLinearize, float Opacity)
{
	RDG_EVENT_SCOPE_STAT(GraphBuilder, DrivingSegOverlay, "DrivingSegOverlay");
	FGlobalShaderMap* ShaderMap = GetGlobalShaderMap(GMaxRHIFeatureLevel);
	FDrivingSegOverlayCS::FParameters* P = GraphBuilder.AllocParameters<FDrivingSegOverlayCS::FParameters>();
	P->OutSize = OutSize;
	P->bLinearize = bLinearize ? 1u : 0u;
	P->SegOpacity = Opacity;
	P->Output = GraphBuilder.CreateSRV(Output, PF_R32_FLOAT);
	P->Classes = GraphBuilder.CreateSRV(Classes, PF_R32_FLOAT);
	P->SegTex = GraphBuilder.CreateUAV(OutTexture);
	FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("DrivingSegmentation.Overlay"),
		TShaderMapRef<FDrivingSegOverlayCS>(ShaderMap), P, FComputeShaderUtils::GetGroupCount(OutSize, FIntPoint(8, 8)));
}

class FDrivingPackMaskCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FDrivingPackMaskCS);
	SHADER_USE_PARAMETER_STRUCT(FDrivingPackMaskCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER(FIntPoint, OutSize)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<float>, Classes)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>, PackedMask)
	END_SHADER_PARAMETER_STRUCT()
};
IMPLEMENT_GLOBAL_SHADER(FDrivingPackMaskCS, "/DrivingRL/DrivingUpscaler.usf", "PackMaskCS", SF_Compute);

void AddPackMaskPass(FRDGBuilder& GraphBuilder, FRDGBufferRef Classes, FRDGBufferRef Packed, FIntPoint OutSize)
{
	RDG_EVENT_SCOPE_STAT(GraphBuilder, DrivingPackMask, "DrivingPackMask");
	FGlobalShaderMap* ShaderMap = GetGlobalShaderMap(GMaxRHIFeatureLevel);
	FDrivingPackMaskCS::FParameters* P = GraphBuilder.AllocParameters<FDrivingPackMaskCS::FParameters>();
	P->OutSize = OutSize;
	P->Classes = GraphBuilder.CreateSRV(Classes, PF_R32_FLOAT);
	P->PackedMask = GraphBuilder.CreateUAV(Packed, PF_R32_UINT);
	const int32 NumUints = (OutSize.X / 2) * (OutSize.Y / 2) / 4;
	FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("DrivingPerception.PackMask"),
		TShaderMapRef<FDrivingPackMaskCS>(ShaderMap), P, FIntVector(FMath::DivideAndRoundUp(NumUints, 64), 1, 1));
}
