#pragma once

#include "CoreMinimal.h"
#include "RenderGraphFwd.h"

/** One other car for the motion-vector pass: its points move with it between frames. */
struct FDrivingCarMotionGPU
{
	FMatrix44f WorldToLocal;      // current frame
	FMatrix44f PrevLocalToWorld;  // previous frame
	FVector4f CentreRadiusSq;     // xyz: broad-phase centre (world, cm), w: radius squared
};

struct FDrivingUpscalerFrameGPU
{
	FRDGTextureRef Color = nullptr;   // low-res jittered capture (B8G8R8A8)
	FRDGTextureRef Depth = nullptr;   // low-res scene depth capture (R32F, cm)
	bool bColorIsSrgbTexture = true;  // reading the texture returns linear colour: re-encode to the PNG values the model was trained on
	FIntPoint Size = FIntPoint(640, 360);
	float Focal = 320.0f;             // pixels
	bool bHistory = false;            // false: no previous frame (start, respawn) -> all motion invalid

	FMatrix44f CamToWorld;            // current camera (UE camera space: X forward, Y right, Z up)
	FMatrix44f WorldToPrevCam;        // previous camera
	FMatrix44f OwnWorldToLocal;       // our own car, current
	FMatrix44f OwnPrevLocalToWorld;   // our own car, previous
	TArray<FDrivingCarMotionGPU> Cars;
};

/**
 * Pack the captures into the model's planar float inputs and compute motion vectors, on the GPU
 * (same maths as ml/drivedata.py). Buffers are float buffers of the model's input sizes.
 *   Inp: 3*W*H  DepthCur: W*H (written)  DepthPrev: W*H (read)  Motion: 2*W*H  Valid: W*H
 */
DRIVINGRLSHADERS_API void AddUpscalerInputPasses(FRDGBuilder& GraphBuilder, const FDrivingUpscalerFrameGPU& Frame,
	FRDGBufferRef Inp, FRDGBufferRef DepthCur, FRDGBufferRef DepthPrev, FRDGBufferRef Motion, FRDGBufferRef Valid);

/** Model output (planar float RGB in [0,1], sRGB-encoded values) -> texture. bLinearize: write linear colour (for float render targets). */
DRIVINGRLSHADERS_API void AddUpscalerOutputPass(FRDGBuilder& GraphBuilder, FRDGBufferRef Output, FRDGTextureRef OutTexture, FIntPoint OutSize, bool bLinearize);

/** Phase 6B: upscaled image (planar float RGB, sRGB values) with the segmentation classes painted over it -> texture. */
DRIVINGRLSHADERS_API void AddSegOverlayPass(FRDGBuilder& GraphBuilder, FRDGBufferRef Output, FRDGBufferRef Classes, FRDGTextureRef OutTexture,
	FIntPoint OutSize, bool bLinearize, float Opacity);

/** Phase 6C: segmentation classes (1 float per pixel, OutSize) -> half-resolution byte mask, 4 pixels per uint32
 *  (so the buffer's bytes are the mask, row-major). Needs (OutSize.X / 2) % 4 == 0. Packed: (OutSize.X/2)*(OutSize.Y/2)/4 uints. */
DRIVINGRLSHADERS_API void AddPackMaskPass(FRDGBuilder& GraphBuilder, FRDGBufferRef Classes, FRDGBufferRef Packed, FIntPoint OutSize);
