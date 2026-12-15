# Neural temporal upscaler in Unreal Engine 5.8

A small recurrent network reconstructs 1280×720 frames from a jittered 640×360 render, using depth, motion vectors and its own previous output. On held-out data it beats bilinear upscaling by **+2.14 dB with 31% less flicker**, and a distilled version runs inside Unreal Engine in **4.1 ms per frame** on an RTX 3070, with the whole loop on the GPU. Everything was built for this project: the synthetic dataset, training, evaluation, ONNX export, in-engine inference and profiling.

## What it looks like

![Input (bilinear) | neural upscaler | native, zoomed 2x](images/upscaler_comparison.png)

The same frame, zoomed 2×. Left: the 640×360 render stretched with bilinear (jagged kerb, broken grid lines). Middle: the neural upscaler (tu2) working from that same cheap frame. Right: the native 1280×720 render, supersampled — the reference the network learns to match.

Videos: [zoomed](videos/upscaler_three_panel_zoom.mp4) · [full frame](videos/upscaler_three_panel.mp4)

## Pipeline

The driving simulator from the RL part of the project (UE 5.8, C++) became a synthetic-data factory: trained agents drive, a camera on their cars records frames with exact ground truth.

1. **Dataset (C++).** Per frame: a 640×360 input with Halton sub-pixel jitter and no anti-aliasing, a 1280×720 target rendered at 2× and downsampled, depth, and labels (camera pose, other cars' poses). 8-frame sequences at 30 Hz, randomised sun and fog, exposure set per sequence. 4,800 frames; train / val / test split by lighting block. [Format](dataset_format.md)
2. **Motion vectors (Python)** computed exactly from depth, camera poses and other cars' poses, with a disocclusion mask. Warping the previous frame with them raises PSNR from 21.6 to 30.1 dB.
3. **Model (PyTorch).** A U-Net at input resolution sees the jittered frame, depth, motion and its previous output warped to the current frame. Per output pixel it predicts a blend weight between that history and a bilinear upscale, plus a residual. Loss: L1 plus a temporal term (the frame-to-frame change must match the target's).
4. **Distillation.** A 0.28M-parameter student (ts1) learns from both the target and the 1.1M-parameter teacher (tu2).
5. **Export.** One recurrent step to ONNX (fp16 U-Net, fp32 warping), verified against PyTorch in ONNX Runtime and inside Unreal.
6. **In the engine.** Unreal's NNE on DirectML, first with CPU buffers, then as a render-graph (RDG) pass. Live in the game, HLSL compute shaders pack the capture into the model's inputs and compute motion vectors; the output goes straight to a texture and the history never leaves the GPU.

## Quality

tu2 beats bilinear by **+2.14 dB with 31% less flicker** on sequences it never saw; the distilled ts1 keeps 73% of that gain with a quarter of the parameters.

| Method | Parameters | PSNR (dB) | SSIM | Flicker ↓ |
|---|---|---|---|---|
| Bicubic | — | 33.88 | 0.9451 | 2.19 |
| Bilinear | — | 34.38 | 0.9538 | 1.86 |
| tu1 | 0.50M | 35.57 | 0.9620 | 1.35 |
| ts1 (distilled from tu2) | 0.28M | 35.94 | 0.9644 | 1.35 |
| **tu2** | 1.12M | **36.52** | **0.9693** | **1.28** |

Held-out test set, 50 sequences of 8 frames, 640×360 → 1280×720, full frames run recurrently. Flicker: mean difference (0–255) between the output's and the target's frame-to-frame change after following the motion.

## Speed

Keeping all data on the GPU and distilling the model took one 720p frame from 10.5 ms to **4.1 ms** inside Unreal; the live demo runs at **41 fps** in the editor with the whole loop on the GPU.

| Model | Runtime | Precision | ms / frame |
|---|---|---|---|
| tu2 | NNE, ONNX Runtime CPU | fp32 | 211.6 |
| tu2 | PyTorch CUDA | fp16 | 12.5 |
| tu2 | NNE DirectML, CPU buffers (RunSync) | fp16 | 10.5 |
| tu2 | NNE DirectML, render graph (RDG) | fp16 | 6.4 |
| **ts1** | NNE DirectML, render graph (RDG) | fp16 | **4.1** |

RTX 3070, batch 1, median of 200 runs. Every in-engine run is checked frame by frame against PyTorch: fp32 identical, fp16 84–90 dB.

## What profiling found

- **CPU round trips cost ~4 ms of 10.5.** Copying ~28 MB of tensors per frame between CPU and GPU; running the model as a render-graph pass on GPU buffers removed it.
- **The network is not the whole cost.** An 8× smaller network is only 2.6× faster: ~3–4 ms go to full-resolution work (warping, blending) and kernel launches — the next thing to fuse into one compute shader.
- **The first GPU demo was barely faster than the CPU one (18 vs 17 fps).** `stat gpu` showed 28 of 47 ms in volumetric clouds, traced from scratch in every scene capture because captures have no history to reuse. Without them: 36 fps with tu2, 41 with ts1, game thread under 1 ms; the render thread is now the limit.

## Limits and next steps

The output is still softer than native: thin road lines and distant cars lose detail, and moving cars leave slight ghosting. 4.1 ms is not yet a shippable budget; production upscalers target about 1 ms.

- Fuse the full-resolution steps (warp, bilinear base, blend) into one compute shader.
- Sharper training: an edge or SSIM loss term.
- Less ghosting: give the model the current frame's neighbourhood colour range to reject history that doesn't fit.
- Camera perception: a CNN on the same frames predicts the lane and nearby cars, so the RL agents drive from pixels instead of a perfect lane sensor.

## Where the code is

| Part | Location |
|---|---|
| Capture and dataset recorder (C++) | `Source/DrivingRL/Capture/` |
| NNE benchmark and live upscaler (C++) | `Source/DrivingRL/Inference/` |
| Compute shaders | `Source/DrivingRLShaders/`, `Shaders/DrivingUpscaler.usf` |
| Data, training, evaluation, export (PyTorch) | [`ml/`](../ml/README.md) |
| Run-by-run log | [`experiments.md`](experiments.md), entries #21–#25 |
