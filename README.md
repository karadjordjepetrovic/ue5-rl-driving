# DriveAgents

Autonomous driving agents trained with reinforcement learning in **Unreal Engine 5.8**, written entirely in **C++** with the Learning Agents plugin (no Blueprint graphs), and a **neural temporal upscaler** trained on the simulator's camera frames and running live inside the engine.

The project started as a C++ rebuild of Epic's [Learning to Drive](https://dev.epicgames.com/community/learning/tutorials/qj2O/unreal-engine-learning-to-drive) tutorial and grew into a small simulation study of what a self-driving stack needs: realistic sensors instead of map data, safe behaviour around other cars, and measurable, repeatable evaluation. Phase 5 turns the simulator into a synthetic-data factory for real-time graphics ML: a 640×360 render is reconstructed to 1280×720 by a small recurrent network (PyTorch → ONNX → Unreal NNE on the GPU) — see [Neural upscaling](#neural-upscaling-phase-5) or the standalone write-up [`docs/neural-upscaler.md`](docs/neural-upscaler.md).

## Results at a glance

**Lap driving (alone, 914 m Time Trial circuit)**

| Driver | Inputs | Mean lap | Spread |
|---|---|---|---|
| Scripted baseline (pure pursuit) | whole track spline | 57.9 s | 0.10 s |
| Stage A policy (tutorial observations) | closest track point + velocity | 37.3 s | 0.07 s |
| **B60 policy** | 60 m of track ahead + velocity, no memory | **29.5 s** | **0.08 s** |

The best lone driver laps **49% faster** than the hand-written controller and is fully deterministic.

**Driving among other cars (24 cars with top speeds spread 70–160 km/h, collisions on, 10 min)**

| Policy | What the car sees | Collisions / km | Clean overtakes | Off-tracks | Mean lap |
|---|---|---|---|---|---|
| v4 | track map + 36-ray ring | 4.53 | 53% | 201 | 34.9 s |
| L5b | lane sensor + parallel rays | 1.64 | 82% | 190 | 35.5 s |
| v6 | + own top speed and controls | 0.63 | 89% | **10** | 37.9 s |
| **v7** | + droplet LiDAR (24 rays) | **0.41** | **93%** | 87 | 38.5 s |

From v4 to v7, collisions per km dropped **91%** while the agents moved from a perfect map to sensor-style inputs only. Full details for every run are in [`docs/experiments.md`](docs/experiments.md).

**Imitation learning (Dec 10–11).** A recording pipeline (a map-based teacher policy drives, the sensor-only student's inputs and the teacher's controls are recorded) and behaviour cloning work end to end, but neither the pure clone nor clone + PPO fine-tuning could finish a lap (≈3.5 collisions/km, >1,900 off-tracks in 10 min) — far behind PPO from scratch. The teacher relied on map information the student can't observe, and the clone never saw recoveries. Details in experiments #18–#19.

## Neural upscaling (Phase 5)

The game renders a cheap **640×360** frame (a quarter of the pixels) with a sub-pixel jitter; a small network reconstructs **1280×720** using depth, motion vectors and its own previous output — the same idea as DLSS / FSR / XeSS. The whole loop is built here: data, training, evaluation, export, in-engine inference, profiling.

![Input (bilinear) | neural upscaler | native, zoomed 2x](docs/images/upscaler_comparison.png)

*Same frame, zoomed 2×: the 640×360 input stretched with bilinear (jagged kerb, broken grid lines), the neural upscaler (tu2), and the native 1280×720 render. Videos: [three panels](docs/videos/upscaler_three_panel.mp4), [zoomed](docs/videos/upscaler_three_panel_zoom.mp4).*

**Pipeline**

1. **Synthetic dataset (C++).** A camera rig on the RL agents' cars renders, per frame, a jittered 640×360 input (no anti-aliasing), a 2× supersampled 1280×720 target and depth, plus exact labels (camera pose, lane ahead, other cars' poses and velocities). 8-frame sequences at a fixed 30 Hz, randomised sun and fog, exposure chosen per sequence. Dataset v1: 4,800 frames ([format](docs/dataset_format.md)).
2. **Exact motion vectors (Python)** from depth + camera poses + other cars' poses, with a disocclusion mask; checked by warping the previous frame (21.6 → 30.1 dB).
3. **Model (PyTorch).** A U-Net at input resolution sees the jittered frame, depth, motion and the previous output warped to the current frame; per output pixel it predicts a blend weight between that history and a bilinear upscale, plus a residual. Trained on random 8-frame crops with an L1 loss and a temporal loss (the frame-to-frame change must match the target's).
4. **Distillation.** A 0.28M-parameter student (ts1) trained on the target *and* the 1.1M-parameter teacher's (tu2) outputs.
5. **Export and in-engine inference.** One recurrent step exported to ONNX (fp16 U-Net, fp32 warping), verified against PyTorch in ONNX Runtime and inside Unreal (fp32 identical, fp16 84–90 dB). Runs through NNE on DirectML, first with CPU buffers (RunSync), then as a **render-graph (RDG) pass** with all tensors on the GPU.
6. **Live in the game, on the GPU.** Compute shaders (HLSL) pack the capture and depth into the model's inputs and compute motion vectors; the model runs as an RDG pass; its output goes straight to a texture. History never leaves the GPU.

**Quality** (held-out test set, 50 sequences, 640×360 → 1280×720)

| Method | Parameters | PSNR | SSIM | Flicker ↓ |
|---|---|---|---|---|
| Bicubic | — | 33.88 dB | 0.9451 | 2.19 |
| Bilinear | — | 34.38 dB | 0.9538 | 1.86 |
| tu1 | 0.50M | 35.57 dB | 0.9620 | 1.35 |
| **ts1** (distilled from tu2) | **0.28M** | 35.94 dB | 0.9644 | 1.35 |
| **tu2** | 1.12M | **36.52 dB** | **0.9693** | **1.28** |

Flicker: mean difference between the output's and the target's frame-to-frame change after following the motion (0–255 scale). tu2: **+2.14 dB and 31% less flicker** than bilinear; ts1 keeps 73% of that gain with a quarter of the parameters, and beats tu1 at half its size.

**Speed** (RTX 3070, one 720p frame, batch 1)

| Model | Path | ms / frame |
|---|---|---|
| tu2 | NNE CPU (ONNX Runtime) | 211.6 |
| tu2 | PyTorch CUDA, fp16 | 12.5 |
| tu2 | NNE DirectML, RunSync (CPU ↔ GPU copies), fp16 | 10.5 |
| tu2 | NNE DirectML, **RDG (data on the GPU)**, fp16 | 6.4 |
| **ts1** | NNE DirectML, RDG, fp16 | **4.1** |

**Live demo** (editor, all on the GPU): 36 fps with tu2, 41 fps with ts1 — the game thread costs under 1 ms; the frame is now limited by the render thread preparing three scene renders. The first GPU version ran at 9–18 fps: `stat gpu` showed 28 of 47 ms going to **volumetric clouds**, traced from scratch in every scene capture (no history to reuse) — not to the network.

**What profiling taught**
- **CPU round trips** cost ~4 ms of tu2's 10.5 ms; keeping tensors on the GPU (RDG) removed them.
- **The network isn't all of the cost:** an 8× smaller network is only 2.6× faster in PyTorch — ~3–4 ms go to full-resolution work (warping, blending) and kernel launches, the next thing to fuse into one shader.
- **Scene captures are expensive** for effects that rely on temporal history (clouds); the upscaler itself was a small part of the frame.

**Honest limits.** The model is still softer than native (thin road lines and distant cars), with slight ghosting on moving cars and moving shadows. 4.1 ms is not yet a shippable budget (production upscalers aim at ~1 ms); next are fusing the full-resolution operations into one compute shader, sharper losses (edges/SSIM) and neighbourhood clamping against ghosting.

## What the agent sees and does (v7)

| Input | Values | Real-car equivalent |
|---|---|---|
| Lane sensor | offset in lane, heading error (sin, cos), distance to left/right road edge, road curvature at 0–50 m | camera lane detection |
| Velocity | forward, sideways, vertical | wheel odometry / IMU |
| Ego state | own top speed, current steering, current throttle/brake | vehicle CAN bus |
| Droplet LiDAR, 24 rays | per ray: distance to hit, hit-a-car flag, closing speed | LiDAR + radar |

**Actions:** steering and throttle/brake (both −1…1), 10 times per second.

**Rewards:** speed along the track, minus penalties for leaving the track, flipping, crashing (scaled by crash speed, smaller when the other car is to blame), staying in contact, getting too close, low time-to-collision and tailgating; plus a bonus for clean overtakes. Leaving the track, a hard at-fault crash, flipping, or 2 s of continuous contact end the episode.

## How it is built

All code is in the `DrivingRL` module (`Source/DrivingRL`):

| Folder | Contents |
|---|---|
| `Vehicle/` | `ADrivingPawn` (Chaos vehicle set up in C++, collision tracking with blame, speed limiter, autopilot for traffic), wheel classes |
| `Track/` | `ATrackSpline` (closed-loop track; can copy a landscape road spline) |
| `Sensors/` | `URaySensorComponent` (ring, parallel and droplet ray patterns, noise and dropout options) |
| `RL/` | `UDrivingInteractor` (observations and actions), `UDrivingTrainingEnv` (rewards, episode ends, resets), `ADrivingTrainingManager` (spawns agents; Train, Infer, Record and Clone modes), `UDrivingRecordController` (records whoever drives), `FOvertakeTracker` |
| `Traffic/` | `UDrivingTrafficComponent` (scripted slower cars) |
| `Baseline/` | pure-pursuit controller (the scripted baseline, also drives traffic) |
| `Eval/` | `ADrivingEvalManager` (fixed or seeded starts, flying laps, off-track and collision diagnostics, CSV output) |
| `Capture/` | `UDrivingCameraRig` (jittered low-res input, supersampled target, depth; per-sequence exposure), `ADrivingDatasetRecorder` (sequences, labels, PNG / half-float depth / JSON on background threads) |
| `Inference/` | `FDrivingNNEModel` (ONNX through NNE), `ADrivingUpscalerBenchmark` (correctness vs PyTorch + timing, RunSync or RDG), `ADrivingLiveUpscaler` (live upscaling: GPU path with RDG, or CPU path with frame recording) |

The `DrivingRLShaders` module (`Source/DrivingRLShaders`, loads at PostConfigInit) holds the compute shaders in `Shaders/DrivingUpscaler.usf`: pack inputs, motion vectors, unpack output.

The `ml/` folder is the PyTorch side of Phase 5 (data loader and motion vectors, training with distillation, evaluation, ONNX export, benchmarks, videos) — see [`ml/README.md`](ml/README.md). It runs in the editor's bundled Python (PyTorch with CUDA).

PPO training runs in Learning Agents' trainer subprocess (UE's bundled Python and PyTorch). Trained networks are stored as data assets in `Content/Learning`.

## Running it

1. Open `DriveAgents.uproject` (UE 5.8, Visual Studio 2022) and build **Development Editor**.
2. Open `Lvl_EvalTimetrial`.
3. **Train:** select `DrivingTrainingManager`, set `Mode` = Train, pick the observation and sensor options, assign four network data assets and press Play. Set `DrivingEvalManager → Run On Play` off.
4. **Evaluate:** set the training manager's `Mode` = Disabled, select `DrivingEvalManager`, use the same observation settings and networks as training, and press Play. Results go to the log and `Saved/Eval/` (one CSV per run plus `summary.csv`).

**Neural upscaler** (with the training manager in `Infer` mode so the cars drive):

1. **Record a dataset:** place a `DrivingDatasetRecorder` and press Play → `Saved/Datasets/<name>_<time>/`.
2. **Train and evaluate** (editor Python, see [`ml/README.md`](ml/README.md)): `prepare.py` (motion vectors), `train.py` (`--teacher` for distillation), `evaluate.py`, `export_onnx.py`.
3. **In the engine:** `DrivingUpscalerBenchmark` checks the exported model against PyTorch and times it; `DrivingLiveUpscaler` upscales the camera of a driving car live (`stat gpu` for the GPU passes; `r.VolumetricCloud 0` removes the cloud cost of the captures). Needs the NNERuntimeORT plugin and D3D12.

## Documents

- [`docs/experiments.md`](docs/experiments.md): every training run and evaluation, newest first
- [`docs/parity.md`](docs/parity.md): tutorial values and where this project deliberately differs
- [`docs/dataset_format.md`](docs/dataset_format.md): the camera dataset (layout, labels, projection)
- [`ml/README.md`](ml/README.md): the PyTorch side of the upscaler

## Next

- Upscaler: fuse the full-resolution steps into one compute shader, sharper losses, neighbourhood clamping against ghosting; then camera perception — a CNN that predicts the lane and nearby cars from the dashcam image so the agents drive from pixels instead of the perfect lane sensor.

- Imitation learning, revisited: DAgger (the student drives, a teacher labels) with a teacher that sees what the student sees, or human demonstrations.
- Off-track hotspots of the sensor-only agents, and convoys that still form during training.
- Sensor noise and latency, more tracks for generalisation.
