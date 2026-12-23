# DriveAgents

Autonomous driving agents trained with reinforcement learning in **Unreal Engine 5.8**, written entirely in **C++** with the Learning Agents plugin (no Blueprint graphs), and a **neural temporal upscaler** trained on the simulator's camera frames and running live inside the engine.

The project started as a C++ rebuild of Epic's [Learning to Drive](https://dev.epicgames.com/community/learning/tutorials/qj2O/unreal-engine-learning-to-drive) tutorial and grew into a small simulation study of what a self-driving stack needs: realistic sensors instead of map data, safe behaviour around other cars, and measurable, repeatable evaluation. Phase 5 turns the simulator into a synthetic-data factory for real-time graphics ML: a 640×360 render is reconstructed to 1280×720 by a small recurrent network (PyTorch → ONNX → Unreal NNE on the GPU) — see [Neural upscaling](#neural-upscaling-phase-5) or the standalone write-up [`docs/neural-upscaler.md`](docs/neural-upscaler.md). Phases 6–7 close the loop: a segmentation network on the upscaled image plus a simulated LiDAR give the car a perception stack ([Perception](#perception-phase-6)), and agents learn to drive from it without any map, first with RL and then by learning from a map-based teacher ([Driving from perception](#driving-from-perception-phases-6d7)).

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

**Driving from perception, no map (same test)**

| Policy | How it learned | Flying laps | Off-tracks | Collisions / km | Mean speed |
|---|---|---|---|---|---|
| v7 (reference, map-based lane sensor) | PPO | 239 | 87 | 0.41 | 85 km/h |
| P6 (road rays + objects + IMU + radar) | PPO | 69 | 317 | 5.22 | 77 km/h |
| P6r (road rays only) | PPO | 49 | 280 | 7.91 | 72 km/h |
| IL2_1 (time-trial teacher, 1 DAgger round) | imitation | 53 | 426 | 5.39 | 82 km/h |
| **IL3_0** (v7 teacher, corrected road width) | imitation | **105** | **108** | 8.38 | 59 km/h |

Without a map, RL alone learns to follow the road but stalls well below v7. Learning from v7 as a teacher gets the perception-only car to stay on track almost as well as v7 (108 vs 87 off-tracks), but it drives slowly and bumps other cars; that is the open problem. Details in [Driving from perception](#driving-from-perception-phases-6d7) and experiments #26–#28.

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

## Perception (Phase 6)

The car gets a perception stack built on the Phase 5 renderer, so a policy can drive from what a real car would measure instead of the track map.

1. **Labels for free (6A).** The camera rig also renders per-pixel classes (road / car / obstacle / background) with depth-tested scene captures, keeping "road" only where the surface faces up (no tunnel walls), and a 32-channel spinning LiDAR (ray traces, parallel per channel) labelled with class and object id. Checked against each other: LiDAR points and mask agree once occlusion is handled.
2. **Segmentation network (6B).** A small U-Net with a full-resolution detail branch (~0.5M parameters) segments the *upscaled* camera image. The car's own bonnet is masked out of training and scoring. Test mIoU **72.4** on the upscaled image (car IoU 61.9), about the same as on a bilinear stretch (72.0). Exported to ONNX with the argmax inside and run through NNE directly on the upscaler's GPU output (~5 ms, 33–35 fps live).
3. **Fusion and tracking (6C).** LiDAR points the camera can see take their class from the mask; car points are clustered on a 50 cm bird's-eye grid with size and density checks, then tracked (alpha-beta filter in world space). Cars found 80% / 87% / 56% at near / mid / far range, 0.1–0.5 m position error, ~1.8 m/s velocity error.
4. **Road-edge rays (6C).** A lane-line fit failed on this track, so the road is described the way the policy needs it: 17 rays fanned ±40° ahead, each reporting how far the road goes (camera road mask projected onto a ground plane fitted to the road's LiDAR points). Median error 0.5 m against true masks.
5. **Live in Unreal.** The whole chain runs in C++ in the game (`FDrivingPerception`): GPU mask packing with async readback, parallel LiDAR traces (10–18 ms), fusion, tracking, road rays and a mini-map, at 17–21 fps together with the upscaler.

## Driving from perception (Phases 6D–7)

**Inputs without a map.** Ego state, an IMU (yaw rate, accelerations), a forward radar, the droplet LiDAR and the perception outputs: road-edge rays and the 6 nearest objects. Training uses the true values with the errors measured in 6C added (detection rates, position and velocity noise, false cars), so thousands of agent-hours stay fast; the live perception source plugs into the same inputs.

**RL from scratch (P6, P6r).** Road following works without a map, but both policies plateau below v7 and collide 12–19× more per km. Removing objects, IMU and radar (P6r) did not help, so the extra inputs were not the problem.

**Learning from a teacher (Phase 7).** A map-based teacher drives while the perception-only student's inputs and the teacher's controls are recorded; the student is trained to copy them (behaviour cloning), then **DAgger** rounds let the student drive while the teacher labels what it should have done, so the data contains recoveries from the student's own mistakes. Two findings decided the result:
- **The teacher matters.** The first teacher (a fast time-trial policy) collides ~3.5× more per minute than v7, the best driver on the test, and the student copies its habits.
- **Inputs must agree with the rules.** The road-edge rays reported the real road width (10.8 m to each side) while training and evaluation end a run at 8 m, so agents were told "road" 2.8 m past where they were punished.

Changing both together (IL2 → IL3) cut off-tracks by 75% and removed the tunnel-exit hotspot; the two effects weren't separated.

**Where it ends.** IL3_0, a plain clone of v7 with perception inputs only, finishes twice as many laps as any RL perception policy and leaves the track about as rarely as v7, but drives at 59 instead of 85 km/h and causes many contacts in traffic. A clone averages over what the teacher did when the student can't see why, which makes it cautious; DAgger rounds and a PPO fine-tune with the speed and collision rewards are the next steps (the code for both is in place).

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
| `Track/` | `ATrackSpline` (closed-loop track; can copy a landscape road spline; editor markers at any distance along the track) |
| `Sensors/` | `URaySensorComponent` (ring, parallel and droplet ray patterns, noise and dropout options) |
| `RL/` | `UDrivingInteractor` (observations and actions), `UDrivingTrainingEnv` (rewards, episode ends, resets), `ADrivingTrainingManager` (spawns agents; Train, Infer, Record and Clone modes; DAgger recording; saves the networks to disk every 30 min and when Play stops), `UDrivingRecordController` (records whoever drives), `FOvertakeTracker` |
| `Traffic/` | `UDrivingTrafficComponent` (scripted slower cars) |
| `Baseline/` | pure-pursuit controller (the scripted baseline, also drives traffic) |
| `Eval/` | `ADrivingEvalManager` (fixed or seeded starts, flying laps, off-track and collision diagnostics, CSV output; logs its inputs so a network/settings mismatch is visible) |
| `Perception/` | `FDrivingPerception` (LiDAR + mask fusion, clustering, tracking, road-edge rays) |
| `Capture/` | `UDrivingCameraRig` (jittered low-res input, supersampled target, depth; per-sequence exposure), `ADrivingDatasetRecorder` (sequences, labels, PNG / half-float depth / JSON on background threads) |
| `Inference/` | `FDrivingNNEModel` (ONNX through NNE), `ADrivingUpscalerBenchmark` (correctness vs PyTorch + timing, RunSync or RDG), `ADrivingLiveUpscaler` (live upscaling: GPU path with RDG, or CPU path with frame recording) |

The `DrivingRLShaders` module (`Source/DrivingRLShaders`, loads at PostConfigInit) holds the compute shaders in `Shaders/DrivingUpscaler.usf`: pack inputs, motion vectors, unpack output.

The `ml/` folder is the PyTorch side of Phases 5–6 (upscaler, then segmentation, fusion, tracking and road-edge ray prototypes) (data loader and motion vectors, training with distillation, evaluation, ONNX export, benchmarks, videos) — see [`ml/README.md`](ml/README.md). It runs in the editor's bundled Python (PyTorch with CUDA).

PPO training runs in Learning Agents' trainer subprocess (UE's bundled Python and PyTorch). Trained networks are stored as data assets in `Content/Learning`.

## Running it

1. Open `DriveAgents.uproject` (UE 5.8, Visual Studio 2022) and build **Development Editor**.
2. Open `Lvl_EvalTimetrial`.
3. **Train:** select `DrivingTrainingManager`, set `Mode` = Train, pick the observation and sensor options, assign four network data assets and press Play. Set `DrivingEvalManager → Run On Play` off.
4. **Imitation learning:** `Mode` = Record with a teacher (its own networks and inputs under *Imitation → Teacher*; tick *DAgger* to let the student drive), then `Mode` = Clone on the recording. The student's inputs are the top-level observation settings — keep map inputs (lane sensor, look-ahead, track observation) off for a perception-only student.
5. **Evaluate:** set the training manager's `Mode` = Disabled, select `DrivingEvalManager`, use the same observation settings and networks as training, and press Play. Results go to the log and `Saved/Eval/` (one CSV per run plus `summary.csv`).

**Neural upscaler** (with the training manager in `Infer` mode so the cars drive):

1. **Record a dataset:** place a `DrivingDatasetRecorder` and press Play → `Saved/Datasets/<name>_<time>/`.
2. **Train and evaluate** (editor Python, see [`ml/README.md`](ml/README.md)): `prepare.py` (motion vectors), `train.py` (`--teacher` for distillation), `evaluate.py`, `export_onnx.py`.
3. **In the engine:** `DrivingUpscalerBenchmark` checks the exported model against PyTorch and times it; `DrivingLiveUpscaler` upscales the camera of a driving car live (`stat gpu` for the GPU passes; `r.VolumetricCloud 0` removes the cloud cost of the captures). Needs the NNERuntimeORT plugin and D3D12.

## Documents

- [`docs/experiments.md`](docs/experiments.md): every training run and evaluation, newest first
- [`docs/parity.md`](docs/parity.md): tutorial values and where this project deliberately differs
- [`docs/dataset_format.md`](docs/dataset_format.md): the camera dataset (layout, labels, projection)
- [`ml/README.md`](ml/README.md): the PyTorch side of the upscaler

## Conclusions

- **Evaluation discipline was worth more than any single model change.** Several conclusions were wrong for a while because a setting differed between training and test (speed limits, inputs, a road width): every eval now logs its inputs, and comparisons only count on the identical test.
- **Sensor-style inputs can match a map on safety** (v7: 91% fewer collisions than the map-based v4), but **driving from perception only is much harder**: RL alone stalls, and the remaining gap is behaviour around other cars, not staying on the road.
- **Imitation needs a good teacher and recoveries.** Plain cloning from a teacher the student can't follow failed (December); a teacher close to the student's view, DAgger and consistent inputs made it work for lane keeping.
- **The simulator is the data factory.** One renderer produced the upscaler's training data, exact segmentation and LiDAR labels, and the agents' training environment — with no manual labelling.
- **Profiling beats guessing** in real-time ML: the upscaler's first live slowdown came from scene-capture clouds, not the network.

## Next

- Driving: DAgger rounds and a PPO fine-tune for IL3; the hairpin at ~700 m (most remaining off-tracks); then the same student on the live perception output instead of noisy truth.
- Upscaler: fuse the full-resolution steps into one compute shader, sharper losses, neighbourhood clamping against ghosting.
- Perception: test segmentation on real road images to measure the sim-to-real gap; sensor latency; more tracks for generalisation.
