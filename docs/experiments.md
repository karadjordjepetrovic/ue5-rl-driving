# Experiments

One entry per run. Newest first.

## #28 — IL3: v7 teacher, 8 m road rays (2026-12-22)

- **Why:** TTR3 (#27's teacher) is from the fast but crash-prone time-trial line; v7 is the best driver on the speed-limit test and still sees more than the student (map-based lane sensor, curvature to 50 m). And the truth road-edge rays used the real road half width (10.8 m) while training and eval end at 8 m — the same mismatch #13 fixed for the lane sensor — so agents were told "road" 2.8 m beyond where they get punished.
- **Recording `REC_P7b`:** v7 drives (lane sensor 50 m / 10 m, Road Half Width 800, ego, droplet 24); student inputs = P6r with **Perception Road Half Width 800**; speed limits 70-160, 16 cars + 4 traffic; 15.4 car-hours. v7 collides ~3.5x less per minute than TTR3 did. (A first attempt had the *student's* lane sensor on by mistake and was discarded.)
- **IL3_0:** clone from scratch, 10,000 iterations. Eval as #27.

| Run | Flying laps | Best | Mean | Std | Off-tracks | Collisions (at fault) | Collisions/km | Overtakes clean / dirty | Mean speed |
|---|---|---|---|---|---|---|---|---|---|
| v7 (map, RL) | 239 | 35.7 s | 38.5 s | 1.8 s | 87 | 138 (69) | 0.41 | 192 / 15 | 84.8 km/h |
| P6r (RL, road rays) | 49 | 37.4 s | 45.4 s | 9.5 s | 280 + 20 flips | 1860 (1069) | 7.91 | 236 / 973 | 71.8 km/h |
| IL2_1 (TTR3 teacher, DAgger 1) | 53 | 32.4 s | 38.4 s | 2.0 s | 426 + 13 flips | 1700 (893) | 5.39 | 390 / 526 | 81.5 km/h |
| **IL3_0 (v7 teacher, clone)** | **105** | 46.3 s | 56.3 s | 10.1 s | **108 + 8 flips** | 1644 (940) | 8.38 | 109 / 744 | 58.6 km/h |

Findings:
- **Staying on the road is almost solved:** off-tracks 426 → 108 (v7: 87), cars go ~110 s between off-tracks (IL2: ~29 s), twice as many finished laps as any perception agent. The 410 m tunnel-exit spot is gone (3 events).
- **But slow and pushy:** mean speed 59 km/h (v7 85), and most overtakes are dirty; collisions per km are the highest so far because fewer km are driven.
- 680-720 m (hairpin) is still 91 of 116 off-tracks.
- Next: DAgger rounds on `REC_P7b`, then the PPO fine-tune (speed and collision rewards).

## #27 — Phase 7: P6r retrained, IL2 clone + DAgger round 1 (2026-12-21/22)

- **P6r lost and retrained:** the Dec 18 P6r networks were never saved (only held in memory); the assets on disk were still copies of P6. Retrained overnight with the same inputs (~10.5 h, return ~186-195). The training manager now auto-saves the networks every 30 min and when Play stops (Driving|Saving).
- **Teacher recording `REC_P7`:** TTR3 (map) drives, P6r student inputs recorded (no map, droplet 24, ego, road rays, no objects/IMU/radar), speed limits 70-160, 16 cars + 4 traffic; ~27.6 car-hours.
- **IL2_0:** clone from scratch, 10,000 iterations. **IL2_1:** DAgger round 1 — the IL2_0 student drives 8 of 16 cars, the teacher labels every car (~11.9 car-hours appended), then 5,000 more cloning iterations.
- **Eval:** 24 cars, speed limits spread 70-160 km/h, no traffic, 10 min (the correct test, as V7_speeds).

| Run | Flying laps | Best | Mean | Std | Off-tracks | Collisions (at fault) | Collisions/km | Overtakes clean / dirty |
|---|---|---|---|---|---|---|---|---|
| v7 (map, RL) | 239 | 35.7 s | 38.5 s | 1.8 s | 87 | 138 (69) | 0.41 | 192 / 15 |
| P6 (RL, all perception inputs) | 69 | 38.6 s | 41.5 s | 1.9 s | 317 + 4 flips | 1538 (820) | 5.22 | 144 / 187 |
| P6r (RL, road rays only) | 49 | 37.4 s | 45.4 s | 9.5 s | 280 + 20 flips | 1860 (1069) | 7.91 | 236 / 973 |
| IL2_0 (clone) | 34 | 32.5 s | 38.8 s | 9.0 s | 433 + 12 flips | 1768 (928) | 5.63 | 350 / 518 |
| **IL2_1 (DAgger 1)** | **53** | **32.4 s** | **38.4 s** | **2.0 s** | 426 + 13 flips | 1700 (893) | 5.39 | 390 / 526 |

Findings:
- **The clone drives this time** (IL1 in #18 had no laps): road-edge rays and recording with speed limits close most of the gap between teacher and student inputs.
- **DAgger round 1 made laps consistent** (std 9.0 → 2.0 s, laps 34 → 53, mean lap equal to v7) but did not reduce off-tracks or collisions yet.
- **IL2_1 vs P6r (same inputs, RL from scratch):** fewer collisions (5.4 vs 7.9 / km), half the dirty overtakes, 7 s faster mean lap; more off-tracks.
- **Off-tracks are two spots:** 680-720 m (168) and 380-440 m (184) are 80% of IL2_1's off-tracks. At 680-720 m every perception agent leaves the track ~7.9 m from the centre line and ~1.7 m above it (P6/P6r at 9-15 km/h, i.e. stuck; IL2 at ~56 km/h); most of these are under 8 m horizontally and count as off-track only because of the height. At 380-440 m IL2 runs wide at ~73 km/h on flat ground (P6/P6r never do).
- Next: DAgger rounds 2-3 (teacher share 0.25, 0); look at 700 m in the level.

## #26 — P6: driving from perception, no map (2026-12-17/18)

- **Inputs:** ego state, IMU (yaw rate, forward / sideways acceleration), forward radar (range, closing speed, detected; +-10 deg, 150 m, line of sight), droplet LiDAR (24 rays), perception from the Truth source: road-edge rays (17, -40..+40 deg, 4-60 m) + 6 nearest objects (x, y, relative vx, vy, is car, present) within the camera's +-45 deg / 80 m, hidden ones removed, with the errors measured in Phase 6C (per-range misses, 0.3 m / 1.8 m/s noise, a fake car in 30% of observations). **No track samples, no lane sensor.** Same rewards as v7. 16 agents, 4 traffic, collisions on, speed limits 70-160 km/h. `DA_DrivingP6_*`.
- **A first run (7 h) is not valid:** with the lane sensor off the observation fell back to the 13 look-ahead track samples (the perfect map); the live upscaler also ran alongside (15-17 fps). A new switch, *Use Track Observation*, removes the map.
- **Training (~10 h, 13,700 iterations):** return -1 -> ~150 by iteration ~4,500, then a plateau at ~155-165 (v7: ~190-200). Terminations per window fell ~6x (15,800 -> 2,500). Per 30 s: clean overtakes 5 -> 21, dirty ~5, collisions flat at ~18-23 (~12-15 at fault) after the first hour.
- **Eval (`P6_speeds`):** ⚠️ **ran with speed limits off** (every car at full speed), while `V7_speeds` spread the limits over 70-160 km/h, so the v7 row is not a like-for-like comparison. Rerun with Spread Speed Limits on pending.

| Run | Flying laps | Mean lap | Lap std | Mean speed | Off-tracks | Collisions (at fault) | Collisions/km | Overtakes clean / dirty |
|---|---|---|---|---|---|---|---|---|
| v7 (perfect lane sensor) | 239 | 38.52 s | 1.76 s | 84.8 km/h | 87 | 138 (69) | 0.42 | 192 / 15 |
| P6 | 175 | 39.87 s | 0.85 s | 80.3 km/h | 179 + 2 flips | 754 (394) | 2.35 | 39 / 80 |
| P6, Truth noise off at eval | 224 | 39.64 s | 0.73 s | 80.9 km/h | 82 + 1 flip | 652 (363) | 2.06 | 15 / 58 |

Findings:
- **Road following works without a map:** laps 3.5% slower than v7, half the lap spread, half the steering changes.
- **Off-tracks are one spot:** 164 of 181 (74 of 82 without noise) at 700-720 m along the track, at a median 16 km/h, i.e. cars pushed off in a slow pile-up; elsewhere 17 vs v7's 87.
- **Avoidance is the weak point:** 5.7x more collisions per km than v7, most overtakes end in contact. Perception noise explains only ~12% of it.
- Suspects: no view of the road beside the car (road-edge rays only cover +-40 deg ahead; v7 knew its lateral position exactly), and ~60 more inputs with the same network size. Next: P6r (v7 inputs with the lane sensor replaced by road-edge rays only) to separate the two.

## #25 — ts1: distilled student upscaler (2026-12-15)

- **Setup:** U-Net channels 24/48/72 (**0.28M parameters**, a quarter of tu2), trained 40k steps (~2.8 h, 0.25 s/step) on L1 + temporal loss **plus L1 to the teacher's output** (tu2, frozen, run on the same 8-frame clip with its own history), weight 1.0. `train.py --teacher tu2`.
- **Size choice from speed first:** untrained models timed in PyTorch fp16 (speed doesn't depend on the weights): 16/32/48 4.8 ms, **24/48/72 6.6 ms**, 32/64/96 7.7 ms, tu2 48/96/144 12.5 ms. 8x fewer parameters is only 2.6x faster: ~3–4 ms is a fixed cost of the full-resolution work (bilinear base, history warp, blend) and kernel launches.

| Model | Parameters | Val PSNR / SSIM / flicker | Test PSNR / SSIM / flicker | UE RDG fp16 |
|---|---|---|---|---|
| bilinear | — | 35.62 / 0.9575 / 1.73 | 34.38 / 0.9538 / 1.86 | — |
| tu1 (#22) | 0.50M | 36.52 / 0.9645 / 1.20 | 35.57 / 0.9620 / 1.35 | — |
| **ts1** | **0.28M** | 36.90 / 0.9670 / 1.21 | 35.94 / 0.9644 / 1.35 | **4.10 ms** (latency 4.55) |
| tu2 (#22) | 1.12M | **37.52 / 0.9725 / 1.13** | **36.52 / 0.9693 / 1.28** | 6.40 ms (latency 6.83) |

Findings:
- **Distillation works:** ts1 beats tu1 (+0.37 dB on val and test) with half its parameters and the same flicker; it keeps **73% of tu2's gain** over bilinear (+1.56 of +2.14 dB on test).
- **In UE it is 36% faster than tu2** (4.1 vs 6.4 ms), verified against PyTorch at 88–90 dB per frame; ONNX Runtime fp32 export identical, fp16 within 0.0005.
- Live demo (#24) with ts1: 41 fps vs 36 with tu2 — smaller gain than the model times suggest, because the render thread now limits the frame.

## #24 — Live upscaling in the game, CPU path → GPU path, and what profiling found (2026-12-15)

`ADrivingLiveUpscaler`: camera rig on a policy-driven car, every frame jittered 640×360 capture + depth → motion vectors → model with its previous output as history → drawn over the game view (input | model). Editor, RTX 3070, Training Manager in Infer (16 agents + 4 traffic).

| Version | Per frame | fps |
|---|---|---|
| CPU path (readbacks, C++ ParallelFor motion vectors, NNE RunSync), tu2 | capture 23 ms (GPU→CPU stalls), motion 1 ms, model 10.6 ms, display 7 ms | 17 |
| GPU path (compute shaders + NNE RDG), tu2, volumetric clouds on | GPU 47 ms, of which **VolumetricCloud 28 ms** | 18 |
| GPU path, tu2, `r.VolumetricCloud 0` | GPU 17.9 ms, game thread 0.8 ms, frame 27.4 ms (render thread) | **36** |
| GPU path, **ts1**, clouds off | GPU 17.4 ms, game thread 1.0 ms, frame 24.4 ms | **41** |

- **GPU path:** new module `DrivingRLShaders` (PostConfigInit, maps `Shaders/` to `/DrivingRL`) with three compute shaders in `DrivingUpscaler.usf`: pack the capture (re-encoded to sRGB values, as in the PNGs) and depth into planar float buffers; motion vectors (same maths as `drivedata.py`, cars as a structured buffer of matrices); model output → UAV render target. The model runs as an NNE RDG pass; outputs ping-pong between two buffers, so the history never leaves the GPU. One CPU readback a second remains (exposure).
- **Profiling (`stat gpu`, `stat unit`):** the first GPU version was barely faster than the CPU path. Volumetric clouds took 28 of 47 ms: the main view reuses cloud history, but scene captures trace the clouds from scratch every frame. `r.ScreenPercentage 25` on the main view didn't help; `r.VolumetricCloud 0` doubled the frame rate. The depth capture now renders without clouds, fog and atmosphere (depth is unchanged). Our three compute passes don't appear among the top GPU costs.
- **Remaining limit:** the render thread (~25–28 ms) preparing three scene renders per frame (main view, input, depth) and submitting the DirectML pass.
- Recording 600 frames (input / model / native) from the CPU path → three-panel videos (`docs/videos/`) and the README comparison image.

## #23 — In-engine inference: ONNX export and NNE benchmarks (2026-12-15)

- **Export (`export_onnx.py`):** one recurrent step, static shapes (inputs: frame, depth, motion, valid, jitter, previous output → output). fp32, and fp16 for the U-Net only (warping stays fp32). Fix: the warp grid was exported as float64 (GridSample has no ORT kernel for it); now float32. Checked with ONNX Runtime CPU on a test sequence: fp32 identical to PyTorch.
- **`ADrivingUpscalerBenchmark`:** loads the .onnx at runtime (`UNNEModelData::Init`), runs the 8-frame test sequence recurrently (feeding its own output back), compares every frame with PyTorch, saves PNGs, times 200 runs.

| tu2, 640×360 → 1280×720, RTX 3070 | Matches PyTorch | Median ms / frame |
|---|---|---|
| NNE CPU (ORT), fp32 | ≥ 99 dB | 211.6 |
| PyTorch CUDA, fp32 / fp16 autocast (`benchmark.py`, editor closed, cuDNN benchmark) | — | 18.1 / 12.5 |
| NNE DirectML RunSync (CPU buffers in/out), fp32 | ≥ 99 dB | 14.6 |
| NNE DirectML RunSync, fp16 | 84–87 dB | 10.5 |
| **NNE DirectML RDG** (GPU buffers, history ping-pong on the GPU), fp16 | 84–87 dB | **6.4** throughput, 6.8 latency |

Findings:
- The engine computes the same model: fp32 identical, fp16 differences ≤ 0.0023 (invisible).
- **~4 ms of RunSync's 10.5 ms was copying ~28 MB per frame** between CPU and GPU; the RDG path removes it. DirectML in UE is faster than PyTorch eager on the same GPU.
- First PyTorch timings (40/66 ms) were with the editor open and cuDNN autotuning off — measure with nothing else on the GPU.

## #22 — Temporal upscaler tu1 and tu2 (2026-12-14/15)

- **Model:** recurrent; per frame a U-Net at input resolution (3 levels) sees the jittered frame, depth, motion, validity, jitter and the previous output warped by the motion vectors (space-to-depth); per output pixel it predicts a blend weight between that history and the bilinear upscale, plus a residual. The last layer starts at zero (an untrained model = 50/50 blend, a crude TAA).
- **Training:** random 128×128 input crops (256×256 target) of 8-frame sequences, left-right flips (motion and jitter x negated), batch 4, AdamW, one-cycle LR 3e-4, mixed precision; loss L1 + temporal (frame-to-frame change after warping must match the target's) on valid pixels. Validation every 1k steps on 20 val sequences, full frames, recurrent.
- Fix before the first run: invalid pixels' motion could be ±inf in float16 (points behind the previous camera) → zeroed in the loader.

| Run | Channels | Parameters | Steps / time | Val (20 seq) PSNR / SSIM / flicker |
|---|---|---|---|---|
| bilinear | — | — | — | 34.74 / 0.9545 / 1.84 |
| tu1 | 32/64/96 | 0.50M | 20k / ~95 min | 35.93 / 0.9619 / 1.26 |
| **tu2** | 48/96/144 | 1.12M | 40k / overnight | **37.02 / 0.9704 / 1.17** |

Full evaluation (`evaluate.py`, all sequences): see #25's table. tu2 test: **+2.14 dB, −31% flicker** vs bilinear.

Findings:
- **Both generalise:** the gain on the held-out test set is at least as large as on validation.
- **tu1 behaves like good TAA:** jaggies and crawling gone, but softer than the target; thin road lines lost, slight ghosting on moving cars, faint streaks near thin geometry.
- **tu2:** looked like tu1 for 13k steps, then pulled away (35.7 → 36.9 dB at 25–29k), flat for the last ~5k steps. SSIM rose most (0.962 → 0.970), i.e. more structure kept.

## #21 — Camera dataset v1, motion vectors and baselines (2026-12-14)

- **Capture (C++, `UDrivingCameraRig`, `ADrivingDatasetRecorder`):** front camera on 2 policy-driven cars (V8a2, Infer). Per frame: 640×360 input with Halton(2,3) sub-pixel jitter and no anti-aliasing, 1280×720 target rendered at 2× and box-filtered, depth (cm, float16), JSON labels (camera pose and intrinsics, jitter, ego state, lane centre to 80 m in camera space, cars within 100 m). 8-frame sequences at a fixed 30 Hz every 2 s; sun angle and fog randomised every 10 sequences. Format: `docs/dataset_format.md`.
- **Problems found in the first full captures and fixed:**
  - Ray-sensor debug lines were in the images (they are world geometry) → switched off while recording.
  - ~27% of sequences nearly black: all on the same straight — a tunnel — with a fixed daylight exposure.
  - Exposure per sequence via UE exposure settings didn't work in scene captures (clamped auto exposure and manual bias both had no reliable effect; the search ran to its limits) → brightness set with the colour-grading gain (2^stops) on top of a fixed manual exposure, measured once per sequence (log-average luminance → 0.12), shared by input and target.
- **Dataset v1** (`drive_20261214_124354`): 4,800 frames, ~8 GB, ~11 min to record; brightness median 108/255, no black sequences, exposure −1.8 to +8 stops (tunnel ~+5); input vs target within 1 level except bright skies. 535 valid sequences (no respawn, mean speed ≥ 5 km/h); splits by blocks of 10 sequences (one lighting setting each): 432 train / 53 val / 50 test.
- **Motion vectors (`drivedata.py`):** from depth + camera poses (static world), other cars' poses (their points move with them), own bonnet (zero motion); disocclusion check against the previous depth. Check (4 val sequences): warping the previous frame raises PSNR **21.6 → 30.1 dB**, 97.6% of pixels valid; the rest are moving cars' shadows and cones knocked around by cars.
- **Jitter direction** verified on real frames: bicubic +jitter 32.8 dB, no correction 31.2, −jitter 29.0.
- **Baselines (val, 53 sequences):** bilinear 35.62 dB / SSIM 0.9575 / flicker 1.73; bicubic 35.02 / 0.9498 / 2.07 — bicubic sharpens the input's aliasing, which also flickers more.

## #20 — Curriculum stage 1: driving alone with sensor-style inputs (V8 → V8a → V8a2) (2026-12-11)

Idea: learn clean, fast driving first (no other cars, collisions off, rays don't see cars, car-related rewards off), then add traffic in stage 2 from the same weights.

Fixes made on the way:
- **Respawn inside the terrain:** respawns are jittered up to 6 m sideways but used the centre-line height, so on slopes cars spawned inside the hill and fell through the world, then sat a few metres under the road (closer than the 8 m off-track distance) until the episode timed out. Respawns now trace down to the ground; a car > 5 m below the road ends its episode (training, eval, infer, record, traffic).
- **Lane sensor too abstract:** curvature (+ grade) at distances ahead only tells how sharply the road bends, not where it goes. Added **Report Polyline**: the lane centre as points (forward, sideways, height) every 5 m to 80 m in the car's frame — the format of a camera lane detector.
- **Edge distance mismatch:** the lane sensor reported edges at 10.8 m (the real road) while episodes end at 8 m. Road Half Width set to 800. (A test with 700 showed the policy hardly uses this input.)
- **Edge-margin penalty:** per step, 0 → −1 over the last 1.5 m before the 8 m limit.

| Run | Lane sensor | Training | Eval: off-tracks (10 min, 24 cars) | Flying laps | Notes |
|---|---|---|---|---|---|
| V8 | curvature + grade, 80 m / 5 m (117 inputs) | 4.4 h, return ~188 | 815 (every ~8 s) | 0 | runs wide out of corners at ~125 km/h |
| V8a | + polyline, Road Half Width 800 (168 inputs) | 2.5 h, return ~255–275 (learns ~10x faster) | 662 (every ~21 s; 63% at 280–300 m) | 0 | misses the limit by 10–20 cm: racing on the edge |
| **V8a2** | as V8a | +1.5 h from V8a with edge-margin penalty | **2** (both within 8 s of the first start) | **120** (all done in 3.2 min) | |

**V8a2 vs B60 (the map-based driver, #9), both alone, no speed limits, same eval:**

| Driver | Inputs | Best | Mean | Std | Off-tracks | Max dev | Speed | Steer change |
|---|---|---|---|---|---|---|---|---|
| B60 | map: 13 centre-line samples to 60 m + velocity (81) | 29.30 s | 29.52 s | 0.08 s | 3 | 751 cm | 104.7 km/h | 0.044 |
| **V8a2** | lane sensor (polyline + curvature + grade to 80 m) + ego state + droplet LiDAR (168) | 30.10 s | 30.29 s | 0.11 s | 2 | **543 cm** | **106.4 km/h** | **0.042** |

Findings:
- **The sensor-style driver now matches the map-based one:** 0.8 s per lap slower, as consistent, as clean, smoother steering, and it keeps a 2.5 m margin to the off-track limit that B60 didn't.
- **What made the difference:** giving the lane's *shape* (points), not just its curvature; and a reward for keeping a margin. Both were needed: polyline alone cut off-tracks only 815 → 662 because the remaining failures were 10–20 cm misses.
- Next: stage 2 — the same weights with collisions, car-detecting rays, traffic and speed limits (V8b), compared with v7 on the speed-spread test.

## #19 — IL1ft: PPO fine-tune starting from the clone (2026-12-10/11)

- **Start:** the IL1 clone (#18). PPO with the v7 observations; 16 agents, 4 traffic, speed limits **off** (same as the recording). Reinitialize Networks off, Reinitialize Critic on.
- **Attempts:**
  1. Default PPO settings: return 81 → ~129 by iteration ~1,000 (episodes ~110 → ~270 steps), then **collapsed** to ~40 with ~55-step episodes and never recovered.
  2. Gentler settings (policy LR 0.00002, epsilon clip 0.1, grad clipping, critic warmup 500): started already damaged (~34) and crept to ~85.
  3. Same with LR 0.00005: dropped below 0 within 100 iterations.
  - **Cause of 2 and 3:** in Learning Agents 5.8 *Critic Warmup Iterations* runs N × 25 critic updates on the first batch, and they also update the **encoder shared with the policy** — 500 warmup iterations overwrite the clone's features before PPO starts. Use 0 (or the default 8) when fine-tuning a cloned policy.
  4. **Final run:** warmup 0, policy LR 0.00005, epsilon clip 0.1, grad clipping 0.5, overnight (~9,000 iterations). Return 26 → peak ~76 at iteration ~2,400, then slowly **declined** to ~50; episodes stayed at ~70–90 steps.
- **Eval `IL1ft_speeds`:** same test as #12–#18 (24 cars, speeds spread 70–160 km/h, no traffic, 10 min).

| Run | Flying laps | Off-tracks | Collisions (at fault) | Collisions/km | Overtakes clean / dirty |
|---|---|---|---|---|---|
| v7 (#17, RL from scratch) | 239 | 87 | 138 (69) | 0.41 | 192 / 15 |
| IL1 clone (#18) | 0 | 1948 + 13 flips | 951 (476) | 3.78 | 486 / 214 |
| **IL1ft (clone + PPO)** | **0** | **2105 + 8 flips** | 917 (460) | 3.43 | 303 / 123 |

Findings:
- **Clone + PPO did not work here:** no better than the pure clone and far behind PPO from scratch (v7). Cars still leave the track every ~7 s (mean time since respawn 6.8 s); hotspots everywhere (20–80 m, 360–380 m, 840–860 m).
- **Likely reasons:**
  - *Imitation gap:* the teacher drives from information the student doesn't have (exact centre line 60 m ahead, including height). From the lane sensor and short rays the student often can't tell *why* the teacher turned or braked, so the labels are partly unpredictable and the clone learns an average that fails.
  - *No recoveries:* the clone starts in a "leave the track every few seconds" regime. Short episodes give PPO little useful signal, and the small learning rate needed to avoid collapse keeps it stuck there.
  - Trained without speed limits, evaluated with them.
- **Lesson for imitation learning in this project:** a teacher must decide from information the student can also observe (or the student needs DAgger-style corrections on its own states). Human demonstrations have the same issue only if humans see more than the sensors.
- **Current best policy remains v7** (`DA_DrivingV7_*`).

## #18 — IL1: behaviour cloning from the TTR3 teacher (2026-12-10)

- **Recording `REC_TeacherTTR3`:** TTR3 (60 m map + 36-ray ring, no memory) drives; the student's observations (lane sensor, ego state, droplet LiDAR 24 rays — same as v7) and the teacher's applied controls are recorded. 16 cars, 4 traffic, speed limits off, ~30 min (~7.6 car-hours, ~270k samples). (A first recording with the student's lane sensor off was discarded.)
- **Cloning:** Window 1, batch 1024, 10,000 iterations (~6 min on GPU). loss/dist −1.6 → −2.3, flat from ~6,000 iterations. Ends with a harmless "Error receiving encoder … Training completed" race.
- **Eval `IL1_clone_speeds`:** same test as #12–#17 (24 cars, speeds spread 70–160 km/h, no traffic, 10 min).

| Run | Flying laps | Off-tracks | Collisions (at fault) | Collisions/km | Overtakes clean / dirty |
|---|---|---|---|---|---|
| v7 (#17, RL) | 239 | 87 | 138 (69) | 0.41 | 192 / 15 |
| **IL1 clone (imitation only)** | **0** | **1948 + 13 flips** | 951 (476) | 3.78 | 486 / 214 |

Findings:
- **The pure clone can't finish a lap** — the textbook failure of behaviour cloning ("compounding errors"): the teacher never makes mistakes, so the recording contains no recoveries; the clone's small errors take it to places it has never seen, and it leaves the track.
- It was also tested outside its data: recorded without speed limits, 16 cars; evaluated with limits 70–160 km/h and 24 cars.
- Next: (E) PPO fine-tune starting from the clone; (G) DAgger — the student drives while the teacher labels what it should have done, so the recording contains recoveries.

## #17 — v7: droplet LiDAR, 24 rays (2026-12-09)

- **Setup:** as v6 (#16) but the ray sensor is the **droplet** pattern: 20 rays every 18 degrees plus 4 extra at +-9 and +-27 degrees; lengths from a teardrop (60 m ahead, 50 m at 18, 28.6 m at 36, 5 m to the sides, 10 m back). Rays start at the car centre. 89 inputs. From scratch, ~8 h.
- **Training:** return ~160 after ~1.5 h, ~190–200 plateau from ~2 h. Tailgating steps per 30 s ~550–650 (v6: ~600–700): convoys still form in training.
- **Eval `V7_speeds`:** same test as #12–#16 (24 cars, speeds spread 70–160 km/h, no traffic, 10 min).

| Run | Flying laps | Best | Mean | Std | Off-tracks | Collisions (at fault) | Collisions/km | Overtakes clean / dirty | Steer change |
|---|---|---|---|---|---|---|---|---|---|
| L5b (#14) | 167 | 32.50 s | 35.45 s | 3.02 s | 190 + 3 flips | 588 (296) | 1.64 | 430 / 95 (82%) | 0.141 |
| v6 (#16) | 146 (done in 5.1 min) | 33.70 s | 37.89 s | 3.38 s | 10 | 111 (56) | 0.63 | 155 / 19 (89%) | 0.170 |
| **v7** | 239 (10 min limit) | 35.70 s | 38.52 s | **1.76 s** | 87 | 138 (69) | **0.41** | 192 / 15 (**93%**) | 0.156 |

Findings:
- **Fewest collisions per km yet** (−35% vs v6) and the cleanest overtaking (93%). Seeing diagonally ahead with long rays lets cars judge gaps before pulling out.
- **Most consistent laps:** spread halved (3.38 → 1.76 s), smoother steering than v6.
- **Worse than v6 on off-tracks** (10 → 87; hotspots 60–80 m, 360–380 m, 220–240 m) and slightly slower (+0.6 s mean). The off-tracks kept cars from finishing their laps within 10 min. Likely cause: with the lane sensor and short side rays the car has no direct view of the road edge — the rays don't hit the flat road edge, only kerbs/walls.
- Convoys still form in training.

## #16 — v6 retrained: ego state, no comfort penalty (2026-12-08/09)

- **Setup:** as L5b (#14) plus ego state inputs (own top speed, current steering, current throttle/brake; 59 inputs). Comfort penalty 0. From scratch, ~11.7 h overnight.
- **Training:** return >140 after ~1.5 h, ~200 after ~3 h, then slowly ~205–220. Tailgating steps per 30 s ~600–700 throughout (same as L5/L5b): convoys still form in training (16 agents, random respawns, 4 traffic).
- **Eval `V6_speeds`:** same test as #12–#14 (24 cars, speeds spread 70–160 km/h, no traffic).

| Run | Flying laps | Best | Mean | Std | Off-tracks | Collisions (at fault) | Collisions/km | Overtakes clean / dirty | Steer change |
|---|---|---|---|---|---|---|---|---|---|
| TTR v4 (#12) | 155 | 30.90 s | 34.94 s | 3.13 s | 201 + 11 flips | 1610 (835) | 4.53 | 329 / 293 (53%) | 0.047 |
| L5b (#14) | 167 | 32.50 s | 35.45 s | 3.02 s | 190 + 3 flips | 588 (296) | 1.64 | 430 / 95 (82%) | 0.141 |
| **v6** | 146 (all done in 5.1 min) | 33.70 s | 37.89 s | 3.38 s | **10** | 111 (56) | **0.63** | 155 / 19 (**89%**) | 0.170 |

Findings:
- **Safest and cleanest policy so far:** collisions per km −62% vs L5b, off-tracks 190 → 10, 89% of overtakes clean. Knowing its own top speed (and current controls) lets each car drive within its limits instead of pushing.
- **Slower and still jerky:** mean lap +2.4 s vs L5b; steering change 0.170. It trades speed for safety, as the doubled penalties ask.
- Fewer overtakes (155 vs 430) partly because the run finished in half the time (all laps done in 5.1 min vs 10 min time limit).
- No convoys seen in the eval, but they persist in training.
- Next: optional comfort fine-tune (−0.3, resume) for the steering; imitation learning from recorded driving.

## #15 — v6 from scratch: ego state + steering comfort penalty (2026-12-08) — stopped

- **Setup:** as L5b (#14) plus ego state inputs (own top speed, current steering, current throttle/brake; 59 inputs) and a comfort penalty of −1 × |steering change| per decision. From scratch.
- **After ~2.5 h:** average return only ~+19 with episodes ~40 steps (4 s) — cars still leave the track every few seconds. L5 from scratch was at ~110 by iteration 1440 and ~190 by 2400; v6 was at ~19 at iteration 3300 (~3x slower).
- **Cause (most likely):** the comfort penalty. Early in training the policy's own exploration noise changes the steering every step, so the penalty mostly punishes exploring (~−1/step, more than the speed reward a slow car earns). Action-rate penalties are normally added when fine-tuning a policy that already drives.
- **Convoys:** tailgating steps per 30 s rose (~100 → ~385) as cars started to drive; the effect of the top-speed input can't be judged before the policy drives properly.
- **Decision:** stop; retrain v6 without the comfort penalty (default now 0), then fine-tune with a small penalty (−0.3).

## #14 — L5b: wider front rays + stronger tailgating penalty (2026-12-08)

- **Training:** resumed from L5 (#13), ~1 h 45 min. Front ray spacing 45 → 100 cm (front rays cover ±2 m), Headway Penalty −1 → −2, Headway Threshold 1 → 1.5 s. Everything else as L5.
- **Training log (per 30 s):** collisions ~20 → ~10–13, dirty overtakes 5–10 → 1–5, clean overtakes steady at 25–30; tailgating steps barely moved (~650–720 → ~620–650); average return flat at ~200.
- **Eval `L5b_speeds`:** same test as #12/#13 (24 cars, speeds spread 70–160 km/h, no traffic, 10 min).

| Run | Flying laps | Best | Mean | Std | Off-tracks | Collisions (at fault) | Collisions/km | Overtakes clean / dirty | Steer change |
|---|---|---|---|---|---|---|---|---|---|
| TTR v4 (#12) | 155 | 30.90 s | 34.94 s | 3.13 s | 201 + 11 flips | 1610 (835) | 4.53 | 329 / 293 (53%) | 0.047 |
| L5 (#13) | 170 | 32.60 s | 36.19 s | 3.16 s | 187 + 2 flips | 1011 (512) | 2.85 | 335 / 169 (66%) | 0.138 |
| **L5b** | 167 | 32.50 s | 35.45 s | 3.02 s | 190 + 3 flips | 588 (296) | **1.64** | **430 / 95 (82%)** | 0.141 |

Findings:
- **Safest policy so far on this test:** collisions per km −42% vs L5 and −64% vs v4; 28% more clean overtakes and 44% fewer dirty ones. Seeing ±2 m ahead plus a real cost for tailgating lets cars pass instead of push.
- Laps slightly faster than L5 (mean −0.7 s) but still ~0.5 s slower than v4: the lane sensor drives a less precise line than the 60 m map samples.
- **Still open:** off-tracks unchanged (~190 in 10 min, hotspots at 220–260 m and 420–440 m), steering still 3x jerkier than v4, and convoys persist in training (tailgating steps flat).

## #13 — L5: lane sensor + parallel rays + doubled safety penalties (2026-12-08)

- **Observations (56):** lane sensor (offset, heading sin/cos, left/right edge, curvature at 0–50 m every 10 m) + velocity + parallel rays (5 front 45 cm apart / 60 m, 3 left + 3 right / 5 m, 3 back / 10 m) × distance, is-car, closing speed. No track samples, no memory.
- **Training:** from scratch, 16 agents, 4 traffic, random speed limits 70–160 km/h, safety penalties doubled. Return plateaued at ~190–200 after ~1.5 h; tailgating steps per 30 s rose from ~50 to ~750 — the agents converged on driving in convoys.
- **Eval `L5_speeds`:** same test as #12 (24 cars, speeds spread 70–160 km/h, no traffic, 10 min).

| Run | Flying laps | Best | Mean | Std | Off-tracks | Collisions (at fault) | Collisions/km | Overtakes clean / dirty | Steer change |
|---|---|---|---|---|---|---|---|---|---|
| TTR v4 (#12) | 155 | 30.90 s | 34.94 s | 3.13 s | 201 + 11 flips | 1610 (835) | 4.53 | 329 / 293 (53%) | 0.047 |
| **L5** | 170 | 32.60 s | 36.19 s | 3.16 s | 187 + 2 flips | 1011 (512) | **2.85** | 335 / 169 (**66%**) | 0.138 |

Findings:
- **Safer:** collisions per km −37% and a higher share of clean overtakes, with the same number of overtakes. The doubled penalties work.
- **Slower and jerkier:** mean lap +1.3 s and steering changes 3x larger. Without the 60 m map samples the car sees less of the road (curvature to 50 m only, no positions or height), and it learned from scratch in fewer hours.
- **Convoys:** the narrow front rays (±0.9 m) and 5 m side rays make pulling out blind, so following became the safe default.
- Three changes at once: can't attribute the gains or losses to one of them yet.
- Next: L5b — resume with front ray spacing 100 cm and a stronger tailgating penalty (−2, 1.5 s).

## #12 — TTR v4: per-agent speed limits + tailgating penalty (2026-12-08)

- **Training:** resumed from TTR v3; 16 agents with random top speed 70–160 km/h per episode, 4 traffic cars, tailgating (time gap < 1 s) penalty added. ~2.6 h.
- **Eval `TTR_v4_speed`:** 24 policy cars, speed limits spread 70–160 km/h (~4 km/h apart), no traffic, collisions on, Start Seed 1, 10 min.

| Run | Flying laps | Best | Mean | Std | Off-tracks | Collisions (at fault) | Collisions/km | Overtakes clean / dirty |
|---|---|---|---|---|---|---|---|---|
| TTR v4, speeds spread | 155 | 30.90 s | 34.94 s | 3.13 s | 201 + 11 flips | 1610 (835) | 4.53 | 329 / 293 |

Findings:
- Much harder test than #11: 24 cars (38 m apart), small speed differences, so cars spend long stretches side by side or nose to tail. Only 53% of overtakes are clean; most off-tracks are cars knocked off in contact.
- Training-log collisions stayed flat (~25–50 per 30 s) for the whole run: the reward still prefers speed over spacing.
- No complete "before" run: TTR v3 with the same speed spread was stopped after 30 s (2.26 collisions/km at that point), so v3 vs v4 on this test is still open.
- Next (v5): safety penalties doubled, parallel ray layout, lane sensor instead of track samples.

## #11 — Phase 4 step 1: ray sensor, car collisions, traffic (2026-12-07/08)

- **Track / harness:** Time Trial, Start Seed 1, 8 eval cars, car collisions on, 6 traffic cars (pure pursuit at 40–80% speed), Max Eval Time 600 s
- **Observations:** B60 (13 × 0–60 m look-ahead, velocity, no memory) + ray fan (36 rays, 40 m: distance, is-car, closing speed) = 189 inputs
- **Training:** TTR v1 from scratch (32 agents, 6 traffic, reward v1) → TTR v2 resumed with reward v2 → TTR v3 resumed with the overtake-detection fix, 2 s stuck-contact termination, 16 agents + 10 traffic (overnight)

| Run | Driver | Best | Mean | Std | Flying laps | Off-tracks | Collisions (at fault) | Collisions/km | Overtakes clean / dirty |
|---|---|---|---|---|---|---|---|---|---|
| "B60_traffic" | baseline v3 (wrong driver) | 57.90 s | 64.91 s | 4.51 s | 19 | 27 + 2 flips | 268 (217) | 4.77 | 0 / 105* |
| TTR v1 | policy | 30.00 s | 31.39 s | 1.72 s | 52 | 2 | 83 (73) | 1.40 | 0 / 4* |
| TTR v2 | policy | 30.10 s | 31.68 s | 1.93 s | 45 | 2 + 1 flip | 75 (56) | 1.40 | 0 / 15* |
| **TTR v3** | policy | 30.60 s | 31.56 s | 1.87 s | 40 | **0** | **35 (30)** | **0.76** | **172 / 23** |

*overtake detector bug: fast clean passes were discarded, so these counts are not comparable with v3.

Findings:
- **Reward v1/v2 did not teach avoidance**: collisions per 30 s stayed flat during training. Pushing through cost less than the speed reward it kept, impact speeds were measured after the physics solver (near 0), and the overtake reward was never paid (detector bug).
- **The ray sensor works** (diagnostic: ~5% of rays hit cars, a car within 20 m ahead in ~10% of scans) — the agents were not blind.
- **v3 halves collisions per km (1.40 → 0.76) and overtakes cleanly 172 times (88% clean)**, with 0 off-tracks. Training-log collisions dropped to ~10–30 per 30 s with 16 agents.
- Traffic costs ~2 s per lap vs B60 alone (29.52 s) and lap spread grows from 0.08 to ~1.9 s.
- Still open: B60 policy in traffic (the "B60_traffic" runs used the baseline driver).

## #10 — Baseline v3 repeat with seeded starts (2026-12-03)

- Run label `baseline_v3_circle`, but it ran on the **Time Trial** track (914 m), not the circle — so it is a robustness repeat of #5 with Start Seed 3.
- Result: 32 flying laps, best 57.70 s, mean 57.88 s, std 0.10 s, mean dev 181 cm, 0 off-tracks (#5, seed 0: 57.80 / 57.93 s).
- The baseline is as consistent as the policies across start conditions.
- Still open (optional): baseline v3 on the circle, to refresh #3.

## #9 — Ablations: memory and look-ahead horizon (2026-12-03)

- **Track / harness:** Time Trial, Start Seed 3 for all rows (same starts), Max Eval Time 400 s
- **Training:** as #7 (32 agents, Time Trial), only the listed change. Note: the 60 m run was trained with memory **off** (carried over from the no-memory run), so B-nomem vs B60 differ only in horizon.

| Policy | Look-ahead | Memory | Inputs | Training plateau | Best | Mean | Std | Mean dev | Speed | Steer change | Off-tracks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Stage B (#7/#8 seed3) | 7 × 0–30 m | GRU 64 | 45 | ~292–298 @ ~70 min | 29.60 s | 30.91 s | 0.37 s | 428 cm | 98.4 km/h | 0.051 | 3 |
| B-nomem | 7 × 0–30 m | none | 45 | ~280–288 @ ~90 min | 30.50 s | 30.89 s | 0.24 s | 388 cm | 101.8 km/h | 0.052 | 4 |
| **B60** | 13 × 0–60 m | none | 81 | ~291–293 @ ~75 min | **29.30 s** | **29.52 s** | **0.08 s** | 341 cm | **104.7 km/h** | **0.044** | 3 (all in the first 8 s) |

Findings:
- **Memory is not needed once the car sees ahead:** B-nomem matches stage B on mean lap (30.89 vs 30.91 s) and off-tracks (4 vs 3). Training is a little slower and plateaus slightly lower, but evaluation is equal. The memoryless policy is simpler and fully state-free (same inputs → same outputs).
- **A longer horizon helps clearly** (B-nomem → B60, single change): mean lap −1.37 s (4.4% faster), lap spread 3x smaller (0.24 → 0.08 s), smoothest steering of any learned policy, higher speed with less deviation (tighter line).
- **The recurring 680–725 m off-track corner is gone** with 60 m look-ahead. B60's 3 off-tracks all happen 3–8 s after the very first standing start (245, 385, 568 m); none during flying laps.
- At ~100 km/h, 30 m is ~1 s of look-ahead — too short to set up the fastest corners; 60 m (~2 s) is enough on this track.
- Caveat: one start seed per ablation; differences in off-track counts (3 vs 4) are within the run-to-run range seen in #8, lap time and spread differences are not.

**Current best policy: B60, no memory** (`DA_DrivingTTB60_*`).

## #8 — Stage B repeatability and robustness (2026-12-03)

- **Policy:** stage B from #7 (`DA_DrivingTTB_*`), Time Trial track, harness as #7
- **Determinism:** Start Seed 0 (identical starts) run twice more. **Robustness:** Start Seed 1–3 (grid shifted to a random place on the track, each car ±2 m sideways, ±5° heading)

| Run | Seed | Flying laps | Best | Mean | Std | Off-tracks | Off-track positions (m) |
|---|---|---|---|---|---|---|---|
| #7 (previous build) | 0 | 47 | 30.10 s | 30.93 s | 0.32 s | 6 | 120, 254, 381, 406, 503, 711 |
| det2 | 0 | 47 | 30.00 s | 30.90 s | 0.42 s | 6 | 120, 254, 381, 406, 504, 711 |
| det3 | 0 | 47 | 30.00 s | 30.90 s | 0.42 s | 6 | 120, 254, 381, 406, 504, 711 |
| seed1 | 1 | 40 | 29.60 s | 30.85 s | 0.49 s | 4 | 381, 406, 504, 725 |
| seed2 | 2 | 40 | 29.70 s | 30.88 s | 0.44 s | 2 | 682, 704 |
| seed3 | 3 | 40 | 29.60 s | 30.91 s | 0.37 s | 3 | 243, 688, 718 |

Findings:
- **Deterministic:** det2 and det3 are identical in every number and every off-track position. #7 differs by ~0.1 s (built before the latest code changes) but has the same 6 off-track spots. Same build + same start = same result.
- **Robust lap time:** mean 30.85–30.91 s across all start conditions (spread < 0.1 s).
- **Off-tracks are real, not chance:** 2–6 per run, and they recur at the same corners — **~680–725 m in 5 of 6 runs**, ~380–410 m and ~504 m in 3 of 6. These are the corners where stage B pushes past the 8 m line.
- With jittered starts, off-tracks tend to come ~3 s after a start/respawn: recovering from a misaligned standing start near a corner is a weakness.

## #7 — Stage B trained on the Time Trial track (2026-12-02)

- **Training:** as #6 but stage B observations (7 look-ahead samples, 0–30 m every 5 m + velocity = 45 inputs), networks `DA_DrivingTTB_*`
- **Training curve:** avg return 115 at iter 768 (stage A: 22) → 228 (1152) → 268 (1536) → 292 (2304) → plateau 292–298 at ~iter 2300, **~70 min** (stage A: ~3.3 h, plateau 241–244)
- **Training terminations:** ~14/min across 32 cars at the end (stage A: 4–5/min) — drives closer to the limit while exploring

**Evaluation** (Max Eval Time 400 s, finished: all laps done):

| Driver | Flying laps | Best | Mean | Std | Mean dev | Max dev | Mean speed | Steer change | Off-tracks |
|---|---|---|---|---|---|---|---|---|---|
| Baseline v3 (#5) | 32 | 57.80 s | 57.93 s | 0.08 s | 181 cm | 693 cm | 58.7 km/h | 0.024 | 0 |
| Stage A (#6) | 40 | 37.20 s | 37.29 s | 0.07 s | 286 cm | 699 cm | 91.0 km/h | 0.097 | 0 |
| **Stage B** | 47 | **30.10 s** | **30.93 s** | 0.32 s | 426 cm | 745 cm | 98.4 km/h | **0.052** | 6 |

Findings:
- Look-ahead makes the policy **19% faster than stage A** and 48% faster than the baseline, learns **~3x faster**, and steers **~2x more smoothly** than stage A.
- Its larger deviation (4.3 m mean) = a wider racing line: it uses the road width, consistent with cutting corners (lap faster than speed × spline length implies).
- Cost: 6 off-tracks in 3.8 sim min, spread over 5 different places, ~30 s after respawn, and more lap-to-lap spread (0.32 s vs 0.07 s). It drives at the edge of the 8 m rule.
- Open: are the 6 off-tracks consistent or chance (repeat runs); what does B need — memory? horizon length? (ablations).

## #6 — Stage A trained on the Time Trial track (2026-12-02)

- **Training:** `ADrivingTrainingManager` in `Lvl_EvalTimetrial`, stage A observations, networks `DA_DrivingTT_{Encoder,Policy,Decoder,Critic}`, 32 agents, all settings as #2 (+ flip termination)
- **Duration:** ~3 h 45 min wall clock, ~7700 iterations, ~12,100 s sim time
- **Training curve:** avg return 218 (iter 3840) → 236 (5888) → 243 (6912) → plateau 241–244 for the last ~40 min; avg episode length ~385–435 / 512; terminations down to ~4–5 per min across 32 cars (572 flips in total)

**Evaluation** (harness as #5, Max Eval Time 400 s, finished: all laps done):

| Driver | Flying laps | Best | Mean | Std | Mean dev | Max dev | Mean speed | Steer change | Off-tracks |
|---|---|---|---|---|---|---|---|---|---|
| Baseline v3 (#5) | 32 | 57.80 s | 57.93 s | 0.08 s | 181 cm | 693 cm | 58.7 km/h | 0.024 | 0 |
| Stage A, trained here | 40 | **37.20 s** | **37.29 s** | 0.07 s | 286 cm | 699 cm | 91.0 km/h | 0.097 | **0** |

Findings:
- Trained on the track, stage A laps a real circuit cleanly and is **35% faster** than the baseline.
- Larger centre-line deviation = racing line (cuts corners), still always < 7 m.
- Steering is ~4x more active than the baseline: worth watching for smoothness in later work.
- Contrast with #4: the same observations fail completely on a track the policy never trained on. Stage A learns *a track*, not *driving*.
- Open question for stage B: does look-ahead make it faster still, or learn faster?

## #5 — Baseline v3 on the Time Trial track (2026-12-02)

- **Baseline v3:** pure pursuit + cross-track gain 0.08 + corner scan max(30 m, 2.5 s at current speed)
- **Track / harness:** as #4, Max Eval Time 300 s (stopped by time limit)

| Flying laps | Best | Mean | Std | Mean dev | Max dev | Mean speed | Steer change | Off-tracks |
|---|---|---|---|---|---|---|---|---|
| 32 | 57.80 s | 57.93 s | 0.08 s | 181 cm | 693 cm | 58.7 km/h | 0.024 | 0 |

- First driver to lap the Time Trial track cleanly: the reference for in-distribution training there.
- Baseline on the circle must be re-run with v3 settings before comparing to #3.

## #4 — Held-out track: Time Trial circuit (2026-12-02)

- **Track:** `Lvl_EvalTimetrial`, spline copied from the landscape road (`LandscapeSplineActor_0`): 914 m closed loop, road ~21.6 m wide, includes a dirt section closing the loop
- **Harness:** as #3 (8 cars, 5 flying laps, 8 m off-track rule); runs stopped by hand (Max Eval Time field was converting 300 to 300 *minutes* — fixed, now `MaxEvalTimeSeconds`)

| Driver | Sim time | Flying laps | Off-tracks | Pattern |
|---|---|---|---|---|
| Baseline v1 (#1, no cross-track) | 6.9 min | 0 | 377 (~55/min) | drifts outwards everywhere, 3–16 s after respawn, horizontal 8.0–8.5 m |
| Baseline v2 (cross-track gain 0.08) | 11.6 min | 0 | 100 (~9/min) | **one** spot: 180–200 m, entered at ~91 km/h, ~54 s (≈ a full lap) after respawn |
| Stage A policy (#2) | 38.6 min | 0 | 1911 (~50/min) | everywhere, ~3 s / ~20 m after every respawn, no flips |

Findings:
- Height is not an issue (vertical offsets mostly 20–80 cm).
- Baseline v1 drift is a controller flaw (pure pursuit has no lateral-error correction; Chaos reduces wheel angle at speed). The cross-track term fixed it almost completely.
- Baseline v2 fails only at the corner at ~185 m: its corner scan (30 m) is ~1.2 s at 91 km/h — too short to brake. Fix: scan distance now also scales with speed (`CornerPreviewSeconds` = 2.5 s).
- **Stage A does not generalize at all.** Trained only on a constant-radius circle, it learned "hold this steering", which drives straight off any other road shape within ~20 m. Expected from its observations (no look-ahead) and its training data (one curvature).
- Implication: a held-out test is only meaningful once training covers varied track shapes → random-track training moves up (Phase 4 item 3 → now).

## #3 — Eval harness: baseline vs stage A (2026-12-02)

- **Harness:** `ADrivingEvalManager`, 8 cars evenly spaced on the centre line, fixed 60 Hz, 10 Hz decisions, 5 flying laps per car, no exploration noise
- **Raw data:** `Saved/Eval/summary.csv`, `baseline_20261202_090021.csv`, `stageA_20261202_090312.csv`

| Driver | Flying laps | Best | Mean | Std | Mean dev | Max dev | Mean speed | Steer change | Off-tracks |
|---|---|---|---|---|---|---|---|---|---|
| Baseline (#1) | 46 | 18.20 s | 18.29 s | 0.29 s | 578 cm | 771 cm | 62.9 km/h | 0.0023 | 4 |
| Stage A (#2) | 40 | **9.40 s** | **9.40 s** | 0.00 s | 422 cm | 425 cm | 98.2 km/h | 0.0000 | 0 |

Findings:
- Stage A is ~2x faster than the baseline, with zero off-tracks.
- Both results are geometrically consistent: stage A holds a circle ~4.2 m *inside* the centre line (r ≈ 40.8 m, 256 m lap at 27.3 m/s = 9.4 s); the baseline runs ~5.8 m *outside* (r ≈ 50.8 m, 319 m at 17.5 m/s = 18.2 s).
- Stage A found the optimal policy for a circle: constant steering + constant throttle (steer change 0, std 0). It rides the inside kerb, using the 8 m tolerance before the penalty.
- The baseline is under-tuned, not a strong reference: the corner-speed rule caps it at ~66 km/h on a constant 45 m radius, and it understeers wide.
- The circular track can't separate good from great drivers: the optimal solution is a constant input. Next: evaluate on a held-out track with straights and varying corners.

## #2 — PPO stage A, tutorial parity (2026-12-01)

- **Driver:** Learning Agents PPO, `ADrivingTrainingManager` (Train), networks `DA_Driving{Encoder,Policy,Decoder,Critic}`
- **Observations:** stage A: closest spline point location + direction, car velocity (car frame; location /100, velocity /200)
- **Rewards:** velocity along spline (scale 1000) + -10 when > 800 cm off; termination at 800 cm
- **Setup:** 32 agents, 10 Hz decisions, 60 Hz fixed physics, GPU (RTX 3070), all PPO settings = 5.8 defaults (= tutorial)
- **Duration:** ~2.5 h wall clock (~93 min sim time in the final logged run), ~3400 iterations
- **Note:** trained before the flip-termination fix

| Iteration | Avg return | Avg episode length | Off-track terminations |
|---|---|---|---|
| ~1100 (early) | 236–250 | 385–455 | frequent |
| 3424 (final) | 299.9 | 500 / 512 | 183 in 5561 s sim time |

Observations:
- Return plateaued at ~294–300 for the last hour: converged for stage A.
- Cars cruise in a line at a similar speed; no racing line (expected: they only see the track next to them).
- Lap time not measured yet (Phase 3 eval harness) — compare to baseline #1 (18.19 s best).

## #1 — Pure-pursuit baseline (2026-12-01)

- **Driver:** scripted pure pursuit (`ABaselineDriveManager`), no learning
- **Track:** `Lvl_Training`, circular spline r = 45 m, length 283 m (Make Circle, 16 points)
- **Setup:** 8 cars, 10 Hz decisions, seed 1234
- **Controller:** look-ahead 0.6 s (600–2500 cm), max steer 40°, speed 1200–3000 cm/s, corner preview 30 m / 60°, speed gain 0.002
- **Off-track rule:** > 800 cm from spline → respawn (tutorial reset: ±600 cm, ±45° yaw)

| Laps | Best lap | Mean lap | Off-tracks |
|---|---|---|---|
| 63 | 18.19 s | 18.54 s | 22 |

Notes:
- Off-tracks are counted per respawn, so some may come from the tutorial's spawn jitter (up to ±6 m off-centre and ±45° heading) rather than from driving. To check in Phase 3: log whether an off-track happens within a few seconds of a respawn.
- This is the target for the RL policy: beat 18.19 s best / 18.54 s mean with fewer off-tracks.
