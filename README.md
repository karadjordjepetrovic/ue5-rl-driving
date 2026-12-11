# DriveAgents

Autonomous driving agents trained with reinforcement learning in **Unreal Engine 5.8**, written entirely in **C++** with the Learning Agents plugin (no Blueprint graphs, no hand-written Python).

The project started as a C++ rebuild of Epic's [Learning to Drive](https://dev.epicgames.com/community/learning/tutorials/qj2O/unreal-engine-learning-to-drive) tutorial and grew into a small simulation study of what a self-driving stack needs: realistic sensors instead of map data, safe behaviour around other cars, and measurable, repeatable evaluation.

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

PPO training runs in Learning Agents' trainer subprocess (UE's bundled Python and PyTorch); everything the project adds is C++. Trained networks are stored as data assets in `Content/Learning`.

## Running it

1. Open `DriveAgents.uproject` (UE 5.8, Visual Studio 2022) and build **Development Editor**.
2. Open `Lvl_EvalTimetrial`.
3. **Train:** select `DrivingTrainingManager`, set `Mode` = Train, pick the observation and sensor options, assign four network data assets and press Play. Set `DrivingEvalManager → Run On Play` off.
4. **Evaluate:** set the training manager's `Mode` = Disabled, select `DrivingEvalManager`, use the same observation settings and networks as training, and press Play. Results go to the log and `Saved/Eval/` (one CSV per run plus `summary.csv`).

## Documents

- [`docs/experiments.md`](docs/experiments.md): every training run and evaluation, newest first
- [`docs/parity.md`](docs/parity.md): tutorial values and where this project deliberately differs

## Next

- Imitation learning, revisited: DAgger (the student drives, a teacher labels) with a teacher that sees what the student sees, or human demonstrations.
- Off-track hotspots of the sensor-only agents, and convoys that still form during training.
- Sensor noise and latency, more tracks for generalisation.
