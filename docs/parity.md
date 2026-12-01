# Parity: Learning to Drive (tutorial version: 5.5)

Source: Epic's *Learning to Drive (5.5)* and *Improving Observations & Debugging (5.5)*
(Learning Agents 5.5 course). Values read from the tutorials' Blueprint snippets.
`default` = the tutorial leaves the plugin default; look the value up in the 5.8 headers in Phase 2.

Parity target = **Stage A** (base tutorial). **Stage B** (look-ahead observations) is the
improved version from the next module and becomes the real baseline for Phase 3.

| Area | Item | Tutorial value | Tutorial section | C++ location | Matched |
|---|---|---|---|---|---|
| Observations (A) | Structure | Struct { Track: Struct { Location, Direction }, Car: Velocity } | Sports Car Observations | | |
| Observations (A) | Track location | `LocationAlongSpline` at the car's closest spline distance, relative to car transform | Sports Car Observations | | |
| Observations (A) | Track direction | `DirectionAlongSpline` at the same distance, relative to car transform | Sports Car Observations | | |
| Observations (A) | Car velocity | `Velocity` observation of `GetVelocity()`, relative to car transform | Sports Car Observations | | |
| Observations (A) | Location / velocity scales | default | Sports Car Observations | | |
| Observations (B) | Look-ahead samples | `StaticArray` of 7 × Struct { Location, Direction } | Improving Observations | | |
| Observations (B) | Sample offsets (cm ahead of closest point) | 0, 500, 1000, 1500, 2000, 2500, 3000 | Improving Observations | | |
| Observations (B) | Car | Velocity (unchanged) | Improving Observations | | |
| Actions | Structure | Struct { Steering: Float, ThrottleBrake: Float } | Sports Car Actions | | |
| Actions | Steering | value → `SetSteeringInput` | Sports Car Actions | | |
| Actions | ThrottleBrake | > 0 → `SetThrottleInput(v)`; else `SetBrakeInput(0 − v)` | Sports Car Actions | | |
| Actions | Float action scales | default | Sports Car Actions | | |
| Rewards | Velocity along spline | `MakeRewardFromVelocityAlongSpline`: VelocityScale 1000, RewardScale 1, FiniteDifferenceDelta 10 | Rewards | | |
| Rewards | Off-track penalty | `MakeRewardOnLocationDifferenceAboveThreshold` (car vs closest spline point): threshold 800 cm, RewardScale −10 | Rewards | | |
| Rewards | Total | sum of the two | Rewards | | |
| Completion | Off track | `MakeCompletionOnLocationDifferenceAboveThreshold`: threshold 800 cm, **Termination** | Completions | | |
| Completion | Max episode length | 512 steps (`MaxEpisodeStepNum`) | Implementing the Manager | | |
| Reset | Spawn point | random distance = rand × spline length | Resetting Episodes | | |
| Reset | Position offset | X and Y each (rand − 0.5) × 1200 → ±600 cm; Z + 50 cm | Resetting Episodes | | |
| Reset | Yaw offset | spline yaw + (rand − 0.5) × 90 → ±45° | Resetting Episodes | | |
| Reset | Overlap check | retry while candidate is < 1500 cm from any other car | Resetting Episodes | | |
| Reset | Physics | teleport; zero linear and angular velocity | Resetting Episodes | | |
| Track | Spline | separate actor at (0,0,0), closed loop, 20 points following the landscape spline | Creating a Spline | | |
| Manager | Agents | 32 (`MaxAgentNum`); 31 placed + 1 player-spawned | Finishing Touches | | |
| Manager | Decision rate | actor tick interval 0.1 s → 10 Hz | Finishing Touches | | |
| Manager | Tick order | manager is tick prerequisite of the cars | Implementing the Manager | | |
| Cars | Collision | cars ignore the Vehicle channel | Finishing Touches | | |
| Policy | Network | 1 hidden layer × 128, ELU | Implementing the Manager | | |
| Policy | Memory | `bUseMemory` true, MemoryStateSize 64 (recurrent) | Implementing the Manager | | |
| Policy | InitialEncodedActionScale | 0.1 | Implementing the Manager | | |
| Critic | Network | 1 hidden layer × 128, ELU | Implementing the Manager | | |
| Seeds | Policy / critic / trainer | 1234 | Implementing the Manager | | |
| PPO | Iterations | 1,000,000 | Tick | | |
| PPO | Learning rate policy / critic | 0.0001 / 0.001 (decay 1.0) | Tick | | |
| PPO | Weight decay | 0.0001 | Tick | | |
| PPO | Batch size policy / critic | 1024 / 4096 | Tick | | |
| PPO | Policy window size | 16 | Tick | | |
| PPO | Iterations per gather | 32 | Tick | | |
| PPO | Critic warmup iterations | 8 | Tick | | |
| PPO | Epsilon clip | 0.2 | Tick | | |
| PPO | Discount factor (gamma) | 0.99 | Tick | | |
| PPO | GAE lambda | 0.95 | Tick | | |
| PPO | Advantage normalisation | on; min 0, max 10 | Tick | | |
| PPO | Return regularisation weight | 0.0001 | Tick | | |
| PPO | Action surrogate / regularisation / entropy weight | 1.0 / 0.001 / 0.0 | Tick | | |
| PPO | Grad-norm clipping | off (max 0.5 if enabled) | Tick | | |
| PPO | Steps trimmed at episode start / end | 0 / 0 | Tick | | |
| Recording | Max episodes / steps per iteration | 1000 / 10,000 | Implementing the Manager | | |
| Training | Device | GPU | Tick | | |
| Training | TensorBoard / snapshots | off / off | Tick | | |
| Training | Reset agents on begin / on update | true / true | Tick | | |
| Game settings | Fixed time step | on, 60 Hz; max physics step = fixed step | Tick | | |
| Game settings | Max FPS / VSync / editor VSync | disabled | Tick | | |
| Game settings | Use Less CPU in Background | disabled | Tick | | |
| Communication | Trainer process | shared-memory training process + communicator (spawned at BeginPlay) | Implementing the Manager | | |
| Inference | Action noise | `RunInference(ActionNoiseScale = 0)` | Tick | | |
| Inference | Reset | manager resets cars to random spline points itself | Implementing the Manager | | |

## Notes for later phases

- The policy is **recurrent** (memory state 64). Keep that for parity; in Phase 3, try `bUseMemory = false` as an ablation, since a memoryless policy is easier to reason about.
- Inference with zero action noise is already deterministic on the network side; any remaining variation comes from physics.
- The 5.5 tutorial's reward ignores progress direction; Epic's own note says this stops cars learning real racing lines. That's a Phase 4 reward experiment.

## Deviations from the tutorial (UE 5.8, C++)

| Item | Tutorial (5.5, Blueprint) | This project | Why |
|---|---|---|---|
| Observation scaling | built-in default scales | manual: location / 100, velocity / 200 | 5.8 removed default scaling (Manual, scale 1); values are believed to match 5.5 defaults (recollection, not checked against 5.5 source) |
| Trainer script | default | `learning_core.train_ppo` set explicitly | 5.8 default `TrainerFileName` is `train_behavior_cloning` |
| Trainer start-up timeout | 10 s | 60 s | first PyTorch/CUDA start on Windows can exceed 10 s |
| Flipped cars | not handled | -10 penalty + termination when up-vector below horizontal | flipped cars wasted episodes until the 512-step limit |
| Car | BP_SportsCar_Pawn | `ADrivingPawn` (C++), same mesh/wheels/engine values, no controller needed | C++-only project |
| Infer mode | separate manager | `Mode = Infer` on the same manager; always loads saved weights | avoids accidentally reinitializing trained networks |
