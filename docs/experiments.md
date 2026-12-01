# Experiments

One entry per run. Newest first.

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
