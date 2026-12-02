# Experiments

One entry per run. Newest first.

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
