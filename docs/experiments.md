# Experiments

One entry per run. Newest first.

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
