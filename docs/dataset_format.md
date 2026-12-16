# Camera dataset format (Phase 5A)

Written by `ADrivingDatasetRecorder` while the trained agents drive (Training Manager in **Infer** mode).

## Layout

```
Saved/Datasets/<name>_<YYYYMMDD_HHMMSS>/
  dataset.json                      # recorder + camera settings
  <camera>_car<k>/                  # one folder per camera per camera car (e.g. front_car0)
    seq_00000/                      # SequenceLength consecutive frames, 1/FixedTimeStepHz apart
      f00_input.png                 # low-res input (target / InputDivisor), sub-pixel jittered, no anti-aliasing
      f00_target.png                # high-res target, rendered at Supersample x and box-filtered (clean reference)
      f00_depth.f16                 # scene depth at input resolution, cm, raw little-endian float16, row-major
      f00_seg.png                   # Phase 6A: class id per pixel at TARGET resolution (unjittered), 8-bit grey
      f00_lidar.f32                 # Phase 6A: LiDAR hits, float32 x 5 per point (see below)
      f00_meta.json                 # labels for this frame
      f01_...
```

Images are 8-bit sRGB PNG (tone-mapped). Brightness is chosen once at the start of each sequence (log-average luminance aimed at 0.12, set as a colour-grading gain of 2^stops on top of a fixed manual exposure) and then held fixed for all its frames and shared by input and target, so they differ only in resolution and sampling. The value is in `lighting.exposure_stops`. Sensor debug drawing is switched off while recording.

Read depth in Python: `np.fromfile(path, dtype=np.float16).reshape(input_h, input_w).astype(np.float32)` (cm).

## `fNN_meta.json`

| Field | Meaning |
|---|---|
| `sequence`, `frame`, `time_s` | indices and simulated time |
| `teleported` | the car respawned since the previous frame: the motion between these frames is invalid |
| `camera.location_cm`, `camera.rotation_quat_xyzw` | camera pose in world space (Unreal: X forward, Y right, Z up, left-handed, cm) |
| `camera.fov_deg`, `focal_px_target`, `focal_px_input` | horizontal FOV and focal length in pixels; principal point = image centre |
| `camera.jitter_px_input` | sub-pixel jitter of the input image, in input pixels (+x right, +y down), Halton(2,3) |
| `ego` | own speed (km/h), steering and throttle/brake (−1..1), speed limit, world velocity |
| `lane.centre_points_cam_cm` | lane centre every 5 m up to 80 m ahead, in **camera** space (X forward, Y right, Z up) |
| `lane.half_width_cm` | road half width |
| `cars[]` | other cars within 100 m: id, position and rotation in camera space, world velocity, half extent, traffic flag |
| `lighting` | sun pitch/yaw and fog density used for this frame (domain randomisation), and the sequence's brightness `exposure_stops` (gain 2^stops, higher = brighter) |

### Projecting a camera-space point to pixels

Camera space is X forward, Y right, Z up. For an image of width W, height H and focal length f (pixels):

```
u = W/2 + f * Y / X
v = H/2 - f * Z / X
```

(add the jitter for the input image: `u += jitter_x`, `v += jitter_y`.)

### Motion vectors

Not stored: compute them in Python from depth + the two camera poses (static world) and from the `cars[]` poses (moving cars). This keeps the capture C++-only and gives exact motion for every pixel.

## Phase 6A: segmentation and LiDAR labels

**Classes** (`dataset.json` → `seg_classes`): 0 background, 1 road, 2 car, 3 obstacle.

- **Road** = spline-mesh road pieces, or any actor/component tagged `Road`. Tag kerbs or walls that are built from spline meshes `NotRoad` to keep them out.
- **Car** = every other driving car (own car excluded: its bonnet is background).
- **Obstacle** = any actor tagged `Obstacle`.

**`fNN_seg.png`**: one byte per pixel, same size and viewpoint as the target image (no jitter). Made in the engine without materials: a full depth capture plus one depth capture per class that renders only that class; a pixel gets the class whose depth matches the full scene's there (cars over obstacles over road). Pixels farther than 600 m stay background.

**`fNN_lidar.f32`**: raw little-endian float32, 5 per point: `x, y, z` (cm, LiDAR frame: X forward, Y right, Z up, car-aligned at the mount), `class`, `object` (car id as in `cars[]`, −1 = not a car). Hits only. The LiDAR sits at `lidar_offset_cm` on the car (roof), with `lidar_channels` beams between the two `lidar_elevation_deg` values, sweeping the camera's view (± FOV/2 + 5°) every `lidar_azimuth_step_deg`. Its world pose per frame is `lidar.location_cm` / `lidar.rotation_quat_xyzw` in the meta file.

```python
a = np.fromfile(path, dtype=np.float32).reshape(-1, 5)   # or Frame.lidar() in ml/drivedata.py
```

To bring points into the camera: LiDAR → world with the LiDAR pose, world → camera with the camera pose (`Frame.lidar_to_camera`), then project as above. `ml/check_seg.py` draws masks and points over the images and reports how well they agree.
