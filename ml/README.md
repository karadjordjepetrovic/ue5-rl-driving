# ml/ — Phase 5B: temporal upscaler (PyTorch)

Uses the editor's bundled Python (PyTorch 2.5 + CUDA, numpy, Pillow, TensorBoard), nothing to install:

```powershell
$py = "D:\dev\DriveAgents\Intermediate\PipInstall\Scripts\python.exe"
$data = "Saved\Datasets\drive_20261214_124354"
```

| Script | What it does |
|---|---|
| `drivedata.py` | Reads the 5A dataset (docs/dataset_format.md), splits it (train / val / test by blocks of 10 sequences, so a lighting setting is never in two splits), skips sequences with a respawn or a car below 5 km/h, and computes exact motion vectors from depth + camera poses + other cars' poses, with a disocclusion mask. |
| `check_motion.py` | Sanity check: warps the previous frame onto the current one; the warped frame must match far better than the unwarped one. Writes pictures to `<data>/checks`. |
| `metrics.py` | PSNR, SSIM, warping, flicker (temporal error after following the motion). |
| `prepare.py` | Precomputes motion vectors once per sequence (`motion.npz` next to the frames, ~8 MB each). |
| `clips.py` | PyTorch datasets: random 8-frame crops with left-right flips (training), whole frames (evaluation). |
| `model.py` | Recurrent temporal upscaler: small U-Net at input resolution; per high-res pixel a blend weight between warped history and bilinear, plus a residual. ~0.5M parameters. |
| `train.py` | Training (L1 + temporal loss, mixed precision), validation every 1000 steps with the same metrics as the baselines, TensorBoard in `ml/runs/<name>`, checkpoints in `ml/checkpoints/<name>`. |
| `evaluate.py` | Evaluates a checkpoint on whole splits (val, test) against bilinear and bicubic → `ml/results/<name>/metrics.json`, plus comparison crops (bilinear \| model \| target) where bilinear is worst. |
| `baselines.py` | Bilinear / bicubic upscaling (jitter undone) on a split: PSNR, SSIM, flicker → `ml/results/baselines_<split>.json`. |

```powershell
& $py ml\check_motion.py --data $data --split val --sequences 10
& $py ml\baselines.py --data $data --split val
& $py ml\prepare.py --data $data
& $py ml\train.py --data $data --name tu1
& $py ml\evaluate.py --data $data --name tu1
& $py -m tensorboard.main --logdir ml\runs
```

## Results so far

Motion check (4 val sequences): PSNR previous→current 21.6 dB unwarped → 30.1 dB warped, 97.6% of pixels valid. Remaining errors: shadows of moving cars (they move but the road under them doesn't) and cones knocked around by cars (not in the labels).

Jitter direction check (bicubic, 3 val sequences): +jitter 32.8 dB, no correction 31.2 dB, −jitter 29.0 dB.

Baselines, val (53 sequences): bilinear 35.62 dB / SSIM 0.9575 / flicker 1.73; bicubic 35.02 / 0.9498 / 2.07.

tu1 (0.5M parameters, 20k steps, ~95 min), 20 val sequences during training: 35.93 dB / 0.9619 / 1.26 vs bilinear 34.74 / 0.9545 / 1.84.

Full evaluation (test split, 50 sequences): bilinear 34.38 dB / 0.9538 / 1.86; tu1 35.57 / 0.9620 / 1.35; ts1 (0.28M, distilled from tu2) 35.94 / 0.9644 / 1.35; tu2 (1.12M) 36.52 / 0.9693 / 1.28.

| Script | What it does |
|---|---|
| `export_onnx.py` | Exports one recurrent step to ONNX (fp32, fp16 U-Net) plus a test sequence with PyTorch's outputs; checks the export with ONNX Runtime if `ml/pydeps` has it (`& $py -m pip install --target ml\pydeps onnx onnxruntime`). |
| `benchmark.py` | PyTorch timing of one step; `--channels` times an untrained model of any size. |
| `make_video.py` | Side-by-side videos (input / model / native) from a `DrivingLiveUpscaler` recording. |

In UE (RTX 3070, RDG, fp16): tu2 6.4 ms/frame, ts1 4.1 ms/frame.
