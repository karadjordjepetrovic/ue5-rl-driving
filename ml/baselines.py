"""Single-frame baselines for the upscaler: bilinear and bicubic upscaling of the low-res input.

Measures, on a split of the dataset:
- PSNR / SSIM against the supersampled target (per frame: how close),
- flicker (temporal error, see metrics.flicker: how stable from frame to frame).
The learned upscaler (5B) has to beat these numbers. Results go to ml/results/baselines_<split>.json,
and a side-by-side picture of one frame to ml/results/.

    python ml/baselines.py --data Saved/Datasets/drive_YYYYMMDD_HHMMSS --split val

--check-jitter also compares the two jitter signs on a few frames (the right one gives higher PSNR).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image

import drivedata as dd
import metrics as M


def to_tensor(img_u8, device):
    return torch.from_numpy(np.ascontiguousarray(img_u8).copy()).to(device).permute(2, 0, 1)[None].float() / 255.0


def to_u8(t):
    return (t[0].permute(1, 2, 0).clamp(0, 1) * 255.0 + 0.5).byte().cpu().numpy()


def upscale(inp, frame, mode, jitter_sign=1.0):
    """Upscale the jittered input to the target grid, undoing the jitter: target pixel centre p is the
    unjittered input position p / factor, which the jittered input shows at p / factor + jitter."""
    W, H = frame.target_size
    factor = W / frame.input_size[0]
    xy = M.pixel_grid(H, W, inp.device) / factor
    j = torch.tensor(frame.jitter, dtype=torch.float32, device=inp.device) * jitter_sign
    return M.sample_at(inp, xy + j, mode=mode).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-sequences", type=int, default=0, help="0 = all")
    ap.add_argument("--check-jitter", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = dd.load_dataset_info(args.data)
    rig_offset, rig_rot = dd.own_car_box(info)
    seqs = dd.list_sequences(args.data, args.split)
    if args.max_sequences:
        seqs = seqs[:args.max_sequences]
    print(f"{len(seqs)} {args.split} sequences, device {device}")
    os.makedirs(args.out, exist_ok=True)

    if args.check_jitter:
        for sign in (1.0, -1.0, 0.0):
            vals = []
            for seq in seqs[:3]:
                for fr in seq.frames:
                    vals.append(M.psnr(upscale(to_tensor(fr.input(), device), fr, "bicubic", sign), to_tensor(fr.target(), device)))
            print(f"jitter sign {sign:+.0f}: bicubic PSNR {np.mean(vals):.3f} dB")

    methods = ["bilinear", "bicubic"]
    stats = {m: {"psnr": [], "ssim": [], "flicker": []} for m in methods}
    t0 = time.time()
    with torch.no_grad():
        for si, seq in enumerate(seqs):
            prev = {m: None for m in methods}
            prev_gt, prev_fr = None, None
            for t, fr in enumerate(seq.frames):
                inp = to_tensor(fr.input(), device)
                gt = to_tensor(fr.target(), device)
                if t > 0:
                    mv, valid = dd.motion_vectors(prev_fr, fr, rig_offset, rig_rot)
                    k = fr.target_size[0] // fr.input_size[0]
                    flow = torch.from_numpy(dd.upscale_motion(mv, k)).to(device).permute(2, 0, 1)[None]
                    mask = torch.from_numpy(np.repeat(np.repeat(valid, k, 0), k, 1)).to(device)[None, None]
                for m in methods:
                    out = upscale(inp, fr, m)
                    stats[m]["psnr"].append(M.psnr(out, gt))
                    stats[m]["ssim"].append(M.ssim(out, gt))
                    if t > 0:
                        stats[m]["flicker"].append(M.flicker(out, prev[m], gt, prev_gt, flow, mask))
                    prev[m] = out
                    if si == 0 and t == len(seq.frames) // 2:
                        Image.fromarray(to_u8(out)).save(os.path.join(args.out, f"example_{m}.png"))
                if si == 0 and t == len(seq.frames) // 2:
                    Image.fromarray(to_u8(gt)).save(os.path.join(args.out, "example_target.png"))
                prev_gt, prev_fr = gt, fr
            if (si + 1) % 10 == 0:
                print(f"  {si + 1}/{len(seqs)} sequences, {time.time() - t0:.0f} s")

    summary = {m: {k: float(np.mean(v)) for k, v in s.items()} for m, s in stats.items()}
    summary["_info"] = {"data": os.path.abspath(args.data), "split": args.split, "sequences": len(seqs),
                        "frames": len(stats[methods[0]]["psnr"])}
    print(f"\n{'method':10s} {'PSNR dB':>8s} {'SSIM':>7s} {'flicker':>8s}")
    for m in methods:
        s = summary[m]
        print(f"{m:10s} {s['psnr']:8.2f} {s['ssim']:7.4f} {s['flicker']:8.2f}")
    with open(os.path.join(args.out, f"baselines_{args.split}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved {os.path.join(args.out, f'baselines_{args.split}.json')}")


if __name__ == "__main__":
    main()
