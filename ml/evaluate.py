"""Evaluate a trained upscaler on whole splits, and save comparison pictures.

    python ml/evaluate.py --data $data --name tu1               # val + test, best.pt
    python ml/evaluate.py --data $data --name tu1 --splits test

For each split: PSNR / SSIM / flicker of the model, bilinear and bicubic over every sequence (full
frames, recurrent, same metrics as baselines.py) -> ml/results/<name>/metrics.json.
Pictures -> ml/results/<name>/crops/: for some sequences, the last frame's 256x256 region where bilinear
is worst, shown 2x larger as bilinear | model | target.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import drivedata as dd
import metrics as M
from clips import FullClips
from model import TemporalUpscaler, upsample_jittered

HERE = os.path.dirname(os.path.abspath(__file__))


def to_u8(t):
    return (t.permute(1, 2, 0).clamp(0, 1) * 255.0 + 0.5).byte().cpu().numpy()


def worst_region(err, size):
    """Top-left corner of the size x size window with the largest mean error (err: H x W)."""
    pooled = F.avg_pool2d(err[None, None], size, stride=size // 4)[0, 0]
    i = int(torch.argmax(pooled))
    y, x = divmod(i, pooled.shape[1])
    return y * (size // 4), x * (size // 4)


@torch.no_grad()
def run_split(model, seqs, device, crops_dir, n_pictures):
    methods = ("model", "bilinear", "bicubic")
    res = {m: {"psnr": [], "ssim": [], "flicker": []} for m in methods}
    ds = FullClips(seqs)
    pick = set(np.linspace(0, len(ds) - 1, n_pictures).astype(int).tolist()) if n_pictures else set()
    for si in range(len(ds)):
        b = {k: v[None].to(device) for k, v in ds[si].items()}
        T = b["inp"].shape[1]
        f = b["tgt"].shape[-1] // b["inp"].shape[-1]
        prev = {m: None for m in methods}
        prev_gt = None
        for t in range(T):
            inp, jit = b["inp"][:, t], b["jitter"][:, t]
            outs = {
                "model": model.step(inp, b["depth"][:, t], b["mv"][:, t], b["valid"][:, t], jit, prev["model"]).clamp(0, 1),
                "bilinear": upsample_jittered(inp, jit, f).clamp(0, 1),
                "bicubic": upsample_jittered(inp, jit, f, mode="bicubic").clamp(0, 1),
            }
            gt = b["tgt"][:, t]
            if t > 0:
                flow = F.interpolate(b["mv"][:, t], scale_factor=f, mode="nearest") * f
                mask = F.interpolate(b["valid"][:, t], scale_factor=f, mode="nearest") > 0.5
            for m, o in outs.items():
                res[m]["psnr"].append(M.psnr(o, gt))
                res[m]["ssim"].append(M.ssim(o, gt))
                if t > 0 and mask.any():
                    res[m]["flicker"].append(M.flicker(o, prev[m], gt, prev_gt, flow, mask))
                prev[m] = o
            prev_gt = gt
            if si in pick and t == T - 1:
                err = (outs["bilinear"][0] - gt[0]).abs().mean(0)
                y, x = worst_region(err, 256)
                tiles = [to_u8(o[0, :, y:y + 256, x:x + 256]) for o in (outs["bilinear"], outs["model"], gt)]
                gap = np.full((256, 4, 3), 255, np.uint8)
                row = np.concatenate([tiles[0], gap, tiles[1], gap, tiles[2]], axis=1)
                Image.fromarray(row).resize((row.shape[1] * 2, row.shape[0] * 2), Image.NEAREST).save(
                    os.path.join(crops_dir, f"{seqs[si].camera_folder}_seq{seqs[si].index:05d}.png"))
        if (si + 1) % 10 == 0:
            print(f"    {si + 1}/{len(ds)}")
    return {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", default="tu1")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--pictures", type=int, default=12, help="comparison pictures per split")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(HERE, "checkpoints", args.name, args.checkpoint), map_location=device, weights_only=False)
    model = TemporalUpscaler(factor=2, ch=tuple(ck["channels"])).to(device).eval()
    model.load_state_dict(ck["model"])
    print(f"{args.name}/{args.checkpoint}: step {ck['step']}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e3:.0f}k parameters, device {device}")

    out_dir = os.path.join(HERE, "results", args.name)
    summary = {"checkpoint": args.checkpoint, "step": ck["step"], "data": os.path.abspath(args.data)}
    for split in args.splits.split(","):
        seqs = dd.list_sequences(args.data, split)
        crops_dir = os.path.join(out_dir, "crops", split)
        os.makedirs(crops_dir, exist_ok=True)
        print(f"{split}: {len(seqs)} sequences")
        r = run_split(model, seqs, device, crops_dir, args.pictures)
        summary[split] = r
        summary[split]["sequences"] = len(seqs)
        print(f"\n  {split:5s} {'PSNR dB':>8s} {'SSIM':>7s} {'flicker':>8s}")
        for m in ("model", "bilinear", "bicubic"):
            print(f"  {m:9s} {r[m]['psnr']:8.2f} {r[m]['ssim']:7.4f} {r[m]['flicker']:8.2f}")
        print(f"  model vs bilinear: {r['model']['psnr'] - r['bilinear']['psnr']:+.2f} dB, "
              f"flicker {100 * (r['model']['flicker'] / r['bilinear']['flicker'] - 1):+.0f}%\n")
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
