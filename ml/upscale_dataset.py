"""Phase 6B: run a trained upscaler over a whole dataset and save its output next to every frame.

The segmentation network can then learn from the upscaled frames (fNN_<name>.png, target size),
exactly what it will see in the engine. Runs each sequence recurrently, like the live upscaler.
Needs motion.npz in every sequence (ml/prepare.py first).

    python ml/upscale_dataset.py --data $data --name ts1
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image

import drivedata as dd
from clips import FullClips
from model import TemporalUpscaler

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", default="ts1", help="upscaler checkpoint folder in ml/checkpoints")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(HERE, "checkpoints", args.name, args.checkpoint), map_location=device, weights_only=False)
    model = TemporalUpscaler(factor=2, ch=tuple(ck["channels"])).to(device).eval()
    model.load_state_dict(ck["model"])

    seqs = dd.list_sequences(args.data)
    ds = FullClips(seqs)
    done = 0
    for si, seq in enumerate(seqs):
        last = seq.frames[-1].base + f"_{args.name}.png"
        if os.path.exists(last) and not args.overwrite:
            continue
        b = {k: v[None].to(device) for k, v in ds[si].items()}
        prev = None
        for t, fr in enumerate(seq.frames):
            out = model.step(b["inp"][:, t], b["depth"][:, t], b["mv"][:, t], b["valid"][:, t], b["jitter"][:, t], prev).clamp(0, 1)
            prev = out
            img = (out[0].permute(1, 2, 0) * 255.0 + 0.5).byte().cpu().numpy()
            Image.fromarray(img).save(fr.base + f"_{args.name}.png")
        done += 1
        if (si + 1) % 50 == 0:
            print(f"  {si + 1}/{len(seqs)}")
    print(f"{args.name}: upscaled {done} sequences ({len(seqs)} in the dataset) -> f??_{args.name}.png")


if __name__ == "__main__":
    main()
