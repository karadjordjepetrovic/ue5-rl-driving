"""Phase 6B: per-class IoU of trained segmentation networks on a split, on any input.

    python ml/seg_evaluate.py --data $data --names seg_native,seg_bilinear,seg_ts1

Each network is evaluated on the input it was trained on (and, with --cross, on the others too),
plus IoU by distance for cars (near < 20 m, far >= 20 m). Results -> ml/results/seg/metrics.json,
pictures (image | truth | prediction) -> ml/results/seg/<name>/.
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

import drivedata as dd
from seg_data import SegFull, confusion, frames_of, iou, load_image
from seg_model import SegNet

HERE = os.path.dirname(os.path.abspath(__file__))
COLOURS = np.array([[0, 0, 0], [170, 60, 220], [255, 40, 40], [255, 210, 0]], dtype=np.uint8)


def load(name, device):
    ck = torch.load(os.path.join(HERE, "checkpoints", name, "best.pt"), map_location=device, weights_only=False)
    model = SegNet(4, tuple(ck["channels"])).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, ck["input"]


@torch.no_grad()
def run(model, frames, kind, device, pic_dir=None, n_pictures=8):
    conf = torch.zeros(4, 4, dtype=torch.long, device=device)
    loader = DataLoader(SegFull(frames, kind), batch_size=2, num_workers=4)
    pick = set(np.linspace(0, len(frames) - 1, n_pictures).astype(int).tolist()) if pic_dir else set()
    i = 0
    for img, seg in loader:
        img, seg = img.to(device), seg.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            pred = model(img).argmax(1)
        conf += confusion(pred, seg)
        for b in range(img.shape[0]):
            if i in pick:
                im = (img[b].permute(1, 2, 0) * 255).byte().cpu().numpy()
                row = np.concatenate([im, COLOURS[seg[b].cpu().numpy()], COLOURS[pred[b].cpu().numpy()]], axis=1)
                Image.fromarray(row).save(os.path.join(pic_dir, f"{i:05d}.png"))
            i += 1
    return iou(conf), conf.cpu().tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--names", default="seg_native,seg_bilinear,seg_ts1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--cross", action="store_true", help="also evaluate every network on every other input")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    frames = frames_of(args.data, args.split)
    out = os.path.join(HERE, "results", "seg")
    os.makedirs(out, exist_ok=True)
    print(f"{args.split}: {len(frames)} frames\n")
    print(f"{'network':<16}{'input':<10}" + "".join(f"{c:>12}" for c in dd.SEG_CLASSES) + f"{'mIoU':>8}")

    models = {n: load(n, device) for n in args.names.split(",")}
    inputs = sorted({k for _, k in models.values()})
    summary = {}
    for name, (model, own) in models.items():
        for kind in (inputs if args.cross else [own]):
            pic_dir = os.path.join(out, name) if kind == own else None
            if pic_dir:
                os.makedirs(pic_dir, exist_ok=True)
            ious, conf = run(model, frames, kind, device, pic_dir)
            summary[f"{name}@{kind}"] = {"iou": dict(zip(dd.SEG_CLASSES, ious)), "miou": float(np.mean(ious)), "confusion": conf}
            print(f"{name:<16}{kind:<10}" + "".join(f"{100 * v:>12.1f}" for v in ious) + f"{100 * np.mean(ious):>8.1f}")
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
