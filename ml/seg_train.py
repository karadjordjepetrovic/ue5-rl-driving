"""Phase 6B: train the segmentation network.

    python ml/seg_train.py --data $data --input ts1      --name seg_ts1
    python ml/seg_train.py --data $data --input bilinear --name seg_bilinear
    python ml/seg_train.py --data $data --input native   --name seg_native

Cross-entropy with class weights (cars and obstacles are a few % of the pixels), mixed precision,
validation mIoU every --eval-every steps on whole frames. TensorBoard: ml/runs/<name>,
checkpoints: ml/checkpoints/<name> (best.pt = best val mIoU).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import drivedata as dd
from seg_data import IGNORE, SegCrops, SegFull, confusion, ego_mask, frames_of, iou
from seg_model import SegNet

HERE = os.path.dirname(os.path.abspath(__file__))


def class_weights(frames, k=4, sample=300, ego=None):
    """1 / sqrt(pixel share), normalised to mean 1, from a sample of training masks."""
    rng = np.random.default_rng(0)
    counts = np.zeros(k)
    for i in rng.choice(len(frames), min(sample, len(frames)), replace=False):
        seg = frames[i].seg()
        counts += np.bincount(seg[~ego].ravel() if ego is not None else seg.ravel(), minlength=k)[:k]
    share = counts / counts.sum()
    w = 1.0 / np.sqrt(np.maximum(share, 1e-4))
    return share, w / w.mean()


@torch.no_grad()
def evaluate(model, frames, kind, device, max_frames=0, ego=None):
    model.eval()
    if max_frames and len(frames) > max_frames:
        frames = frames[::len(frames) // max_frames][:max_frames]
    loader = DataLoader(SegFull(frames, kind, ego), batch_size=2, num_workers=4)
    conf = torch.zeros(4, 4, dtype=torch.long, device=device)
    for img, seg in loader:
        img, seg = img.to(device), seg.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            pred = model(img).argmax(1)
        conf += confusion(pred, seg)
    model.train()
    return iou(conf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--input", default="ts1", help="native | bilinear | an upscaler name (fNN_<name>.png)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--channels", default="32,64,96")
    ap.add_argument("--arch", default="full", help="full (half-res U-Net + full-res detail branch) | half (half-res only)")
    ap.add_argument("--no-ego-mask", action="store_true", help="also train and score on the own car's bonnet")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-frames", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    name = args.name or f"seg_{args.input}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_frames, val_frames = frames_of(args.data, "train"), frames_of(args.data, "val")
    ego = None if args.no_ego_mask else ego_mask(args.data)
    share, w = class_weights(train_frames, ego=ego)
    print(f"{name}: input {args.input}, {len(train_frames)} train / {len(val_frames)} val frames, device {device}")
    print("pixel share " + ", ".join(f"{c} {100 * s:.1f}%" for c, s in zip(dd.SEG_CLASSES, share))
          + " -> weights " + ", ".join(f"{x:.2f}" for x in w))

    model = SegNet(4, tuple(int(c) for c in args.channels.split(",")), arch=args.arch).to(device)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e3:.0f}k parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    weights = torch.tensor(w, dtype=torch.float32, device=device)

    ck_dir = os.path.join(HERE, "checkpoints", name)
    os.makedirs(ck_dir, exist_ok=True)
    with open(os.path.join(ck_dir, "args.json"), "w") as f:
        json.dump(vars(args) | {"data": os.path.abspath(args.data)}, f, indent=2)
    writer = SummaryWriter(os.path.join(HERE, "runs", name))

    print(f"starting {args.workers} data loader workers...", flush=True)
    loader = DataLoader(SegCrops(train_frames, args.input, items_per_epoch=args.steps * args.batch, ego=ego),
                        batch_size=args.batch, num_workers=args.workers, shuffle=False, drop_last=True,
                        persistent_workers=args.workers > 0)
    best, t0, step = -1.0, time.time(), 0
    for img, seg in loader:
        img, seg = img.to(device, non_blocking=True), seg.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            loss = F.cross_entropy(model(img).float(), seg, weight=weights, ignore_index=IGNORE)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        if step == 1:
            print(f"first step done ({time.time() - t0:.0f} s incl. data loader start-up)", flush=True)
        if step % 100 == 0:
            writer.add_scalar("train/loss", loss.item(), step)
            if step % 500 == 0 and step % args.eval_every:
                print(f"step {step:6d}  loss {loss.item():.4f}  {(time.time() - t0) / 60:.1f} min", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ious = evaluate(model, val_frames, args.input, device, args.eval_frames, ego)
            miou = float(np.mean(ious))
            for c, v in zip(dd.SEG_CLASSES, ious):
                writer.add_scalar(f"val_iou/{c}", v, step)
            writer.add_scalar("val/miou", miou, step)
            state = {"model": model.state_dict(), "step": step, "channels": [int(c) for c in args.channels.split(",")], "input": args.input, "arch": args.arch,
                     "ego_mask": ego is not None, "val_iou": ious}
            torch.save(state, os.path.join(ck_dir, "last.pt"))
            if miou > best:
                best = miou
                torch.save(state, os.path.join(ck_dir, "best.pt"))
            print(f"step {step:6d}  loss {loss.item():.4f}  val mIoU {100 * miou:.1f}  ("
                  + ", ".join(f"{c} {100 * v:.1f}" for c, v in zip(dd.SEG_CLASSES, ious))
                  + f")  {(time.time() - t0) / 60:.1f} min")
        if step >= args.steps:
            break
    print(f"best val mIoU {100 * best:.1f} -> {ck_dir}")


if __name__ == "__main__":
    main()
