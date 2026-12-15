"""Train the temporal upscaler (5B).

    python ml/prepare.py --data $data          # once: motion vectors
    python ml/train.py --data $data --name tu1  # train; TensorBoard logs in ml/runs/tu1

Every --eval-every steps it runs the model over whole validation sequences (full frames, recurrent,
exactly like the baselines) and logs PSNR / SSIM / flicker next to bilinear's, plus a picture
(bilinear | model | target). The best checkpoint by validation PSNR goes to ml/checkpoints/<name>/best.pt.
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
import metrics as M
from clips import CropClips, FullClips
from model import TemporalUpscaler, upsample_jittered

HERE = os.path.dirname(os.path.abspath(__file__))


def clip_loss(out, batch, temporal_weight):
    """L1 to the target on every frame + temporal loss: the change between frames (after following
    the motion) must match the target's change, on pixels with valid history."""
    tgt = batch["tgt"]
    l1 = (out - tgt).abs().mean()
    if temporal_weight <= 0 or out.shape[1] < 2:
        return l1, l1.detach() * 0
    B, T, C, H, W = out.shape
    f = H // batch["mv"].shape[-2]
    flow = F.interpolate(batch["mv"][:, 1:].flatten(0, 1), scale_factor=f, mode="nearest") * f
    valid = F.interpolate(batch["valid"][:, 1:].flatten(0, 1), scale_factor=f, mode="nearest")
    o_prev = M.warp(out[:, :-1].flatten(0, 1), flow)
    g_prev = M.warp(tgt[:, :-1].flatten(0, 1), flow)
    d = ((out[:, 1:].flatten(0, 1) - o_prev) - (tgt[:, 1:].flatten(0, 1) - g_prev)).abs() * valid
    tl = d.sum() / (valid.sum() * C + 1.0)
    return l1 + temporal_weight * tl, tl.detach()


@torch.no_grad()
def evaluate(model, seqs, device, writer=None, step=0, max_sequences=0):
    """Full-frame recurrent evaluation, same metrics as baselines.py. Returns dict."""
    model.eval()
    ds = FullClips(seqs[:max_sequences] if max_sequences else seqs)
    res = {k: {"psnr": [], "ssim": [], "flicker": []} for k in ("model", "bilinear")}
    for si in range(len(ds)):
        b = {k: v[None].to(device) for k, v in ds[si].items()}
        T = b["inp"].shape[1]
        f = b["tgt"].shape[-1] // b["inp"].shape[-1]
        prev = {"model": None, "bilinear": None}
        prev_gt = None
        for t in range(T):
            outs = {
                "model": model.step(b["inp"][:, t], b["depth"][:, t], b["mv"][:, t], b["valid"][:, t],
                                    b["jitter"][:, t], prev["model"]).clamp(0, 1),
                "bilinear": upsample_jittered(b["inp"][:, t], b["jitter"][:, t], f).clamp(0, 1),
            }
            gt = b["tgt"][:, t]
            if t > 0:
                flow = F.interpolate(b["mv"][:, t], scale_factor=f, mode="nearest") * f
                mask = F.interpolate(b["valid"][:, t], scale_factor=f, mode="nearest") > 0.5
            for k, o in outs.items():
                res[k]["psnr"].append(M.psnr(o, gt))
                res[k]["ssim"].append(M.ssim(o, gt))
                if t > 0 and mask.any():
                    res[k]["flicker"].append(M.flicker(o, prev[k], gt, prev_gt, flow, mask))
                prev[k] = o
            prev_gt = gt
            if writer is not None and si == 0 and t == T - 1:
                H, W = gt.shape[-2:]
                ch, cw = H // 2, W // 2
                y0, x0 = H // 4, W // 4
                crops = [o[0, :, y0:y0 + ch, x0:x0 + cw] for o in (outs["bilinear"], outs["model"], gt)]
                writer.add_image("val/bilinear_model_target", torch.cat(crops, 2), step)
    model.train()
    return {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", default="tu1")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop", type=int, default=128, help="input crop (target crop = crop x factor)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--temporal-weight", type=float, default=1.0)
    ap.add_argument("--channels", default="32,64,96")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-sequences", type=int, default=20, help="val sequences per eval (0 = all)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--teacher", default="", help="distillation: name of a trained model (e.g. tu2) whose outputs the student also learns")
    ap.add_argument("--distill-weight", type=float, default=1.0, help="weight of the L1 loss to the teacher's output")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_seqs = dd.list_sequences(args.data, args.train_split)
    val_seqs = dd.list_sequences(args.data, "val")
    print(f"train {len(train_seqs)} sequences, val {len(val_seqs)}, device {device}")

    ch = tuple(int(c) for c in args.channels.split(","))
    model = TemporalUpscaler(factor=2, ch=ch).to(device)
    teacher = None
    if args.teacher:
        tck = torch.load(os.path.join(HERE, "checkpoints", args.teacher, "best.pt"), map_location=device, weights_only=False)
        teacher = TemporalUpscaler(factor=2, ch=tuple(tck["channels"])).to(device).eval()
        teacher.load_state_dict(tck["model"])
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"teacher {args.teacher}: {sum(p.numel() for p in teacher.parameters()) / 1e3:.0f}k parameters, distill weight {args.distill_weight}")
    print(f"model: {sum(p.numel() for p in model.parameters()) / 1e3:.0f}k parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    ckpt_dir = os.path.join(HERE, "checkpoints", args.name)
    os.makedirs(ckpt_dir, exist_ok=True)
    start, best = 0, -1.0
    if args.resume and os.path.exists(os.path.join(ckpt_dir, "last.pt")):
        ck = torch.load(os.path.join(ckpt_dir, "last.pt"), map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["step"], ck["best"]
        print(f"resumed at step {start}")
    writer = SummaryWriter(os.path.join(HERE, "runs", args.name))
    with open(os.path.join(ckpt_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    loader = DataLoader(CropClips(train_seqs, crop=args.crop, items_per_epoch=10 ** 9), batch_size=args.batch,
                        num_workers=args.workers, pin_memory=device == "cuda", persistent_workers=args.workers > 0)
    it = iter(loader)
    t0, step = time.time(), start
    while step < args.steps:
        batch = {k: v.to(device, non_blocking=True) for k, v in next(it).items()}
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            out = model(batch["inp"], batch["depth"], batch["mv"], batch["valid"], batch["jitter"])
        loss, tl = clip_loss(out.float(), batch, args.temporal_weight)
        if teacher is not None:
            # Distillation: also match the teacher's output (it runs on the same clip with its own history).
            with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                t_out = teacher(batch["inp"], batch["depth"], batch["mv"], batch["valid"], batch["jitter"])
            dl = (out.float() - t_out.float().clamp(0, 1)).abs().mean()
            loss = loss + args.distill_weight * dl
            if step % 50 == 0:
                writer.add_scalar("train/distill", dl.item(), step + 1)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1

        if step % 50 == 0:
            writer.add_scalar("train/loss", loss.item(), step)
            writer.add_scalar("train/temporal", tl.item(), step)
            writer.add_scalar("train/lr", sched.get_last_lr()[0], step)
        if step % 200 == 0:
            print(f"step {step}/{args.steps}  loss {loss.item():.4f}  temporal {tl.item():.4f}  "
                  f"{(time.time() - t0) / (step - start):.2f} s/step")
        if step % args.eval_every == 0 or step == args.steps:
            r = evaluate(model, val_seqs, device, writer, step, args.eval_sequences)
            for k in ("psnr", "ssim", "flicker"):
                writer.add_scalars(f"val/{k}", {"model": r["model"][k], "bilinear": r["bilinear"][k]}, step)
            print(f"  VAL step {step}: model PSNR {r['model']['psnr']:.2f} SSIM {r['model']['ssim']:.4f} "
                  f"flicker {r['model']['flicker']:.2f} | bilinear {r['bilinear']['psnr']:.2f} "
                  f"{r['bilinear']['ssim']:.4f} {r['bilinear']['flicker']:.2f}")
            state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "step": step, "best": best, "channels": ch, "val": r}
            if r["model"]["psnr"] > best:
                best = state["best"] = r["model"]["psnr"]
                torch.save(state, os.path.join(ckpt_dir, "best.pt"))
            torch.save(state, os.path.join(ckpt_dir, "last.pt"))
    writer.close()
    print(f"done, best val PSNR {best:.2f} dB -> {ckpt_dir}")


if __name__ == "__main__":
    main()
