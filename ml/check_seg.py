"""Phase 6A check: do the class masks and the LiDAR points line up with the images?

For a sample of frames, writes one picture per frame: target | class mask over the target |
LiDAR points over the target (coloured by class). Prints:
- how much of the image each class covers,
- LiDAR points per class,
- agreement: share of LiDAR points the camera can see whose class matches the mask at their pixel
  (3x3 neighbourhood, so object edges don't count as errors). Should be well above 95 %.
  Points hidden from the camera (the roof LiDAR sees road just past the bonnet and behind cars) are
  counted separately: they land on whatever is in front of them in the image, which is expected.

    python ml/check_seg.py --data Saved/Datasets/drive_YYYYMMDD_HHMMSS --frames 12
"""
import argparse
import os

import numpy as np
from PIL import Image

import drivedata as dd

COLOURS = np.array([[0, 0, 0], [170, 60, 220], [255, 40, 40], [255, 210, 0]], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--frames", type=int, default=12, help="frames to check (spread over the dataset)")
    ap.add_argument("--out", default=None, help="folder for pictures (default: <data>/checks_seg)")
    args = ap.parse_args()

    out_dir = args.out or os.path.join(args.data, "checks_seg")
    os.makedirs(out_dir, exist_ok=True)

    frames = [f for seq in dd.list_sequences(args.data, min_speed_kmh=0.0) for f in seq.frames if f.has_seg()]
    if not frames:
        raise SystemExit("no frames with _seg.png found -- was the dataset recorded with segmentation on?")
    step = max(1, len(frames) // args.frames)
    frames = frames[::step][:args.frames]

    K = len(dd.SEG_CLASSES)
    pix = np.zeros(K)
    pts_per_class = np.zeros(K)
    agree = np.zeros(K)
    seen = np.zeros(K)
    hidden_total = [0]

    for i, fr in enumerate(frames):
        img = fr.target().astype(np.float32)
        seg = fr.seg()
        H, W = seg.shape
        pix += np.bincount(seg.ravel(), minlength=K)[:K]

        overlay = img.copy()
        m = seg > 0
        overlay[m] = 0.45 * img[m] + 0.55 * COLOURS[seg[m]]

        lid = img * 0.6
        if fr.has_lidar():
            pts, cls, _ = fr.lidar()
            pts_per_class += np.bincount(cls, minlength=K)[:K]
            u, v, ok = fr.project_target(fr.lidar_to_camera(pts))
            cam = fr.lidar_to_camera(pts)
            dep = fr.depth()
            sc = W / dep.shape[1]
            # visible = the camera's depth at that pixel is the point itself, not something in front of it
            vis = ok.copy()
            dz = dep[np.clip((v[ok] / sc).astype(int), 0, dep.shape[0] - 1), np.clip((u[ok] / sc).astype(int), 0, dep.shape[1] - 1)]
            vis[ok] = np.abs(dz - cam[ok, 0]) <= 0.03 * cam[ok, 0] + 30.0
            hidden_total[0] += int((ok & ~vis).sum())
            ok = vis
            ui, vi, ci = u[ok].astype(int), v[ok].astype(int), cls[ok]
            # agreement with the mask, 3x3 neighbourhood
            match = np.zeros(len(ui), dtype=bool)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    match |= seg[np.clip(vi + dy, 0, H - 1), np.clip(ui + dx, 0, W - 1)] == ci
            for c in range(K):
                sel = ci == c
                seen[c] += sel.sum()
                agree[c] += match[sel].sum()
            dot = np.where((ci == 0)[:, None], 255.0, COLOURS[ci])  # background hits white, others by class
            for dy in (0, 1):
                for dx in (0, 1):
                    lid[np.clip(vi + dy, 0, H - 1), np.clip(ui + dx, 0, W - 1)] = dot

        pic = np.concatenate([img, overlay, lid], axis=1).clip(0, 255).astype(np.uint8)
        name = f"{os.path.basename(os.path.dirname(os.path.dirname(fr.base)))}_{os.path.basename(os.path.dirname(fr.base))}_{os.path.basename(fr.base)}.png"
        Image.fromarray(pic).save(os.path.join(out_dir, name))

    print(f"{len(frames)} frames checked, pictures in {out_dir}\n")
    print(f"{'class':<11}{'image %':>9}{'lidar pts':>11}{'visible':>9}{'agree %':>9}")
    for c, name in enumerate(dd.SEG_CLASSES):
        a = 100.0 * agree[c] / seen[c] if seen[c] else float("nan")
        print(f"{name:<11}{100.0 * pix[c] / pix.sum():>9.1f}{int(pts_per_class[c]):>11}{int(seen[c]):>9}{a:>9.1f}")
    tot = 100.0 * agree.sum() / max(seen.sum(), 1)
    print(f"\nLiDAR points the camera can see that agree with the mask: {tot:.1f} %")
    print(f"points inside the image but hidden from the camera (not compared): {hidden_total[0]}")


if __name__ == "__main__":
    main()
