"""Check the motion vectors: warp the previous target frame onto the current one and compare.

If the motion vectors are right, the warped previous frame matches the current frame much better
than the unwarped one does (higher PSNR on the valid pixels). Also writes one picture per checked
sequence: current | warped previous | error x4 | valid mask.

    python ml/check_motion.py --data Saved/Datasets/drive_YYYYMMDD_HHMMSS --split val --sequences 10
"""
import argparse
import os

import numpy as np
from PIL import Image

import drivedata as dd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--sequences", type=int, default=10)
    ap.add_argument("--out", default=None, help="folder for pictures (default: <data>/checks)")
    args = ap.parse_args()

    info = dd.load_dataset_info(args.data)
    rig_offset, rig_rot = dd.own_car_box(info)
    out_dir = args.out or os.path.join(args.data, "checks")
    os.makedirs(out_dir, exist_ok=True)

    seqs = dd.list_sequences(args.data, args.split)
    step = max(1, len(seqs) // args.sequences)
    seqs = seqs[::step][:args.sequences]
    print(f"{len(seqs)} {args.split} sequences checked")

    rows = []
    for seq in seqs:
        for t in range(1, len(seq)):
            prev, cur = seq.frames[t - 1], seq.frames[t]
            mv, valid = dd.motion_vectors(prev, cur, rig_offset, rig_rot)
            factor = cur.target_size[0] // cur.input_size[0]
            mv_t = dd.upscale_motion(mv, factor)
            valid_t = np.repeat(np.repeat(valid, factor, 0), factor, 1)
            a, b = prev.target(), cur.target()
            warped = dd.warp_bilinear(a, mv_t)
            rows.append((dd.psnr(a, b, valid_t), dd.psnr(warped, b, valid_t), valid.mean(),
                         float(np.abs(mv).max())))
            if t == len(seq) // 2:
                err = np.clip(np.abs(warped - b.astype(np.float32)) * 4, 0, 255).astype(np.uint8)
                mask = np.repeat((valid_t * 255).astype(np.uint8)[..., None], 3, axis=2)
                top = np.concatenate([b, warped.clip(0, 255).astype(np.uint8)], axis=1)
                bottom = np.concatenate([err, mask], axis=1)
                Image.fromarray(np.concatenate([top, bottom], axis=0)).resize((1280, 720)).save(
                    os.path.join(out_dir, f"{seq.camera_folder}_seq{seq.index:05d}_f{t:02d}.png"))
        r = np.array(rows[-(len(seq) - 1):])
        print(f"  {seq.camera_folder} seq {seq.index:3d}: PSNR no warp {r[:, 0].mean():5.1f} dB -> warped {r[:, 1].mean():5.1f} dB, "
              f"valid {r[:, 2].mean():4.0%}, max motion {r[:, 3].max():5.1f} px")

    r = np.array(rows)
    print(f"ALL: PSNR no warp {r[:, 0].mean():.2f} dB -> warped {r[:, 1].mean():.2f} dB "
          f"(+{r[:, 1].mean() - r[:, 0].mean():.2f}), valid pixels {r[:, 2].mean():.1%}")
    print(f"pictures in {out_dir}")


if __name__ == "__main__":
    main()
