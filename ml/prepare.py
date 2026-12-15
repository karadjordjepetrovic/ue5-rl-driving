"""Precompute motion vectors for every valid sequence once: <seq>/motion.npz (mv float16, valid bool).

Training reads these instead of recomputing them. Runs in parallel; existing files are skipped.

    python ml/prepare.py --data Saved/Datasets/drive_YYYYMMDD_HHMMSS
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np

import drivedata as dd


def motion_path(seq_folder):
    return os.path.join(seq_folder, "motion.npz")


def prepare_one(job):
    folder, rig_offset, rig_rot = job
    out = motion_path(folder)
    if os.path.exists(out):
        return 0
    seq = dd.Sequence(folder)
    w, h = seq.frames[0].input_size
    T = len(seq)
    mv = np.zeros((T, h, w, 2), np.float16)
    valid = np.zeros((T, h, w), bool)
    depths = [f.depth() for f in seq.frames]
    for t in range(1, T):
        m, v = dd.motion_vectors(seq.frames[t - 1], seq.frames[t], rig_offset, rig_rot,
                                 depth_cur=depths[t], depth_prev=depths[t - 1])
        mv[t], valid[t] = m.astype(np.float16), v
    np.savez(out, mv=mv, valid=valid)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()

    info = dd.load_dataset_info(args.data)
    rig_offset, rig_rot = dd.own_car_box(info)
    seqs = dd.list_sequences(args.data)
    jobs = [(s.folder, rig_offset, rig_rot) for s in seqs]
    print(f"{len(jobs)} valid sequences, {args.workers} workers")
    t0, done = time.time(), 0
    with mp.Pool(args.workers) as pool:
        for i, n in enumerate(pool.imap_unordered(prepare_one, jobs), 1):
            done += n
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} ({done} new), {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
