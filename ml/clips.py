"""PyTorch datasets over the 5A capture: random crops of whole sequences (training) and full frames (eval).

Needs motion.npz in every sequence folder (ml/prepare.py).
"""
import random

import numpy as np
import torch
from torch.utils.data import Dataset

import drivedata as dd
from prepare import motion_path


def load_sequence(seq):
    """Everything for one sequence as numpy arrays (T first)."""
    frames = seq.frames
    inp = np.stack([f.input() for f in frames])            # T,h,w,3 uint8
    tgt = np.stack([f.target() for f in frames])           # T,H,W,3 uint8
    depth = np.stack([f.depth() for f in frames])          # T,h,w float32
    jit = np.stack([f.jitter for f in frames]).astype(np.float32)  # T,2
    m = np.load(motion_path(seq.folder))
    valid = m["valid"]
    # Invalid pixels can hold huge or infinite motion (points behind the previous camera overflow
    # float16): zero them so they never reach the network.
    mv = np.where(valid[..., None], np.nan_to_num(m["mv"].astype(np.float32), posinf=0.0, neginf=0.0), 0.0)
    return inp, tgt, depth, np.clip(mv, -512.0, 512.0).astype(np.float32), valid, jit


def to_tensors(inp, tgt, depth, mv, valid, jit):
    """numpy (T first, channels last) -> torch (T, C, H, W), images in [0, 1]."""
    return {
        "inp": torch.from_numpy(np.ascontiguousarray(inp)).permute(0, 3, 1, 2).float() / 255.0,
        "tgt": torch.from_numpy(np.ascontiguousarray(tgt)).permute(0, 3, 1, 2).float() / 255.0,
        "depth": torch.from_numpy(np.ascontiguousarray(depth))[:, None],
        "mv": torch.from_numpy(np.ascontiguousarray(mv)).permute(0, 3, 1, 2),
        "valid": torch.from_numpy(np.ascontiguousarray(valid))[:, None].float(),
        "jitter": torch.from_numpy(np.ascontiguousarray(jit)),
    }


class CropClips(Dataset):
    """Training: one random crop of one sequence per item, random horizontal flip."""

    def __init__(self, seqs, crop=128, factor=2, flip=True, items_per_epoch=None):
        self.seqs, self.crop, self.factor, self.flip = seqs, crop, factor, flip
        self.n = items_per_epoch or len(seqs)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        seq = self.seqs[random.randrange(len(self.seqs))]
        inp, tgt, depth, mv, valid, jit = load_sequence(seq)
        T, h, w = depth.shape
        c, f = self.crop, self.factor
        x0, y0 = random.randrange(0, w - c + 1), random.randrange(0, h - c + 1)
        inp = inp[:, y0:y0 + c, x0:x0 + c]
        tgt = tgt[:, y0 * f:(y0 + c) * f, x0 * f:(x0 + c) * f]
        depth = depth[:, y0:y0 + c, x0:x0 + c]
        mv = mv[:, y0:y0 + c, x0:x0 + c].copy()
        valid = valid[:, y0:y0 + c, x0:x0 + c].copy()

        # The history only exists inside the crop: motion pointing outside it is invalid.
        u, v = np.meshgrid(np.arange(c) + 0.5, np.arange(c) + 0.5)
        px, py = u[None] + mv[..., 0], v[None] + mv[..., 1]
        valid &= (px >= 0) & (px < c) & (py >= 0) & (py < c)

        if self.flip and random.random() < 0.5:
            # Mirror left-right: x motion and x jitter change sign.
            inp, tgt, depth, mv, valid = inp[:, :, ::-1], tgt[:, :, ::-1], depth[:, :, ::-1], mv[:, :, ::-1].copy(), valid[:, :, ::-1]
            mv[..., 0] *= -1
            jit = jit.copy()
            jit[:, 0] *= -1
        return to_tensors(inp, tgt, depth, mv, valid, jit)


class FullClips(Dataset):
    """Evaluation: whole frames of whole sequences."""

    def __init__(self, seqs):
        self.seqs = seqs

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        return to_tensors(*load_sequence(self.seqs[i]))
