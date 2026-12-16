"""Phase 6B: frames + class masks for segmentation training.

The image the network sees depends on --input:
  native   : the high-res target render (best case: a full-resolution camera)
  bilinear : the cheap low-res input, stretched 2x with bilinear (jitter undone)
  <name>   : an upscaler's output, saved by upscale_dataset.py (e.g. ts1)
All are on the target grid, aligned with the mask.
"""
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

import drivedata as dd
from model import upsample_jittered


def frames_of(root, split):
    return [f for seq in dd.list_sequences(root, split) for f in seq.frames if f.has_seg()]


def load_image(fr, kind):
    """uint8 H x W x 3 on the target grid."""
    if kind == "native":
        return fr.target()
    if kind == "bilinear":
        inp = torch.from_numpy(np.array(fr.input())).permute(2, 0, 1)[None].float() / 255.0
        jit = torch.tensor(fr.jitter, dtype=torch.float32)[None]
        out = upsample_jittered(inp, jit, 2).clamp(0, 1)[0]
        return (out.permute(1, 2, 0) * 255.0 + 0.5).byte().numpy()
    return np.asarray(Image.open(fr.base + f"_{kind}.png").convert("RGB"))


def to_tensors(img, seg):
    # np.array copies: images from PIL are read-only, and crops/flips are views
    return (torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0,
            torch.from_numpy(np.array(seg)).long())


class SegCrops(Dataset):
    """Training: random crop of a random frame, random left-right flip."""

    def __init__(self, frames, kind, crop=(384, 640), items_per_epoch=10000):
        self.frames, self.kind, self.crop, self.n = frames, kind, crop, items_per_epoch

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        fr = self.frames[random.randrange(len(self.frames))]
        img, seg = load_image(fr, self.kind), fr.seg()
        H, W = seg.shape
        ch, cw = self.crop
        y, x = random.randrange(0, H - ch + 1), random.randrange(0, W - cw + 1)
        img, seg = img[y:y + ch, x:x + cw], seg[y:y + ch, x:x + cw]
        if random.random() < 0.5:
            img, seg = img[:, ::-1], seg[:, ::-1]
        return to_tensors(img, seg)


class SegFull(Dataset):
    """Evaluation: whole frames."""

    def __init__(self, frames, kind):
        self.frames, self.kind = frames, kind

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        fr = self.frames[i]
        return to_tensors(load_image(fr, self.kind), fr.seg())


def confusion(pred, seg, k=4):
    """k x k counts, rows = truth, cols = prediction."""
    idx = seg.reshape(-1) * k + pred.reshape(-1)
    return torch.bincount(idx, minlength=k * k).reshape(k, k)


def iou(conf):
    conf = conf.double()
    tp = conf.diag()
    return (tp / (conf.sum(0) + conf.sum(1) - tp).clamp(min=1)).tolist()
