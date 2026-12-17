"""Phase 6B: frames + class masks for segmentation training.

The image the network sees depends on --input:
  native   : the high-res target render (best case: a full-resolution camera)
  bilinear : the cheap low-res input, stretched 2x with bilinear (jitter undone)
  <name>   : an upscaler's output, saved by upscale_dataset.py (e.g. ts1)
All are on the target grid, aligned with the mask.
"""
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

import drivedata as dd
from model import upsample_jittered


IGNORE = 255  # label value that is left out of the loss and the scores


def frames_of(root, split):
    return [f for seq in dd.list_sequences(root, split) for f in seq.frames if f.has_seg()]


def ego_mask(root, sample=200, near_cm=350.0):
    """Pixels covered by the own car (bonnet), at target resolution: the camera is fixed to the car, so
    these pixels are very close in (almost) every frame. Computed once from the depth images and saved
    as <root>/ego_mask.png (255 = own car). Perception ignores them, as real stacks mask the ego vehicle."""
    path = os.path.join(root, "ego_mask.png")
    if os.path.exists(path):
        return np.asarray(Image.open(path)) > 127
    frames = [f for seq in dd.list_sequences(root, min_speed_kmh=0.0) for f in seq.frames]
    if not frames:
        raise SystemExit(f"no frames found in {root!r} -- check the --data folder")
    frames = frames[::max(1, len(frames) // sample)][:sample]
    near = np.mean([f.depth() < near_cm for f in frames], axis=0) > 0.9  # input resolution
    W, H = frames[0].target_size
    mask = np.asarray(Image.fromarray((near * 255).astype(np.uint8)).resize((W, H), Image.NEAREST)) > 127
    # grow by a few pixels so the bonnet's edge is covered too
    m = torch.from_numpy(mask.astype(np.float32))[None, None]
    mask = (torch.nn.functional.max_pool2d(m, 9, stride=1, padding=4)[0, 0] > 0).numpy()
    Image.fromarray((mask * 255).astype(np.uint8)).save(path)
    print(f"ego mask: {100 * mask.mean():.1f}% of the image -> {path}")
    return mask


def load_seg(fr, ego):
    seg = np.array(fr.seg())
    if ego is not None:
        seg[ego] = IGNORE
    return seg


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

    def __init__(self, frames, kind, crop=(384, 640), items_per_epoch=10000, ego=None):
        self.frames, self.kind, self.crop, self.n, self.ego = frames, kind, crop, items_per_epoch, ego

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        fr = self.frames[random.randrange(len(self.frames))]
        img, seg = load_image(fr, self.kind), load_seg(fr, self.ego)
        H, W = seg.shape
        ch, cw = self.crop
        y, x = random.randrange(0, H - ch + 1), random.randrange(0, W - cw + 1)
        img, seg = img[y:y + ch, x:x + cw], seg[y:y + ch, x:x + cw]
        if random.random() < 0.5:
            img, seg = img[:, ::-1], seg[:, ::-1]
        return to_tensors(img, seg)


class SegFull(Dataset):
    """Evaluation: whole frames."""

    def __init__(self, frames, kind, ego=None):
        self.frames, self.kind, self.ego = frames, kind, ego

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        fr = self.frames[i]
        return to_tensors(load_image(fr, self.kind), load_seg(fr, self.ego))


def confusion(pred, seg, k=4):
    """k x k counts, rows = truth, cols = prediction. Ignored pixels are left out."""
    keep = seg.reshape(-1) != IGNORE
    idx = seg.reshape(-1)[keep] * k + pred.reshape(-1)[keep]
    return torch.bincount(idx, minlength=k * k).reshape(k, k)


def iou(conf):
    conf = conf.double()
    tp = conf.diag()
    return (tp / (conf.sum(0) + conf.sum(1) - tp).clamp(min=1)).tolist()
