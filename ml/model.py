"""Recurrent temporal upscaler: low-res jittered frame + depth + motion + warped history -> high-res frame.

Per frame t:
  base    = bilinear upscale of the input (jitter undone)
  history = previous OUTPUT warped to frame t with the motion vectors (falls back to base where invalid)
  a small U-Net, run at INPUT resolution, sees [input, depth, motion, valid, jitter, history (space-to-depth)]
  and predicts, per high-res pixel, a blend weight alpha and a residual:
  out = alpha * history + (1 - alpha) * base + residual
The last layer starts at zero, so an untrained model is a 50/50 blend of history and bilinear (a crude TAA).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import metrics as M


def upsample_jittered(inp, jitter, factor, mode="bilinear"):
    """inp (B, 3, h, w), jitter (B, 2) in input pixels -> (B, 3, h*f, w*f) on the unjittered grid."""
    B, _, h, w = inp.shape
    H, W = h * factor, w * factor
    xy = M.pixel_grid(H, W, inp.device) / factor + jitter[:, None, None, :].to(inp.dtype)
    g = torch.stack([2 * xy[..., 0] / w - 1, 2 * xy[..., 1] / h - 1], dim=-1)
    return F.grid_sample(inp, g.to(inp.dtype), mode=mode, padding_mode="border", align_corners=False)


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin, cout, ch=(32, 64, 96)):
        super().__init__()
        self.enc0 = conv_block(cin, ch[0])
        self.down1 = nn.Conv2d(ch[0], ch[1], 3, stride=2, padding=1)
        self.enc1 = conv_block(ch[1], ch[1])
        self.down2 = nn.Conv2d(ch[1], ch[2], 3, stride=2, padding=1)
        self.enc2 = conv_block(ch[2], ch[2])
        self.dec1 = conv_block(ch[2] + ch[1], ch[1])
        self.dec0 = conv_block(ch[1] + ch[0], ch[0])
        self.head = nn.Conv2d(ch[0], cout, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(F.relu(self.down1(e0)))
        e2 = self.enc2(F.relu(self.down2(e1)))
        u1 = F.interpolate(e2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], 1))
        u0 = F.interpolate(d1, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        d0 = self.dec0(torch.cat([u0, e0], 1))
        return self.head(d0)


class TemporalUpscaler(nn.Module):
    def __init__(self, factor=2, ch=(32, 64, 96)):
        super().__init__()
        self.factor = factor
        f2 = factor * factor
        cin = 3 + 1 + 2 + 1 + 2 + 3 * f2   # input, depth, motion, valid, jitter, history (space-to-depth)
        self.net = UNet(cin, 4 * f2, ch)  # per high-res pixel: 3 residual + 1 alpha

    def step(self, inp, depth, mv, valid, jitter, prev_out):
        """One frame. inp (B,3,h,w) in [0,1]; depth (B,1,h,w) cm; mv (B,2,h,w) input pixels;
        valid (B,1,h,w) 0/1; jitter (B,2); prev_out (B,3,H,W) or None. Returns (B,3,H,W)."""
        f = self.factor
        base = upsample_jittered(inp, jitter, f)
        if prev_out is None:
            hist = base
            valid = torch.zeros_like(valid)
        else:
            flow = F.interpolate(mv, scale_factor=f, mode="nearest") * f
            hist = M.warp(prev_out, flow)
            v_hr = F.interpolate(valid, scale_factor=f, mode="nearest")
            hist = hist * v_hr + base * (1 - v_hr)

        d = torch.log(depth.clamp(10.0, 65000.0) / 100.0) / 7.0
        h, w = inp.shape[-2:]
        jit = jitter[:, :, None, None].to(inp.dtype).expand(-1, -1, h, w)
        x = torch.cat([inp, d, mv / 32.0, valid, jit, F.pixel_unshuffle(hist, f)], 1)

        o = F.pixel_shuffle(self.net(x), f)
        alpha = torch.sigmoid(o[:, 3:4])
        return alpha * hist + (1 - alpha) * base + o[:, :3]

    def forward(self, inp, depth, mv, valid, jitter):
        """Whole clip: tensors (B, T, ...). Returns outputs (B, T, 3, H, W)."""
        outs, prev = [], None
        for t in range(inp.shape[1]):
            out = self.step(inp[:, t], depth[:, t], mv[:, t], valid[:, t], jitter[:, t], prev)
            outs.append(out)
            prev = out.clamp(0, 1)
        return torch.stack(outs, 1)
