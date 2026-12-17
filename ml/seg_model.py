"""Phase 6B: segmentation network (camera image -> class per pixel: background, road, car, obstacle).

arch "half": a strided stem halves the 1280x720 frame, the same small U-Net as the upscaler works at
640x360, and the class scores are upsampled back (~0.5M parameters). Fast, but any detail finer than
the half-resolution grid is lost before the network sees it.

arch "full": the same half-resolution U-Net, plus a full-resolution detail branch (a few cheap convs on
the original frame) that is joined with the upsampled U-Net features before the classifier. Small and
distant objects keep their full-resolution edges, so detail added by the upscaler can actually be used.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import UNet


class SegNet(nn.Module):
    def __init__(self, classes=4, ch=(32, 64, 96), arch="half", detail=16):
        super().__init__()
        self.arch = arch
        self.stem = nn.Sequential(nn.Conv2d(3, ch[0], 3, stride=2, padding=1), nn.ReLU(inplace=True))
        if arch == "half":
            self.net = UNet(ch[0], classes, ch)
        elif arch == "full":
            feat = ch[0]
            self.net = UNet(ch[0], feat, ch)
            nn.init.kaiming_normal_(self.net.head.weight)  # UNet zero-inits its head (for the upscaler); here it feeds more layers
            self.detail = nn.Sequential(
                nn.Conv2d(3, detail, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(detail, detail, 3, padding=1), nn.ReLU(inplace=True))
            self.fuse = nn.Sequential(
                nn.Conv2d(feat + detail, feat, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(feat, classes, 1))
        else:
            raise ValueError(arch)

    def forward(self, img):
        """img (B, 3, H, W) in [0, 1] -> logits (B, classes, H, W)."""
        x = img * 2.0 - 1.0
        y = self.net(self.stem(x))
        y = F.interpolate(y, size=img.shape[-2:], mode="bilinear", align_corners=False)
        if self.arch == "half":
            return y
        return self.fuse(torch.cat([F.relu(y), self.detail(x)], 1))
