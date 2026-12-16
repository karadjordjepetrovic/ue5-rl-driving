"""Phase 6B: segmentation network (camera image -> class per pixel: background, road, car, obstacle).

A strided stem halves the 1280x720 frame, the same small U-Net as the upscaler works at 640x360,
and the class scores are upsampled back to full resolution. ~0.3M parameters with the default widths,
so it can run next to the upscaler in the engine.
"""
import torch.nn as nn
import torch.nn.functional as F

from model import UNet


class SegNet(nn.Module):
    def __init__(self, classes=4, ch=(32, 64, 96)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, ch[0], 3, stride=2, padding=1), nn.ReLU(inplace=True))
        self.net = UNet(ch[0], classes, ch)

    def forward(self, img):
        """img (B, 3, H, W) in [0, 1] -> logits (B, classes, H, W)."""
        x = self.stem(img * 2.0 - 1.0)
        return F.interpolate(self.net(x), size=img.shape[-2:], mode="bilinear", align_corners=False)
