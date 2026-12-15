"""Image metrics and warping in PyTorch. Images are float tensors (N, C, H, W) in [0, 1]."""
import torch
import torch.nn.functional as F


def psnr(a, b, mask=None):
    """Peak signal-to-noise ratio in dB (higher = closer). mask: (N, 1, H, W) bool, optional."""
    d = (a - b) ** 2
    if mask is not None:
        m = mask.expand_as(d)
        mse = d[m].mean()
    else:
        mse = d.mean()
    return float(10.0 * torch.log10(1.0 / mse.clamp_min(1e-10)))


def _gauss(size=11, sigma=1.5, device="cpu"):
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(a, b):
    """Structural similarity (0..1, higher = closer), standard 11x11 Gaussian window, per channel."""
    C = a.shape[1]
    w = _gauss(device=a.device).expand(C, 1, 11, 11)
    mu_a = F.conv2d(a, w, groups=C)
    mu_b = F.conv2d(b, w, groups=C)
    va = F.conv2d(a * a, w, groups=C) - mu_a ** 2
    vb = F.conv2d(b * b, w, groups=C) - mu_b ** 2
    cov = F.conv2d(a * b, w, groups=C) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return float(s.mean())


def pixel_grid(h, w, device):
    """Pixel centres (1, H, W, 2) in pixel units (x, y)."""
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32) + 0.5,
                            torch.arange(w, device=device, dtype=torch.float32) + 0.5, indexing="ij")
    return torch.stack([xs, ys], dim=-1)[None]


def sample_at(img, xy, mode="bilinear"):
    """Sample img (N, C, H, W) at pixel positions xy (N, H', W', 2) (pixel centres at +0.5)."""
    h, w = img.shape[-2:]
    g = torch.stack([2 * xy[..., 0] / w - 1, 2 * xy[..., 1] / h - 1], dim=-1).to(img.dtype)
    return F.grid_sample(img, g, mode=mode, padding_mode="border", align_corners=False)


def warp(img, flow):
    """Backward warp: out(p) = img(p + flow(p)). flow (N, 2, H, W) in pixels of img's grid."""
    xy = pixel_grid(img.shape[-2], img.shape[-1], img.device) + flow.permute(0, 2, 3, 1)
    return sample_at(img, xy)


def flicker(out_t, out_prev, gt_t, gt_prev, flow, mask):
    """Temporal error: how much the frame-to-frame change of the output differs from the change of
    the ground truth, after following the motion. 0 = as stable as the reference. In 0..255 units."""
    d_out = out_t - warp(out_prev, flow)
    d_gt = gt_t - warp(gt_prev, flow)
    e = (d_out - d_gt).abs()
    m = mask.expand_as(e)
    return float(e[m].mean() * 255.0)
