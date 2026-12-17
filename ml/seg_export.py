"""Phase 6B: export a trained segmentation network to ONNX for Unreal's NNE.

    python ml/seg_export.py --data $data --name seg2_ts1

Writes ml/exports/<name>/<name>_fp32.onnx and <name>_fp16.onnx (network in float16, float32 in/out).
ONNX: input img (1,3,720,1280) in [0,1] (planar RGB, sRGB-encoded values -- exactly the upscaler's output
buffer) -> output cls (1,1,720,1280) float: class id per pixel (0 background, 1 road, 2 car, 3 obstacle).
Taking the class (argmax) inside the model keeps the engine side to one small colouring pass.
Checks both files with ONNX Runtime on a few test frames: share of pixels whose class matches PyTorch.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pydeps"))

import numpy as np
import torch
import torch.nn as nn

from seg_data import frames_of, load_image
from seg_model import SegNet

HERE = os.path.dirname(os.path.abspath(__file__))


class OnnxSeg(nn.Module):
    def __init__(self, net, half=False):
        super().__init__()
        self.net = net.half() if half else net
        self.half = half

    def forward(self, img):
        x = img.clamp(0, 1)
        logits = self.net(x.half() if self.half else x)
        return logits.argmax(1, keepdim=True).float()


def load(name, checkpoint="best.pt"):
    ck = torch.load(os.path.join(HERE, "checkpoints", name, checkpoint), map_location="cpu", weights_only=False)
    net = SegNet(4, tuple(ck["channels"]), arch=ck.get("arch", "half")).eval()
    net.load_state_dict(ck["model"])
    return net, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", default="seg2_ts1")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--frames", type=int, default=4, help="test frames for the ONNX Runtime check")
    args = ap.parse_args()

    out_dir = os.path.join(HERE, "exports", args.name)
    os.makedirs(out_dir, exist_ok=True)
    net, ck = load(args.name, args.checkpoint)
    kind = ck["input"]
    print(f"{args.name}/{args.checkpoint}: step {ck['step']}, input {kind}, arch {ck.get('arch', 'half')}, "
          f"{sum(p.numel() for p in net.parameters()) / 1e3:.0f}k parameters")

    frames = frames_of(args.data, "test")
    frames = frames[::max(1, len(frames) // args.frames)][:args.frames]
    imgs = [torch.from_numpy(np.array(load_image(f, kind))).permute(2, 0, 1)[None].float() / 255.0 for f in frames]
    H, W = imgs[0].shape[-2:]
    with torch.no_grad():
        expected = [OnnxSeg(net).eval()(x).numpy() for x in imgs]

    for precision in ("fp32", "fp16"):
        m, _ = load(args.name, args.checkpoint)
        path = os.path.join(out_dir, f"{args.name}_{precision}.onnx")
        torch.onnx.export(OnnxSeg(m, half=precision == "fp16").eval(), (torch.rand(1, 3, H, W),), path,
                          input_names=["img"], output_names=["cls"], opset_version=args.opset,
                          do_constant_folding=True, dynamo=False)
        print(f"exported {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
        try:
            import onnxruntime as ort
        except ImportError:
            print("  (onnxruntime not installed: skipping the check)")
            continue
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        same = [np.mean(sess.run(None, {"img": x.numpy()})[0] == e) for x, e in zip(imgs, expected)]
        print(f"  ONNX Runtime vs PyTorch: {100 * np.mean(same):.3f}% of pixels get the same class ({len(imgs)} test frames)")


if __name__ == "__main__":
    main()
