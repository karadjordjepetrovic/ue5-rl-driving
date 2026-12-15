"""Export a trained upscaler to ONNX for Unreal's NNE, plus a test sequence to check it in the engine.

    python ml/export_onnx.py --data $data --name tu2

Writes ml/exports/<name>/:
  <name>_fp32.onnx      one recurrent step, all float32
  <name>_fp16.onnx      same, but the U-Net (where the time goes) runs in float16; warping stays float32
  sample/               one test sequence as raw float32 tensors, plus PyTorch's outputs for it:
    sample.json         shapes and file list
    fNN_in.bin          inputs of frame NN, concatenated in ONNX input order (prev_out is NOT included:
                        the engine feeds its own previous output, zeros for frame 0)
    fNN_expected.bin    PyTorch's output for frame NN (1x3xHxW float32)
    fNN_input.png / fNN_target.png / fNN_torch.png   for looking at

ONNX inputs (batch 1, static shapes):
  inp (1,3,h,w) [0,1] | depth (1,1,h,w) cm | mv (1,2,h,w) input px | valid (1,1,h,w) 0/1 | jitter (1,2) input px |
  prev_out (1,3,H,W) [0,1]   ->   output out (1,3,H,W) [0,1]
For frame 0 pass valid = 0 and anything (e.g. zeros) as prev_out: invalid history is replaced by bilinear.
"""
import argparse
import json
import os
import sys

# Extra packages (onnx, onnxruntime) live in ml/pydeps so the editor's Python stays untouched:
#   & $py -m pip install --target ml\pydeps onnx onnxruntime
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pydeps"))

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import drivedata as dd
from clips import load_sequence, to_tensors
from model import TemporalUpscaler

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_NAMES = ["inp", "depth", "mv", "valid", "jitter", "prev_out"]


class HalfNet(nn.Module):
    """Runs the wrapped U-Net in float16 with float32 in/out."""

    def __init__(self, net):
        super().__init__()
        self.net = net.half()

    def forward(self, x):
        return self.net(x.half()).float()


class OnnxStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inp, depth, mv, valid, jitter, prev_out):
        return self.model.step(inp, depth, mv, valid, jitter, prev_out).clamp(0, 1)


def to_u8(t):
    return (t[0].permute(1, 2, 0).clamp(0, 1) * 255.0 + 0.5).byte().cpu().numpy()


def load_model(name, checkpoint, device):
    ck = torch.load(os.path.join(HERE, "checkpoints", name, checkpoint), map_location=device, weights_only=False)
    model = TemporalUpscaler(factor=2, ch=tuple(ck["channels"])).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", default="tu2")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--sample-split", default="test")
    ap.add_argument("--sample-index", type=int, default=0, help="which sequence of that split to export as the sample")
    args = ap.parse_args()

    out_dir = os.path.join(HERE, "exports", args.name)
    sample_dir = os.path.join(out_dir, "sample")
    os.makedirs(sample_dir, exist_ok=True)

    # 1. Sample sequence and PyTorch reference outputs (float32, CPU, exactly what the ONNX file computes).
    model, ck = load_model(args.name, args.checkpoint, "cpu")
    print(f"{args.name}/{args.checkpoint}: step {ck['step']}, {sum(p.numel() for p in model.parameters()) / 1e3:.0f}k parameters")
    seq = dd.list_sequences(args.data, args.sample_split)[args.sample_index]
    b = to_tensors(*load_sequence(seq))
    T, _, h, w = b["inp"].shape
    H, W = b["tgt"].shape[-2:]
    step = OnnxStep(model)
    prev = torch.zeros(1, 3, H, W)
    files = []
    with torch.no_grad():
        for t in range(T):
            ins = [b["inp"][t:t + 1], b["depth"][t:t + 1], b["mv"][t:t + 1], b["valid"][t:t + 1], b["jitter"][t:t + 1]]
            if t == 0:
                ins[3] = torch.zeros_like(ins[3])
            out = step(*ins, prev)
            np.concatenate([x.numpy().astype(np.float32).ravel() for x in ins]).tofile(os.path.join(sample_dir, f"f{t:02d}_in.bin"))
            out.numpy().astype(np.float32).tofile(os.path.join(sample_dir, f"f{t:02d}_expected.bin"))
            Image.fromarray(to_u8(b["inp"][t:t + 1])).save(os.path.join(sample_dir, f"f{t:02d}_input.png"))
            Image.fromarray(to_u8(b["tgt"][t:t + 1])).save(os.path.join(sample_dir, f"f{t:02d}_target.png"))
            Image.fromarray(to_u8(out)).save(os.path.join(sample_dir, f"f{t:02d}_torch.png"))
            files.append({"in": f"f{t:02d}_in.bin", "expected": f"f{t:02d}_expected.bin"})
            prev = out
    with open(os.path.join(sample_dir, "sample.json"), "w") as f:
        json.dump({"sequence": seq.folder, "frames": T, "input_size": [w, h], "output_size": [W, H],
                   "inputs": {"inp": [1, 3, h, w], "depth": [1, 1, h, w], "mv": [1, 2, h, w], "valid": [1, 1, h, w],
                              "jitter": [1, 2], "prev_out": [1, 3, H, W]},
                   "files": files}, f, indent=2)
    print(f"sample: {seq.camera_folder} seq {seq.index}, {T} frames -> {sample_dir}")

    # 2. ONNX export, float32 and float16 U-Net.
    dummy = (torch.rand(1, 3, h, w), torch.full((1, 1, h, w), 1000.0), torch.zeros(1, 2, h, w),
             torch.ones(1, 1, h, w), torch.zeros(1, 2), torch.rand(1, 3, H, W))
    for precision in ("fp32", "fp16"):
        m, _ = load_model(args.name, args.checkpoint, "cpu")
        if precision == "fp16":
            m.net = HalfNet(m.net)
        path = os.path.join(out_dir, f"{args.name}_{precision}.onnx")
        torch.onnx.export(OnnxStep(m).eval(), dummy, path, input_names=INPUT_NAMES, output_names=["out"],
                          opset_version=args.opset, do_constant_folding=True, dynamo=False)
        print(f"exported {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
        verify(path, sample_dir)


def verify(path, sample_dir):
    """Run the exported file with ONNX Runtime (CPU) on the sample and compare with PyTorch."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("  (onnxruntime not installed: skipping the check)")
        return
    with open(os.path.join(sample_dir, "sample.json")) as f:
        s = json.load(f)
    shapes = s["inputs"]
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    prev = np.zeros(shapes["prev_out"], np.float32)
    errs = []
    for fr in s["files"]:
        raw = np.fromfile(os.path.join(sample_dir, fr["in"]), np.float32)
        feeds, o = {}, 0
        for k in INPUT_NAMES[:5]:
            n = int(np.prod(shapes[k]))
            feeds[k] = raw[o:o + n].reshape(shapes[k])
            o += n
        feeds["prev_out"] = prev
        out = sess.run(None, feeds)[0]
        exp = np.fromfile(os.path.join(sample_dir, fr["expected"]), np.float32).reshape(out.shape)
        errs.append(float(np.abs(out - exp).max()))
        prev = out
    print(f"  ONNX Runtime vs PyTorch, max abs error per frame: {' '.join(f'{e:.4f}' for e in errs)}")


if __name__ == "__main__":
    main()
