"""Reference timing in PyTorch: one upscaler step at full resolution (640x360 -> 1280x720), batch 1.

    python ml/benchmark.py --name tu2

Compare with the in-engine numbers from ADrivingUpscalerBenchmark (NNE / DirectML).
"""
import argparse
import os
import time

import torch

from model import TemporalUpscaler

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="tu2")
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--channels", default="", help="time an untrained model of this size instead, e.g. 24,48,72 (speed does not depend on the weights)")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    if args.channels:
        model = TemporalUpscaler(factor=2, ch=tuple(int(c) for c in args.channels.split(","))).to(device).eval()
        args.name = f"untrained {args.channels}"
    else:
        ck = torch.load(os.path.join(HERE, "checkpoints", args.name, "best.pt"), map_location=device, weights_only=False)
        model = TemporalUpscaler(factor=2, ch=tuple(ck["channels"])).to(device).eval()
        model.load_state_dict(ck["model"])
    h, w = 360, 640
    x = (torch.rand(1, 3, h, w, device=device), torch.full((1, 1, h, w), 1000.0, device=device),
         torch.zeros(1, 2, h, w, device=device), torch.ones(1, 1, h, w, device=device),
         torch.zeros(1, 2, device=device), torch.rand(1, 3, 2 * h, 2 * w, device=device))
    print(f"{args.name}: {sum(p.numel() for p in model.parameters()) / 1e3:.0f}k parameters, {device}"
          + (f" ({torch.cuda.get_device_name()})" if device == "cuda" else ""))
    for label, amp in (("fp32", False), ("fp16 (autocast)", True)):
        with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16, enabled=amp and device == "cuda"):
            for _ in range(10):
                model.step(*x)
            if device == "cuda":
                torch.cuda.synchronize()
            ms = []
            for _ in range(args.runs):
                t = time.perf_counter()
                model.step(*x)
                if device == "cuda":
                    torch.cuda.synchronize()
                ms.append((time.perf_counter() - t) * 1000)
        ms.sort()
        print(f"  {label:16s} mean {sum(ms) / len(ms):6.2f} ms   median {ms[len(ms) // 2]:6.2f} ms   min {ms[0]:6.2f} ms")


if __name__ == "__main__":
    main()
