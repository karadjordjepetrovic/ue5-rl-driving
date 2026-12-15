"""Side-by-side videos from a live-upscaler recording (Saved/LiveUpscaler/<time>/).

    python ml/make_video.py Saved/LiveUpscaler/20261215_114844

Writes into that folder:
  three_panel.mp4       input (bilinear) | neural upscaler | native, 3840x720   (two panels if no native_*.png)
  three_panel_zoom.mp4  the centre of each, 2x larger
Uses ffmpeg from the imageio-ffmpeg package in ml/pydeps (or ffmpeg on the PATH).
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pydeps"))


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        sys.exit("ffmpeg not found: run  & $py -m pip install --target ml\\pydeps imageio-ffmpeg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--no-labels", action="store_true")
    args = ap.parse_args()

    folder = os.path.abspath(args.folder)
    panels = [("input", "Input 640x360 (bilinear)"), ("model", "Neural upscaler")]
    if glob.glob(os.path.join(folder, "native_*.png")):
        panels.append(("native", "Native 1280x720"))
    font = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "arial.ttf").replace("\\", "/").replace(":", "\\:")
    style = f"fontfile='{font}':fontsize=34:fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=8:x=20:y=20"

    for zoom in (False, True):
        chains = []
        for i, (prefix, label) in enumerate(panels):
            f = []
            if prefix == "input":
                f.append("scale=1280:720:flags=bilinear")
            if zoom:
                f += ["crop=640:360:320:180", "scale=1280:720:flags=neighbor"]
            if not args.no_labels:
                f.append(f"drawtext=text='{label}':{style}")
            chains.append(f"[{i}:v]{','.join(f) if f else 'null'}[p{i}]")
        graph = ";".join(chains) + ";" + "".join(f"[p{i}]" for i in range(len(panels))) + f"hstack=inputs={len(panels)}[v]"
        out = os.path.join(folder, "three_panel_zoom.mp4" if zoom else "three_panel.mp4")
        cmd = [ffmpeg_exe(), "-y"]
        for prefix, _ in panels:
            cmd += ["-framerate", str(args.fps), "-i", os.path.join(folder, f"{prefix}_%05d.png")]
        cmd += ["-filter_complex", graph, "-map", "[v]", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", out]
        print(f"writing {out}")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr[-2000:])
            sys.exit("ffmpeg failed (try --no-labels if the error mentions the font)")
    print("done")


if __name__ == "__main__":
    main()
