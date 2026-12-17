"""Phase 6C: camera-LiDAR fusion -> list of objects (cars, obstacles) with position and distance.

For every frame:
  1. LiDAR points -> camera image. Keep points the camera can see: not on the own bonnet, and not hidden
     behind something closer (a coarse depth buffer of the LiDAR points themselves -- no engine depth).
  2. Each point takes the class the segmentation network predicts at its pixel.
  3. Car / obstacle points are grouped into objects on a top-down grid (connected cells).
  4. Shape check, so camera mistakes (orange walls called "car") don't become objects: a car must be
     car-sized and stand on the ground, a cone must be small.
The same steps run with the ground-truth point classes ("oracle"): the best fusion can do with perfect
perception. Scores are against the true objects as the LiDAR sees them (same visible points, true labels).

    python ml/fusion.py --data $data --name seg2_ts1               # test split
    python ml/fusion.py --data $data --name seg2_ts1 --pictures 12 # + top-down pictures

Results -> ml/results/fusion/<name>/metrics.json (+ pictures).
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch
from PIL import Image, ImageDraw

import drivedata as dd
from seg_data import ego_mask, frames_of, load_image
from seg_model import SegNet

HERE = os.path.dirname(os.path.abspath(__file__))
CAR, OBST, ROAD = 2, 3, 1
RANGES = [(0, 2000), (2000, 4000), (4000, 8000)]  # cm, by distance to the object's nearest point


# ---------------------------------------------------------------- 1. visible points

def visible_points(fr, pts, ego, cell=12):
    """Indices of LiDAR points the camera sees, their pixel coords, and camera-space points."""
    cam = fr.lidar_to_camera(pts)
    u, v, ok = fr.project_target(cam)
    W, H = fr.target_size
    ui, vi = np.clip(u.astype(int), 0, W - 1), np.clip(v.astype(int), 0, H - 1)
    ok &= ~ego[vi, ui]
    idx = np.nonzero(ok)[0]
    # occlusion: per image cell, keep points close to the nearest point in that cell
    c = (vi[idx] // cell) * (W // cell + 1) + ui[idx] // cell
    d = cam[idx, 0]
    near = np.full(c.max() + 1 if len(c) else 1, np.inf)
    np.minimum.at(near, c, d)
    keep = d <= near[c] * 1.05 + 50.0
    idx = idx[keep]
    return idx, ui[idx], vi[idx]


# ---------------------------------------------------------------- 3. grouping into objects

def cluster(xy, cell=50.0):
    """Connected components of occupied top-down grid cells (8-neighbourhood). Returns a label per point.
    A fixed 50 cm grid: a coarser grid for far points (where LiDAR points spread out) was tried and merged
    cars driving close together, which cost more than the fragments it joined."""
    if len(xy) == 0:
        return np.zeros(0, int)
    keys = np.floor(xy / cell).astype(np.int64)
    cells = {}
    for i, k in enumerate(map(tuple, keys)):
        cells.setdefault(k, []).append(i)
    label = {}
    n = 0
    for start in cells:
        if start in label:
            continue
        stack = [start]
        label[start] = n
        while stack:
            cx, cy = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (cx + dx, cy + dy)
                    if nb in cells and nb not in label:
                        label[nb] = n
                        stack.append(nb)
        n += 1
    out = np.empty(len(xy), int)
    for k, ids in cells.items():
        out[ids] = label[k]
    return out


def ground_height(pts, cls):
    """LiDAR-frame height of the road near the car (median of road points within 25 m)."""
    r = np.hypot(pts[:, 0], pts[:, 1])
    g = pts[(cls == ROAD) & (r < 2500.0), 2]
    return float(np.median(g)) if len(g) > 20 else -180.0


def local_ground(pts, cls, ids, centre, radius=1000.0):
    """Road height around an object (the track rises and falls): median of road points within `radius`
    (top-down). None if the road there isn't seen."""
    road = ids[cls[ids] == ROAD]
    p = pts[road]
    near = (np.abs(p[:, 0] - centre[0]) < radius) & (np.abs(p[:, 1] - centre[1]) < radius)
    return float(np.median(p[near, 2])) if near.sum() >= 5 else None


def make_objects(pts, cls, ids, klass, ground, check=True, min_points=3):
    """Objects of one class from the visible points `ids` (indices into pts) labelled `cls`.
    Each: dict(points=set of indices, centroid, nearest, size, kept)."""
    sel = ids[cls[ids] == klass]
    labels = cluster(pts[sel, :2])
    objs = []
    for k in np.unique(labels):
        mem = sel[labels == k]
        p = pts[mem]
        ext = p.max(0) - p.min(0)
        length, width = max(ext[0], ext[1]), min(ext[0], ext[1])
        g = local_ground(pts, cls, ids, p.mean(0)) if check else None
        on_ground = p[:, 2].min() - (g if g is not None else ground) < 100.0 or g is None
        nearest = float(np.hypot(p[:, 0], p[:, 1]).min())
        if klass == CAR:
            # Fewer LiDAR points land on an object the further away it is (~1/range^2): a real car has at least
            # ~40 points at 10 m (10 at 20 m, 2.5 at 40 m). Wall and road fragments the camera calls "car" are
            # sparser than that, and shorter than any real car (>= 80 cm seen from any side).
            density = len(mem) * (nearest / 1000.0) ** 2
            shape_ok = (len(mem) >= min_points and 80.0 <= length <= 700.0 and width <= 350.0 and ext[2] <= 250.0
                        and on_ground and density >= 40.0)
        else:
            shape_ok = len(mem) >= 3 and length <= 150.0 and ext[2] <= 150.0 and on_ground
        objs.append({"points": set(mem.tolist()), "centroid": p.mean(0), "nearest": float(np.hypot(p[:, 0], p[:, 1]).min()),
                     "size": ext, "kept": bool(shape_ok) or not check})
    return [o for o in objs if o["kept"]], [o for o in objs if not o["kept"]]


def true_objects(pts, gt_cls, obj, ids, ground):
    """Ground truth as the LiDAR sees it: cars by their id, obstacles grouped like the detections."""
    cars = []
    sel = ids[gt_cls[ids] == CAR]
    for cid in np.unique(obj[sel]):
        mem = sel[obj[sel] == cid]
        if len(mem) >= 5:
            p = pts[mem]
            cars.append({"points": set(mem.tolist()), "centroid": p.mean(0), "nearest": float(np.hypot(p[:, 0], p[:, 1]).min()),
                         "id": int(cid)})
    obst, _ = make_objects(pts, gt_cls, ids, OBST, ground, check=False)
    obst = [o for o in obst if len(o["points"]) >= 3]
    return {CAR: cars, OBST: obst}


# ---------------------------------------------------------------- 4. scoring

def match(dets, truths):
    """Greedy by shared points; a detection matches a true object if they share >= 30% of the detection's points."""
    pairs = []
    for i, d in enumerate(dets):
        for j, t in enumerate(truths):
            s = len(d["points"] & t["points"])
            if s >= 0.3 * len(d["points"]):
                pairs.append((s, i, j))
    used_d, used_t, out = set(), set(), []
    for s, i, j in sorted(pairs, reverse=True):
        if i not in used_d and j not in used_t:
            used_d.add(i), used_t.add(j)
            out.append((i, j))
    return out


def bin_of(r):
    for b, (lo, hi) in enumerate(RANGES):
        if lo <= r < hi:
            return b
    return None


class Score:
    def __init__(self):
        self.s = defaultdict(lambda: defaultdict(float))

    def add(self, klass, dets, truths):
        m = match(dets, truths)
        md = {i for i, _ in m}
        mt = {j for _, j in m}
        for j, t in enumerate(truths):
            b = bin_of(t["nearest"])
            if b is not None:
                self.s[(klass, b)]["true"] += 1
                self.s[(klass, b)]["found"] += j in mt
        for i, d in enumerate(dets):
            b = bin_of(d["nearest"])
            if b is not None:
                self.s[(klass, b)]["det"] += 1
                self.s[(klass, b)]["fp"] += i not in md
        for i, j in m:
            b = bin_of(truths[j]["nearest"])
            if b is not None:
                e = self.s[(klass, b)]
                e["pos_err"] += float(np.hypot(*(dets[i]["centroid"][:2] - truths[j]["centroid"][:2])))
                e["dist_err"] += abs(dets[i]["nearest"] - truths[j]["nearest"])
                e["n_err"] += 1

    def table(self):
        rows = {}
        for (klass, b), e in sorted(self.s.items()):
            lo, hi = RANGES[b]
            rows[f"{'car' if klass == CAR else 'obstacle'} {lo // 100}-{hi // 100} m"] = {
                "true": int(e["true"]), "detections": int(e["det"]),
                "found %": 100 * e["found"] / max(e["true"], 1), "false %": 100 * e["fp"] / max(e["det"], 1),
                "position error m": e["pos_err"] / max(e["n_err"], 1) / 100, "distance error m": e["dist_err"] / max(e["n_err"], 1) / 100}
        return rows


def print_table(title, rows):
    print(f"\n{title}")
    print(f"  {'':<18}{'true':>6}{'found %':>9}{'dets':>6}{'false %':>9}{'pos err m':>11}{'dist err m':>12}")
    for k, r in rows.items():
        print(f"  {k:<18}{r['true']:>6}{r['found %']:>9.1f}{r['detections']:>6}{r['false %']:>9.1f}"
              f"{r['position error m']:>11.2f}{r['distance error m']:>12.2f}")


# ---------------------------------------------------------------- pictures

def picture(path, pts, ids, pred, dets, rejected, truths, scale=0.12, size=(700, 700)):
    """Top-down view (forward = up, 1 px = 1/scale cm): points by predicted class, true objects as green
    circles, kept objects as white boxes, rejected ones (failed the shape check) as grey boxes."""
    img = Image.new("RGB", size, (20, 20, 24))
    dr = ImageDraw.Draw(img)
    W, H = size
    to = lambda x, y: (W / 2 + y * scale, H - 20 - x * scale)
    col = {0: (90, 90, 90), ROAD: (120, 60, 160), CAR: (255, 60, 60), OBST: (255, 210, 0)}
    for i in ids:
        x, y = to(pts[i, 0], pts[i, 1])
        dr.point((x, y), fill=col.get(int(pred[i]), (90, 90, 90)))
    for t in truths:
        x, y = to(*t["centroid"][:2])
        dr.ellipse((x - 7, y - 7, x + 7, y + 7), outline=(0, 255, 120), width=2)
    for objs, c in ((rejected, (110, 110, 110)), (dets, (255, 255, 255))):
        for o in objs:
            p = pts[list(o["points"])]
            (x0, y1), (x1, y0) = to(p[:, 0].min(), p[:, 1].min()), to(p[:, 0].max(), p[:, 1].max())
            dr.rectangle((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), outline=c, width=2)
    dr.text((8, 8), "top-down, forward = up | green = true object | white = detected | grey = rejected by shape check", fill=(220, 220, 220))
    img.save(path)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", default="seg2_ts1", help="segmentation network (ml/checkpoints)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--pictures", type=int, default=8)
    ap.add_argument("--save-pred", action="store_true",
                    help="also save the network's class for every visible LiDAR point (pred_cache.npz), so fusion can be tuned without the network")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(HERE, "checkpoints", args.name, "best.pt"), map_location=device, weights_only=False)
    net = SegNet(4, tuple(ck["channels"]), arch=ck.get("arch", "half")).to(device).eval()
    net.load_state_dict(ck["model"])
    kind = ck["input"]
    ego = ego_mask(args.data)

    frames = [f for f in frames_of(args.data, args.split) if f.has_lidar()]
    if args.max_frames:
        frames = frames[::max(1, len(frames) // args.max_frames)][:args.max_frames]
    out = os.path.join(HERE, "results", "fusion", args.name)
    os.makedirs(out, exist_ok=True)
    pick = set(np.linspace(0, len(frames) - 1, args.pictures).astype(int).tolist()) if args.pictures else set()
    print(f"{args.name} ({kind}) on {len(frames)} {args.split} frames, device {device}")

    perception, no_check, oracle = Score(), Score(), Score()
    cache = {}
    for n, fr in enumerate(frames):
        pts, gt_cls, obj = fr.lidar()
        ids, ui, vi = visible_points(fr, pts, ego)
        img = torch.from_numpy(np.array(load_image(fr, kind))).permute(2, 0, 1)[None].float().to(device) / 255.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            seg = net(img).argmax(1)[0].cpu().numpy()
        pred = np.zeros(len(pts), int)
        pred[ids] = seg[vi, ui]
        if args.save_pred:
            cache[f"{n:04d}"] = np.stack([ids, pred[ids]]).astype(np.int32)
            cache[f"{n:04d}_base"] = np.array(os.path.relpath(fr.base, args.data))

        ground = ground_height(pts[ids], pred[ids])
        truths = true_objects(pts, gt_cls, obj, ids, ground)
        dets = {}
        for k in (CAR, OBST):
            kept, rejected = make_objects(pts, pred, ids, k, ground)
            perception.add(k, kept, truths[k])
            no_check.add(k, kept + rejected, truths[k])
            oracle.add(k, make_objects(pts, gt_cls, ids, k, ground)[0], truths[k])
            dets[k] = (kept, rejected)
        if n in pick:
            picture(os.path.join(out, f"{n:04d}.png"), pts, ids, pred, dets[CAR][0] + dets[OBST][0], dets[CAR][1] + dets[OBST][1],
                    truths[CAR] + truths[OBST])
        if (n + 1) % 100 == 0:
            print(f"  {n + 1}/{len(frames)}")

    res = {"perception": perception.table(), "perception, no shape check": no_check.table(), "oracle (true labels)": oracle.table()}
    for title, rows in res.items():
        print_table(title, rows)
    if args.save_pred:
        np.savez_compressed(os.path.join(out, "pred_cache.npz"), **cache)
        print(f"saved the predicted LiDAR point classes -> {os.path.join(out, 'pred_cache.npz')}")
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
