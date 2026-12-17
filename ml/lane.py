"""Phase 6C: lane estimate from LiDAR points labelled "road" by the camera.

Road edges per 2 m slice ahead (8-40 m): the outermost road points left and right, used only where the edge
is inside the camera's view (otherwise the road just runs out of the picture). The middle of the two edges
is fitted with y = c0 + c1*x + c2*x^2 (LiDAR frame, x forward, y right), giving what the old lane sensor
gave the agents:
  offset  = c0 (how far the road centre is to the right of us, m)
  heading = atan(c1) (angle between the car and the road, deg)
  curve   = 2*c2 (curvature ahead, 1/m)
Scored against the true lane centre (the track spline, dataset labels) fitted the same way. Runs on the
predicted point classes (camera) and on the true ones (oracle).

    python ml/lane.py --data $data --name seg2_ts1      (needs fusion.py --save-pred first)
"""
import argparse
import json
import math
import os

import numpy as np

import drivedata as dd
import fusion as F

HERE = os.path.dirname(os.path.abspath(__file__))
X0, X1, STEP = 800.0, 4000.0, 200.0


def world_to_lidar(fr, world):
    L = fr.meta["lidar"]
    return (np.asarray(world, float) - np.array(L["location_cm"], float)) @ dd.quat_to_mat(L["rotation_quat_xyzw"])


def true_lane(fr):
    """Track centre points (camera space in the labels) -> LiDAR frame."""
    c = np.array(fr.meta["lane"]["centre_points_cam_cm"], float)
    return world_to_lidar(fr, c @ fr.R.T + fr.T)


def fit(x, y, w=None):
    if len(x) < 4:
        return None
    return np.polynomial.polynomial.polyfit(x / 1000.0, y / 1000.0, 2, w=w)  # in units of 10 m, for conditioning


def estimate(pts, cls, ids, half_fov_deg):
    road = pts[ids[cls[ids] == F.ROAD]]
    xs, mids = [], []
    lim = math.radians(half_fov_deg - 3.0)
    for x in np.arange(X0, X1, STEP):
        s = road[(road[:, 0] >= x) & (road[:, 0] < x + STEP)]
        if len(s) < 6:
            continue
        lo, hi = np.percentile(s[:, 1], 1), np.percentile(s[:, 1], 99)
        xc = x + STEP / 2
        if abs(math.atan2(lo, xc)) < lim and abs(math.atan2(hi, xc)) < lim:  # both edges seen, not cut by the image border
            xs.append(xc)
            mids.append((lo + hi) / 2)
    return fit(np.array(xs), np.array(mids)), len(xs)


def describe(c):
    """offset (m), heading (deg), curvature (1/km) at x = 0 from a fit in 10 m units."""
    return c[0] * 10.0, math.degrees(math.atan(c[1])), 2 * c[2] / 10.0 * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", default="seg2_ts1")
    args = ap.parse_args()
    from PIL import Image
    ego = np.asarray(Image.open(os.path.join(args.data, "ego_mask.png"))) > 127
    cache = np.load(os.path.join(HERE, "results", "fusion", args.name, "pred_cache.npz"))
    keys = sorted(k for k in cache.files if not k.endswith("_base"))
    half_fov = None
    errs = {"camera": [], "oracle": []}
    found = {"camera": 0, "oracle": 0}
    for k in keys:
        fr = dd.Frame(os.path.join(args.data, str(cache[k + "_base"]).replace("\\", "/")))
        half_fov = half_fov or fr.meta["camera"]["fov_deg"] / 2 + 5.0
        pts, gt, _ = fr.lidar()
        ids, p = cache[k][0].astype(int), cache[k][1].astype(int)
        pred = np.zeros(len(pts), int)
        pred[ids] = p
        lane = true_lane(fr)
        sel = (lane[:, 0] >= X0) & (lane[:, 0] <= X1)
        truth = fit(lane[sel, 0], lane[sel, 1])
        if truth is None:
            continue
        t = describe(truth)
        for name, cls in (("camera", pred), ("oracle", gt)):
            c, n = estimate(pts, cls, ids, half_fov)
            if c is None:
                continue
            found[name] += 1
            e = describe(c)
            errs[name].append([abs(e[0] - t[0]), abs(e[1] - t[1]), abs(e[2] - t[2])])
    res = {}
    print(f"{len(keys)} test frames")
    print(f"  {'':<8}{'frames with a lane':>20}{'offset err m':>15}{'heading err deg':>17}{'curvature err 1/km':>20}   (median / 90%)")
    for name, e in errs.items():
        e = np.array(e)
        med, p90 = np.median(e, 0), np.percentile(e, 90, 0)
        res[name] = {"frames": found[name], "offset_m": [med[0], p90[0]], "heading_deg": [med[1], p90[1]], "curvature_per_km": [med[2], p90[2]]}
        print(f"  {name:<8}{100 * found[name] / len(keys):>19.0f}%{med[0]:>8.2f} / {p90[0]:<5.2f}{med[1]:>9.1f} / {p90[1]:<6.1f}{med[2]:>10.1f} / {p90[2]:<6.1f}")
    with open(os.path.join(HERE, "results", "fusion", args.name, "lane.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
