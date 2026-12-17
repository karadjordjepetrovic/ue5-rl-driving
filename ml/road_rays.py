"""Phase 6C: road-edge rays (free space ahead) from the camera's road pixels and the LiDAR's ground height.

Per frame:
  1. Ground: a plane z = a + b*x + c*y fitted to the LiDAR points labelled road (world space) -- follows slopes.
  2. Every camera pixel (subsampled) is followed from the camera until it meets that plane, giving a
     top-down map (LiDAR frame: x forward, y right) of cells seen as ROAD and cells seen as NOT ROAD.
     Pixels of the own bonnet are skipped; pixels above the horizon never meet the ground.
  3. A fan of rays from the car (every 5 deg across the camera's view) runs over the map: a ray ends at the
     first stretch of seen-but-not-road ground (> 1 m; a car or wall in the way projects to a long stretch
     behind it, so the ray stops there too), or at 60 m. Cells nobody saw (under the bonnet, hidden
     behind a car) don't end a ray.
The result is what the agent would get: "how far the road reaches in each direction ahead".

Scored against the same rays computed from the TRUE class masks (default --truth mask): the agents can be
trained on those, and live they get the camera's, so the difference is exactly what the camera costs.
--truth depth instead places the true road pixels in 3D with the engine's depth image (checks the
flat-ground projection itself; note it treats a car or wall as a thin surface, so rays run past them).

    python ml/road_rays.py --data $data --labels net --name seg2_ts1   # camera network (GPU)
    python ml/road_rays.py --data $data --labels gt                     # true masks: best case
"""
import argparse
import json
import math
import os

import numpy as np

import drivedata as dd
import fusion as F

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = 25.0                  # cm, top-down map
X_MAX, Y_MAX = 6000.0, 4000.0
MAX_RANGE = 6000.0
MIN_RANGE = 400.0            # rays start here: closer ground is under/next to the own bonnet and mostly unseen
ANGLES = np.arange(-40.0, 40.1, 5.0)  # deg, + = right (the camera sees +-45)


def ground_plane(fr, pts, cls, ids):
    """Least-squares plane through the road points (world), or None."""
    road = ids[cls[ids] == F.ROAD]
    if len(road) < 30:
        return None
    L = fr.meta["lidar"]
    w = pts[road] @ dd.quat_to_mat(L["rotation_quat_xyzw"]).T + np.array(L["location_cm"], float)
    r = np.hypot(pts[road, 0], pts[road, 1])
    w = w[r < 4000.0]
    if len(w) < 30:
        return None
    A = np.c_[np.ones(len(w)), w[:, 0], w[:, 1]]
    coef, *_ = np.linalg.lstsq(A, w[:, 2], rcond=None)
    return coef


def bev_map(fr, mask, ego, plane, step=1):
    """Top-down map from a class mask: 1 = road seen, 2 = something else seen, 0 = not seen."""
    W, H = fr.target_size
    f = float(fr.meta["camera"]["focal_px_target"])
    v, u = np.mgrid[0:H:step, 0:W:step]
    keep = ~ego[v, u]
    u, v, k = u[keep] + 0.5, v[keep] + 0.5, mask[v[keep], u[keep]]
    d_cam = np.stack([np.ones_like(u), (u - W / 2) / f, -(v - H / 2) / f], 1)
    d = d_cam @ fr.R.T                                   # world directions
    a, b, c = plane
    # camera T + t*d on z = a + b*x + c*y
    denom = d[:, 2] - b * d[:, 0] - c * d[:, 1]
    t = (a + b * fr.T[0] + c * fr.T[1] - fr.T[2]) / np.where(np.abs(denom) < 1e-6, -1e-6, denom)
    ok = t > 0
    world = fr.T + t[ok, None] * d[ok]
    L = fr.meta["lidar"]
    p = (world - np.array(L["location_cm"], float)) @ dd.quat_to_mat(L["rotation_quat_xyzw"])  # LiDAR frame
    return grid_from_points(p, k[ok])


def grid_from_points(p, k):
    nx, ny = int(X_MAX / CELL), int(2 * Y_MAX / CELL)
    ix, iy = (p[:, 0] / CELL).astype(int), ((p[:, 1] + Y_MAX) / CELL).astype(int)
    inb = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    grid = np.zeros((nx, ny), np.uint8)
    grid[ix[inb & (k != F.ROAD)], iy[inb & (k != F.ROAD)]] = 2
    grid[ix[inb & (k == F.ROAD)], iy[inb & (k == F.ROAD)]] = 1
    return grid


def true_map(fr, ego):
    """Top-down map of the true road with exact 3D positions from the depth image (input resolution)."""
    w, h = fr.input_size
    f = fr.focal_input
    d = fr.depth()
    seg = np.array(fr.seg())[::2, ::2][:h, :w]           # target -> input grid (both unjittered)
    e = ego[::2, ::2][:h, :w]
    v, u = np.mgrid[0:h, 0:w]
    keep = ~e & (d < dd.SKY_DEPTH_CM)
    u, v, dk, k = u[keep] + 0.5, v[keep] + 0.5, d[keep], seg[keep]
    cam = np.stack([dk, (u - w / 2) * dk / f, -(v - h / 2) * dk / f], 1)
    L = fr.meta["lidar"]
    p = ((cam @ fr.R.T + fr.T) - np.array(L["location_cm"], float)) @ dd.quat_to_mat(L["rotation_quat_xyzw"])
    return grid_from_points(p, k)


def cast(grid, gap=4):
    """Distance along each ray to the first of `gap` seen-not-road cells with no road between them (cm)."""
    out = []
    nx, ny = grid.shape
    for ang in np.radians(ANGLES):
        dx, dy = math.cos(ang), math.sin(ang)
        run, dist, first_x = 0, MAX_RANGE, MIN_RANGE
        for s in np.arange(MIN_RANGE, MAX_RANGE, CELL):
            ix, iy = int(s * dx / CELL), int((s * dy + Y_MAX) / CELL)
            if not (0 <= ix < nx and 0 <= iy < ny):
                dist = s
                break
            # Far away the projected pixels form sparse stripes with unseen gaps: unseen cells neither count
            # nor break the run, only road resets it.
            if grid[ix, iy] == 2:
                run += 1
            elif grid[ix, iy] == 1:
                run = 0
            if run >= gap:
                dist = first_x
                break
            if grid[ix, iy] == 2 and run == 1:
                first_x = s
        out.append(dist)
    return np.array(out)


def true_rays(fr):
    """Rays on the true road: inside +- half width of the track centre line (labels), up to 60 m."""
    c = np.array(fr.meta["lane"]["centre_points_cam_cm"], float)
    L = fr.meta["lidar"]
    centre = ((c @ fr.R.T + fr.T) - np.array(L["location_cm"], float)) @ dd.quat_to_mat(L["rotation_quat_xyzw"])
    centre = centre[:, :2]
    half = float(fr.meta["lane"]["half_width_cm"])
    a, b = centre[:-1], centre[1:]
    ab = b - a
    out = []
    for ang in np.radians(ANGLES):
        s = np.arange(0.0, MAX_RANGE, CELL)
        q = np.stack([s * math.cos(ang), s * math.sin(ang)], 1)
        t = np.clip(((q[:, None] - a[None]) * ab[None]).sum(-1) / (ab ** 2).sum(-1)[None], 0, 1)
        dist = np.linalg.norm(q[:, None] - (a[None] + t[..., None] * ab[None]), axis=-1).min(1)
        off = np.nonzero(dist > half)[0]
        out.append(s[off[0]] if len(off) else MAX_RANGE)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--labels", default="net", help="net (camera network) | gt (true masks)")
    ap.add_argument("--name", default="seg2_ts1")
    ap.add_argument("--truth", default="mask", help="mask (same method on the true masks) | depth (true masks placed with depth)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--pictures", type=int, default=6)
    args = ap.parse_args()
    from PIL import Image
    from seg_data import ego_mask, frames_of, load_image
    ego = ego_mask(args.data)
    frames = [f for f in frames_of(args.data, "test") if f.has_lidar()]
    if args.max_frames:
        frames = frames[::max(1, len(frames) // args.max_frames)][:args.max_frames]
    net = None
    if args.labels == "net":
        import torch
        from seg_model import SegNet
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(os.path.join(HERE, "checkpoints", args.name, "best.pt"), map_location=device, weights_only=False)
        net = SegNet(4, tuple(ck["channels"]), arch=ck.get("arch", "half")).to(device).eval()
        net.load_state_dict(ck["model"])
    tag = args.name if args.labels == "net" else "true_masks"
    out_dir = os.path.join(HERE, "results", "road_rays", tag)
    os.makedirs(out_dir, exist_ok=True)
    pick = set(np.linspace(0, len(frames) - 1, args.pictures).astype(int).tolist()) if args.pictures else set()

    errs, est_all, tru_all = [], [], []
    for n, fr in enumerate(frames):
        if net is not None:
            import torch
            img = torch.from_numpy(np.array(load_image(fr, ck["input"]))).permute(2, 0, 1)[None].float().to(device) / 255.0
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                mask = net(img).argmax(1)[0].cpu().numpy()
        else:
            mask = np.array(fr.seg())
        pts, gt, _ = fr.lidar()
        ids, ui, vi = F.visible_points(fr, pts, ego)
        cls = np.zeros(len(pts), int)
        cls[ids] = mask[vi, ui]
        plane = ground_plane(fr, pts, cls, ids)
        if plane is None:
            continue
        grid = bev_map(fr, mask, ego, plane)
        if args.truth == "depth":
            true_grid = true_map(fr, ego)
        else:
            gmask = np.array(fr.seg())
            gcls = np.zeros(len(pts), int)
            gcls[ids] = gmask[vi, ui]
            gplane = ground_plane(fr, pts, gcls, ids)
            true_grid = bev_map(fr, gmask, ego, gplane if gplane is not None else plane)
        est, tru = cast(grid), cast(true_grid)
        errs.append(np.abs(est - tru))
        est_all.append(est), tru_all.append(tru)
        if n in pick:
            from PIL import ImageDraw
            img = np.zeros(grid.shape + (3,), np.uint8)
            img[grid == 1] = (150, 70, 200)
            img[grid == 2] = (80, 80, 80)
            pic = Image.fromarray(img[::-1]).resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.NEAREST)  # forward = up
            dr = ImageDraw.Draw(pic)
            ox, oy = Y_MAX / CELL * 2, grid.shape[0] * 2
            for ang, e, t in zip(np.radians(ANGLES), est, tru):
                for r, col, wdt in ((t, (0, 255, 120), 3), (e, (255, 255, 255), 1)):
                    dr.line((ox, oy, ox + r * math.sin(ang) / CELL * 2, oy - r * math.cos(ang) / CELL * 2), fill=col, width=wdt)
            dr.text((6, 6), "top-down, forward = up | purple road, grey not road | green = true rays, white = estimate", fill=(230, 230, 230))
            pic.save(os.path.join(out_dir, f"{n:04d}.png"))
        if (n + 1) % 100 == 0:
            print(f"  {n + 1}/{len(frames)}")
    e, est_all, tru_all = np.array(errs) / 100.0, np.array(est_all) / 100.0, np.array(tru_all) / 100.0
    print(f"\n{tag}: {len(e)} test frames, rays every 5 deg from {ANGLES[0]:.0f} to {ANGLES[-1]:.0f} deg, capped at {MAX_RANGE / 100:.0f} m")
    print(f"  {'angle':>6}{'true m (median)':>17}{'error m (median)':>18}{'error m (90%)':>15}")
    for i, ang in enumerate(ANGLES):
        print(f"  {ang:>6.0f}{np.median(tru_all[:, i]):>17.1f}{np.median(e[:, i]):>18.1f}{np.percentile(e[:, i], 90):>15.1f}")
    print(f"  all rays: median error {np.median(e):.1f} m, 90% below {np.percentile(e, 90):.1f} m")
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"angles_deg": ANGLES.tolist(), "median_err_m": np.median(e, 0).tolist(), "p90_err_m": np.percentile(e, 90, 0).tolist(),
                   "median_true_m": np.median(tru_all, 0).tolist(), "frames": len(e)}, f, indent=2)
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
