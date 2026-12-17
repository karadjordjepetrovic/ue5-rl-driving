"""Phase 6C: tracking fused objects over time.

Each frame's detections (ml/fusion.py) are followed in WORLD coordinates (the LiDAR pose comes from the
car's own odometry), so our own motion doesn't look like the objects moving:
  - predict every track with its velocity, match detections to the nearest prediction (gated),
  - update position and velocity with an alpha-beta filter,
  - a track is CONFIRMED after 2 hits; one missed frame is bridged with the prediction ("coasting"),
    after 3 misses in a row it is dropped. Unconfirmed one-frame flickers never reach the output.

Scored per frame against the true objects as the LiDAR sees them (as in fusion.py), but matched by distance
(within 2 m) so coasting tracks count too; raw per-frame detections are scored the same way for comparison.
Car velocity is checked against the true velocity of each car.

Needs the predicted LiDAR point classes saved by:  python ml/fusion.py --data $data --name seg2_ts1 --save-pred
    python ml/tracking.py --data $data --name seg2_ts1
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

import drivedata as dd
import fusion as F

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 1.0 / 30.0


def to_world(fr, xyz):
    L = fr.meta["lidar"]
    return np.asarray(xyz, float) @ dd.quat_to_mat(L["rotation_quat_xyzw"]).T + np.array(L["location_cm"], float)


class Track:
    _next = 0

    def __init__(self, klass, pos, det):
        self.id = Track._next
        Track._next += 1
        self.klass, self.pos, self.vel = klass, pos[:2].copy(), np.zeros(2)
        self.hits, self.misses, self.age = 1, 0, 1
        self.det = det

    @property
    def confirmed(self):
        return self.hits >= 2


class Tracker:
    def __init__(self, gate_cm=250.0, alpha=0.6, beta=0.3, max_misses=3):
        self.tracks, self.gate, self.a, self.b, self.max_misses = [], gate_cm, alpha, beta, max_misses

    def step(self, dets):
        """dets: list of (klass, world xyz, det dict). Returns the confirmed tracks after the update."""
        for t in self.tracks:
            t.pred = t.pos + t.vel * DT
        pairs = sorted((float(np.hypot(*(t.pred - d[1][:2]))), ti, di)
                       for ti, t in enumerate(self.tracks) for di, d in enumerate(dets) if t.klass == d[0])
        used_t, used_d = set(), set()
        for dist, ti, di in pairs:
            t = self.tracks[ti]
            # a new track has no velocity yet: allow it to have moved like a fast car (40 m/s) since it was seen
            gate = self.gate + (4000.0 * DT if t.hits < 2 else 0.5 * np.hypot(*t.vel) * DT)
            if dist > gate or ti in used_t or di in used_d:
                continue
            used_t.add(ti), used_d.add(di)
            t, z = self.tracks[ti], dets[di][1][:2]
            r = z - t.pred
            t.pos = t.pred + self.a * r
            if t.hits < 2:  # first match: velocity straight from the two positions
                t.vel, t.pos = r / DT, z.copy()
            else:
                t.vel = t.vel + self.b * r / DT
            t.hits += 1
            t.misses = 0
            t.det = dets[di][2]
        for ti, t in enumerate(self.tracks):
            t.age += 1
            if ti not in used_t:
                t.pos, t.misses, t.det = t.pred, t.misses + 1, None
        self.tracks = [t for t in self.tracks if t.misses < self.max_misses and (t.confirmed or t.misses == 0)]
        for di, d in enumerate(dets):
            if di not in used_d:
                self.tracks.append(Track(d[0], d[1], d[2]))
        return [t for t in self.tracks if t.confirmed and t.misses <= 1]


def match_by_distance(outs, truths, gate=200.0):
    pairs = sorted((float(np.hypot(*(o[:2] - t[:2]))), i, j) for i, o in enumerate(outs) for j, t in enumerate(truths))
    used_i, used_j, m = set(), set(), []
    for d, i, j in pairs:
        if d <= gate and i not in used_i and j not in used_j:
            used_i.add(i), used_j.add(j)
            m.append((i, j))
    return m


class DistScore:
    def __init__(self):
        self.s = defaultdict(lambda: defaultdict(float))

    def add(self, klass, outs, out_ranges, truths, truth_ranges):
        m = match_by_distance(outs, truths)
        mt, mo = {j for _, j in m}, {i for i, _ in m}
        for j, r in enumerate(truth_ranges):
            b = F.bin_of(r)
            if b is not None:
                self.s[(klass, b)]["true"] += 1
                self.s[(klass, b)]["found"] += j in mt
        for i, r in enumerate(out_ranges):
            b = F.bin_of(r)
            if b is not None:
                self.s[(klass, b)]["out"] += 1
                self.s[(klass, b)]["fp"] += i not in mo
        return m

    def table(self):
        return {f"{'car' if k == F.CAR else 'obstacle'} {F.RANGES[b][0] // 100}-{F.RANGES[b][1] // 100} m":
                {"true": int(e["true"]), "found %": 100 * e["found"] / max(e["true"], 1),
                 "outputs": int(e["out"]), "false %": 100 * e["fp"] / max(e["out"], 1)}
                for (k, b), e in sorted(self.s.items())}


def print_table(title, rows):
    print(f"\n{title}")
    print(f"  {'':<18}{'true':>6}{'found %':>9}{'outputs':>9}{'false %':>9}")
    for k, r in rows.items():
        print(f"  {k:<18}{r['true']:>6}{r['found %']:>9.1f}{r['outputs']:>9}{r['false %']:>9.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", default="seg2_ts1")
    ap.add_argument("--warmup", type=int, default=2, help="frames at the start of each sequence that are not scored (no history yet)")
    args = ap.parse_args()

    from PIL import Image
    ego = np.asarray(Image.open(os.path.join(args.data, "ego_mask.png"))) > 127
    cache = np.load(os.path.join(HERE, "results", "fusion", args.name, "pred_cache.npz"))
    keys = sorted(k for k in cache.files if not k.endswith("_base"))

    raw, tracked = DistScore(), DistScore()
    vel_err, tracker, prev_seq = [], None, None
    for k in keys:
        base = os.path.join(args.data, str(cache[k + "_base"]).replace("\\", "/"))
        fr = dd.Frame(base)
        seq = os.path.dirname(base)
        if seq != prev_seq:
            tracker, t_in_seq, prev_seq = Tracker(), 0, seq
        pts, gt, obj = fr.lidar()
        ids, p = cache[k][0].astype(int), cache[k][1].astype(int)
        pred = np.zeros(len(pts), int)
        pred[ids] = p
        g = F.ground_height(pts[ids], pred[ids])
        truths = F.true_objects(pts, gt, obj, ids, g)

        dets = []
        for klass in (F.CAR, F.OBST):
            for o in F.make_objects(pts, pred, ids, klass, g)[0]:
                dets.append((klass, to_world(fr, o["centroid"]), o))
        confirmed = tracker.step(dets)
        lidar_pos = np.array(fr.meta["lidar"]["location_cm"], float)

        if t_in_seq >= args.warmup:
            cars_meta = fr.cars
            for klass in (F.CAR, F.OBST):
                tr = truths[klass]
                tw = [to_world(fr, t["centroid"]) for t in tr]
                tr_r = [t["nearest"] for t in tr]
                d = [x for x in dets if x[0] == klass]
                raw.add(klass, [x[1] for x in d], [x[2]["nearest"] for x in d], tw, tr_r)
                ts = [t for t in confirmed if t.klass == klass]
                ts_r = [float(np.hypot(*(t.pos - lidar_pos[:2]))) for t in ts]  # range of the track's centroid
                m = tracked.add(klass, [t.pos for t in ts], ts_r, tw, tr_r)
                if klass == F.CAR:
                    for i, j in m:
                        if ts[i].age >= 4 and tr[j].get("id") in cars_meta:
                            v_true = np.array(cars_meta[tr[j]["id"]]["velocity_world_cms"][:2], float)
                            vel_err.append(float(np.hypot(*(ts[i].vel - v_true))) / 100.0)
        t_in_seq += 1

    res = {"per-frame detections": raw.table(), "tracked (confirmed tracks)": tracked.table()}
    for title, rows in res.items():
        print_table(title, rows)
    if vel_err:
        e = np.array(vel_err)
        res["car velocity error m/s"] = {"median": float(np.median(e)), "p90": float(np.percentile(e, 90)), "n": len(e)}
        print(f"\ncar velocity error (tracks >= 4 frames old): median {np.median(e):.2f} m/s, 90% below {np.percentile(e, 90):.2f} m/s ({len(e)} matches)")
    out = os.path.join(HERE, "results", "fusion", args.name)
    with open(os.path.join(out, "tracking.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved {os.path.join(out, 'tracking.json')}")


if __name__ == "__main__":
    main()
