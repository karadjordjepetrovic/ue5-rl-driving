exec(open("_tune.py").read().split("def run(")[0])
from collections import defaultdict
F_ = defaultdict(list)
for pts, gt, obj, ids, pred, g, tr in frames_data:
    dets = F.make_objects(pts, pred, ids, F.CAR, g)[0]
    m = dict(F.match(dets, tr))
    for i, o in enumerate(dets):
        mem = np.array(sorted(o["points"])); q = pts[mem]
        r = o["nearest"]
        lg = F.local_ground(pts, pred, ids, q.mean(0)); lg = g if lg is None else lg
        c = q.mean(0); near = ids[(np.abs(pts[ids,0]-c[0]) < 150) & (np.abs(pts[ids,1]-c[1]) < 150)]
        others = np.setdiff1d(near, mem); bg = np.mean(pred[others] == 0) if len(others) else 0
        kind = "true" if i in m else "fake"
        F_[kind].append((len(mem) * (r / 1000.0) ** 2, (q[:,2].max()-lg)/100, bg, max(np.ptp(q[:,0]),np.ptp(q[:,1]))/100, r/100))
for k in ("true","fake"):
    a = np.array(F_[k])
    for j, n in enumerate(["pts x (r/10m)^2", "top m", "bg frac", "length m"]):
        print(k, n.ljust(16), " ".join(f"{np.percentile(a[:,j], p):7.2f}" for p in (5, 10, 25, 50, 75, 90)))
np.save("_df.npy", {k: np.array(v) for k, v in F_.items()}, allow_pickle=True)
