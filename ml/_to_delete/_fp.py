exec(open("_oracle_score.py").read().split("root = ")[0])
import os
from collections import Counter, defaultdict
root = "../../Saved/Datasets/drive_20261216_142049"
cache = np.load("../results/fusion/seg2_ts1/pred_cache.npz")
keys = sorted(k for k in cache.files if not k.endswith("_base"))
kinds = Counter(); feats = defaultdict(list)
for k in keys:
    fr = dd.Frame(os.path.join(root, str(cache[k + "_base"]).replace(chr(92), "/")))
    pts, gt, obj = fr.lidar()
    ids, p = cache[k][0].astype(int), cache[k][1].astype(int)
    pred = np.zeros(len(pts), int); pred[ids] = p
    g = F.ground_height(pts[ids], pred[ids])
    truths = F.true_objects(pts, gt, obj, ids, g)[F.CAR]
    dets = F.make_objects(pts, pred, ids, F.CAR, g)[0]
    m = dict(F.match(dets, truths))
    for i, d in enumerate(dets):
        mem = np.array(sorted(d["points"])); q = pts[mem]
        lg = F.local_ground(pts, pred, ids, q.mean(0)); lg = g if lg is None else lg
        maj = Counter(gt[mem].tolist()).most_common(1)[0][0]
        if i in m: kind = "TRUE car"
        elif maj == F.CAR: kind = "car, counted twice / fragment"
        elif maj == F.OBST: kind = "cone called car"
        elif maj == F.ROAD: kind = "road points"
        else: kind = "background (walls etc.)"
        kinds[kind] += 1
        # features
        bg_near = 0
        c = q.mean(0); near = ids[(np.abs(pts[ids,0]-c[0]) < 150) & (np.abs(pts[ids,1]-c[1]) < 150)]
        others = np.setdiff1d(near, mem)
        frac_bg = np.mean(pred[others] == 0) if len(others) else 0
        feats[kind].append((len(mem), (q[:,2].max()-lg)/100, (q[:,2].min()-lg)/100, max(np.ptp(q[:,0]),np.ptp(q[:,1]))/100, frac_bg))
for k, v in kinds.most_common(): 
    a = np.array(feats[k]); print(f"{k:32s} {v:5d}  pts med {np.median(a[:,0]):5.0f}  top above ground {np.median(a[:,1]):5.2f} m  bottom {np.median(a[:,2]):5.2f}  length {np.median(a[:,3]):4.1f} m  bg-neighbours {np.median(a[:,4]):.2f}")
np.save("_feats.npy", {k: np.array(v) for k, v in feats.items()}, allow_pickle=True)
