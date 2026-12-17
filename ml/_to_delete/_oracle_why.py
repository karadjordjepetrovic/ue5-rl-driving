import sys, types, numpy as np
from collections import Counter
# stub torch so fusion's helpers import without it (only numpy parts are used here)
t = types.ModuleType("torch"); t.__path__ = []; t.nn = types.ModuleType("torch.nn"); t.nn.Module = object; u = types.ModuleType("torch.utils"); u.__path__ = []; ud = types.ModuleType("torch.utils.data"); ud.Dataset = object; ud.DataLoader = None
t.nn.functional = types.ModuleType("F"); sys.modules.update({"torch.utils": u, "torch.utils.data": ud, "torch": t, "torch.nn": t.nn, "torch.nn.functional": t.nn.functional})
from PIL import Image
import drivedata as dd
sys.modules["seg_model"] = types.ModuleType("seg_model"); sys.modules["seg_model"].SegNet = None
mm = types.ModuleType("model"); mm.upsample_jittered = None; mm.UNet = None; sys.modules["model"] = mm
import seg_data, fusion as F
root = "../Saved/Datasets/drive_20261216_142049"
ego = np.asarray(Image.open(root + "/ego_mask.png")) > 127
frames = [f for s in dd.list_sequences(root, "test") for f in s.frames][::3]
why = Counter(); tot = Counter(); merged = 0
for fr in frames:
    pts, cls, obj = fr.lidar()
    ids, ui, vi = F.visible_points(fr, pts, ego)
    g = F.ground_height(pts[ids], cls[ids])
    truths = F.true_objects(pts, cls, obj, ids, g)[F.CAR]
    sel = ids[cls[ids] == F.CAR]; lab = F.cluster(pts[sel, :2])
    for k in np.unique(lab):
        mem = sel[lab == k]; p = pts[mem]; ext = p.max(0) - p.min(0)
        L, Wd = max(ext[0], ext[1]), min(ext[0], ext[1]); r = np.hypot(p[:,0], p[:,1]).min()
        b = "0-20" if r < 2000 else "20-40" if r < 4000 else "40-80"
        n_ids = len(np.unique(obj[mem])); tot[b] += 1
        reasons = []
        if len(mem) < 5: reasons.append("few pts")
        if L > 700 or Wd > 350: reasons.append("too long/wide" + (" (merged cars)" if n_ids > 1 else ""))
        if ext[2] > 250: reasons.append("too tall")
        if p[:, 2].min() - g >= 100: reasons.append("not on ground")
        for x in reasons: why[(b, x)] += 1
for k in sorted(why): print(k, why[k], "of", tot[k[0]])
