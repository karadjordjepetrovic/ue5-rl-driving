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

root = "../../Saved/Datasets/drive_20261216_142049"
ego = np.asarray(Image.open(root + "/ego_mask.png")) > 127
frames = [f for s in dd.list_sequences(root, "test") for f in s.frames][::2]
sc = F.Score()
for fr in frames:
    pts, cls, obj = fr.lidar()
    ids, ui, vi = F.visible_points(fr, pts, ego)
    g = F.ground_height(pts[ids], cls[ids])
    tr = F.true_objects(pts, cls, obj, ids, g)
    for k in (F.CAR, F.OBST):
        sc.add(k, F.make_objects(pts, cls, ids, k, g)[0], tr[k])
F.print_table(f"oracle after fixes ({len(frames)} test frames)", sc.table())
