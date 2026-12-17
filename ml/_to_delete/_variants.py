exec(open("_oracle_score.py").read().split("sc = F.Score()")[0])
import functools
orig_cluster = F.cluster
data = []
for fr in frames[::2]:
    pts, cls, obj = fr.lidar(); ids, ui, vi = F.visible_points(fr, pts, ego)
    data.append((pts, cls, obj, ids, F.ground_height(pts[ids], cls[ids])))
def run(name, cell, near):
    F.cluster = functools.partial(orig_cluster, cell=cell, near=near)
    sc = F.Score()
    for pts, cls, obj, ids, g in data:
        tr = F.true_objects(pts, cls, obj, ids, g)
        sc.add(F.CAR, F.make_objects(pts, cls, ids, F.CAR, g)[0], tr[F.CAR])
    t = sc.table(); print(f"{name:28s}", "  ".join(f"{k.split()[1]}: found {v['found %']:.0f}% false {v['false %']:.0f}%" for k, v in t.items() if k.startswith("car")))
run("50cm, no scaling", 50, 1e9)
run("50cm, scale beyond 30m", 50, 3000)
run("40cm, scale beyond 30m", 40, 3000)
run("35cm, scale beyond 20m", 35, 2000)
run("50cm, scale beyond 15m", 50, 1500)
