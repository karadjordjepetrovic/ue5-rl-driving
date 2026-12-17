exec(open("_tune.py").read().split("def extra_ok")[0])
def feats(o, pts, pred, ids):
    mem = np.array(sorted(o["points"])); q = pts[mem]
    c = q.mean(0); near = ids[(np.abs(pts[ids,0]-c[0]) < 150) & (np.abs(pts[ids,1]-c[1]) < 150)]
    others = np.setdiff1d(near, mem); bg = np.mean(pred[others] == 0) if len(others) else 0
    return len(mem) * (o["nearest"] / 1000.0) ** 2, bg, max(np.ptp(q[:,0]), np.ptp(q[:,1]))
cached = []
for pts, gt, obj, ids, pred, g, tr in frames_data:
    dets = F.make_objects(pts, pred, ids, F.CAR, g)[0]
    cached.append((dets, [feats(o, pts, pred, ids) for o in dets], tr))
def run(name, dens=0, bg=1.0, ln=0):
    sc = F.Score()
    for dets, fs, tr in cached:
        sc.add(F.CAR, [o for o, f in zip(dets, fs) if f[0] >= dens and f[1] <= bg and f[2] >= ln], tr)
    t = sc.table(); print(f"{name:34s}", "  ".join(f"{k.split()[1]}: found {v['found %']:.0f}% false {v['false %']:.0f}%" for k, v in t.items()))
run("now")
for dens in (30, 40, 50):
    run(f"density>={dens}", dens)
    run(f"density>={dens}, len>=80cm", dens, 1.0, 80)
    run(f"density>={dens}, len>=80cm, bg<=50%", dens, 0.5, 80)
