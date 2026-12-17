exec(open("_fp.py").read().split("kinds = Counter()")[0])
frames_data = []
for k in keys:
    fr = dd.Frame(os.path.join(root, str(cache[k + "_base"]).replace(chr(92), "/")))
    pts, gt, obj = fr.lidar()
    ids, p = cache[k][0].astype(int), cache[k][1].astype(int)
    pred = np.zeros(len(pts), int); pred[ids] = p
    g = F.ground_height(pts[ids], pred[ids])
    frames_data.append((pts, gt, obj, ids, pred, g, F.true_objects(pts, gt, obj, ids, g)[F.CAR]))

def extra_ok(o, pts, pred, ids, g, min_top, max_bg, min_len):
    mem = np.array(sorted(o["points"])); q = pts[mem]
    lg = F.local_ground(pts, pred, ids, q.mean(0)); lg = g if lg is None else lg
    c = q.mean(0); near = ids[(np.abs(pts[ids,0]-c[0]) < 150) & (np.abs(pts[ids,1]-c[1]) < 150)]
    others = np.setdiff1d(near, mem)
    bg = np.mean(pred[others] == 0) if len(others) else 0
    length = max(np.ptp(q[:,0]), np.ptp(q[:,1]))
    return q[:,2].max() - lg >= min_top and bg <= max_bg and length >= min_len

def run(name, **kw):
    sc = F.Score()
    for pts, gt, obj, ids, pred, g, tr in frames_data:
        dets = F.make_objects(pts, pred, ids, F.CAR, g)[0]
        if kw: dets = [o for o in dets if extra_ok(o, pts, pred, ids, g, **kw)]
        sc.add(F.CAR, dets, tr)
    t = sc.table(); print(f"{name:42s}", "  ".join(f"{k.split()[1]}: found {v['found %']:.0f}% false {v['false %']:.0f}%" for k, v in t.items()))
run("now")
run("top>=30cm", min_top=30, max_bg=1.0, min_len=0)
run("top>=30, bg<=30%", min_top=30, max_bg=0.3, min_len=0)
run("top>=30, bg<=30%, len>=60cm", min_top=30, max_bg=0.3, min_len=60)
run("top>=40, bg<=20%, len>=80cm", min_top=40, max_bg=0.2, min_len=80)
run("top>=50, bg<=20%, len>=100cm", min_top=50, max_bg=0.2, min_len=100)
