exec(open("_oracle_score.py").read().split("sc = F.Score()")[0])
from collections import Counter
why=Counter(); tot=Counter()
for fr in frames[::2]:
    pts, cls, obj = fr.lidar()
    ids, ui, vi = F.visible_points(fr, pts, ego)
    sel = ids[cls[ids] == F.CAR]; lab = F.cluster(pts[sel, :2])
    for k in np.unique(lab):
        mem = sel[lab == k]; p = pts[mem]; ext = p.max(0) - p.min(0)
        L, Wd = max(ext[0], ext[1]), min(ext[0], ext[1]); r = np.hypot(p[:,0], p[:,1]).min()
        b = "0-20" if r < 2000 else "20-40" if r < 4000 else "40-80"; tot[b]+=1
        g = F.local_ground(pts, cls, ids, p.mean(0))
        if len(mem) < 3: why[(b,"few")]+=1
        if L > 700 or Wd > 350: why[(b,"long/wide, cars=%d" % len(np.unique(obj[mem])))]+=1
        if ext[2] > 250: why[(b,"tall")]+=1
        if g is not None and p[:,2].min()-g >= 100: why[(b,"off ground by %.0f" % (round((p[:,2].min()-g)/100)*100))]+=1
for k in sorted(why): print(k, why[k], "of", tot[k[0]])
