"""J31 follow-up: where are the lost points, and what do the J31 traces say about recovering them? Reads saved results only (seconds)."""
import numpy as np
import nlib as L
from nlib import env
import j28_rlsharp as K
import j31_bayes_finish as J

S, VS = J.S, env.ALL_VOLS
R = np.load(L.OUT / "j22_final" / "R.npz")
NB = np.vstack([np.eye(3, dtype=int), -np.eye(3, dtype=int)])

print("== A. Score quality on recorded frames: rank of the optimum / neighbours it beats (of 6) / where the top frame is / strict 6-neighbour peaks")
print(f"{'':7s}{'normalised variance (ours)':>34s}{'lmin raw (theirs)':>34s}{'lmin / mean^2':>34s}")
tally = {k: [0, 0] for k in ("lv", "lmin", "lmin_n")}
for v in VS:
    t = env.table(v); c = K.crits(v); sc = {"lv": t.F[:, L.LV].astype(float), "lmin": c["lmin"], "lmin_n": c["lmin_n"]}
    rec, row = t.recorded, f"{v} "
    opt = t.rows([[0, 0, 0]])[0]; nb = t.rows(NB)
    for k, s in sc.items():
        rank = int((s[rec] > s[opt]).sum()) + 1; beat = int((s[opt] > s[nb]).sum())
        top = t.off[rec][np.argmax(s[rec])]
        A = np.full(t.lut.shape, -np.inf); A[tuple((t.off[rec] + t.ext).T)] = s[rec]
        pk = np.ones(A.shape, bool)
        for ax in range(3):
            for d in (1, -1):
                pk &= A > np.roll(A, d, ax)
        pk &= np.isfinite(A)
        tally[k][0] += rank == 1; tally[k][1] += beat == 6
        row += f"{rank:6d} /{beat:2d} / {str(tuple(int(x) for x in top)):12s}/{int(pk.sum()):3d}  "
    print(row)
print("optimum is the top frame / beats all 6 neighbours, of 40:", {k: tuple(int(x) for x in v) for k, v in tally.items()})

print("\n== B. Where probe-jump loses points (all 25,346 starts, 50 steps). Points = share of all starts.")
for fin, sch in (("b", "cv5"), ("d", "cv5"), ("d", "lso")):
    tot = sum(len(R[f"cross2|{fin}|{sch}|50__{v}"]) for v in VS); rows = []
    for v in VS:
        r = R[f"cross2|{fin}|{sch}|50__{v}"]; f = r[:, 0] != 0
        if f.sum() == 0: continue
        land = np.abs(r[:, 5:8]).max(1); fin_d = np.abs(r[:, 2:5]).max(1)
        rows.append((100 * f.sum() / tot, v, 100 * f.mean(), 100 * (f & (land <= 1)).sum() / f.sum(), 100 * (f & (r[:, 11] == 1)).sum() / f.sum(),
                     100 * (f & (fin_d == 1)).sum() / f.sum(), 100 * (r[:, 0] == 2).sum() / f.sum()))
    rows.sort(reverse=True)
    print(f"finish {fin}, {sch}: total lost {sum(x[0] for x in rows):.1f} points. Top volumes: points lost | fail % | of failures: jump landed within 1 | optimum was imaged | stopped 1 step away | left area")
    for x in rows[:10]:
        print(f"   {x[1]}  {x[0]:5.2f} | {x[2]:5.1f} | {x[3]:5.0f} | {x[4]:5.0f} | {x[5]:5.0f} | {x[6]:5.0f}")

Z = np.load(L.OUT / "j31_bayes_finish" / "traces.npz")
rng = np.random.default_rng(0)
pick = {v: np.sort(rng.choice(len(env.table(v).starts()), 16, replace=False)) for v in VS}
tr = lambda v, i, arm: Z[f"{v}|{i}|{arm}"]
num = np.array([int(v[4:]) for v in VS])
print("\n== C. Does fusing the 7 probe scores with the map library improve the landing? (640 starts) favourite exactly right after image 7")
jexact = np.mean([[(R[f"cross2|b|cv5|50__{v}"][i, 5:8] == 0).all() for i in pick[v]] for v in VS], 1)
print(f"   jump alone (rounded estimate): all {100 * jexact.mean():.1f}  1-13 {100 * jexact[num <= 13].mean():.1f}  14-40 {100 * jexact[num >= 14].mean():.1f}")
for arm in ("jump|lmin_over_mean2|tight|flat", "jump|lmin|tight|as"):
    for n in (7, 10, 13, 16, 20, 30, 48):
        x = np.array([[next((q[1] for q in tr(v, i, arm) if q[0] == n), 0) for i in pick[v]] for v in VS]).mean(1)
        print(f"   {arm:34s} after image {n:2d}: all {100 * x.mean():.1f}  1-13 {100 * x[num <= 13].mean():.1f}  14-40 {100 * x[num >= 14].mean():.1f}")

def stop(v, i, arm, tau=0.9):
    t = tr(v, i, arm); ok, n = J.read_off(t[:, :4], 0, tau, 50)
    p = next((q[3] for q in t if q[0] == n), np.nan)
    return ok, n, p, bool(t[:, 1].any()), bool((t[:, 1] * t[:, 2]).any())

print("\n== D. Could one method check the other? 640 starts, 50 images, Bayes stop 90. Counts: both right | only probe-jump | only Bayes | neither")
for fin in ("b", "d"):
    for arm in ("jump|lmin_over_mean2|tight|flat", "jump|lmin|tight|as"):
        for name, vs in (("all 40", VS), ("without 14,16,17", [v for v in VS if v not in ("vol_14", "vol_16", "vol_17")])):
            a = np.array([(R[f"cross2|{fin}|cv5|50__{v}"][i, 0] == 0, stop(v, i, arm)[0]) for v in vs for i in pick[v]])
            pj, bs = a[:, 0], a[:, 1]
            print(f"   probe-jump {fin} vs {arm:32s} {name:17s}: {int((pj & bs).sum()):4d} | {int((pj & ~bs).sum()):4d} | {int((~pj & bs).sum()):4d} | {int((~pj & ~bs).sum()):4d}   either {100 * (pj | bs).mean():.1f}%")

print("\n== E. Bayes failures (stop 90, 50 images): favourite was never right | was right at some image but not at the stop | (of those) right AND imaged at some point")
for arm in ("jump|lmin_over_mean2|tight|flat", "jump|lmin|tight|as", "plain|lmin_over_mean2|-|flat"):
    a = np.array([stop(v, i, arm) for v in VS for i in pick[v]], float); f = a[:, 0] == 0
    print(f"   {arm:34s} failures {int(f.sum()):3d}: never right {int((f & (a[:, 3] == 0)).sum()):3d} | right at some point {int((f & (a[:, 3] == 1)).sum()):3d} | right and imaged {int((f & (a[:, 4] == 1)).sum()):3d}")
    for lo, hi in ((0, .5), (.5, .8), (.8, .9), (.9, .99), (.99, 1.01)):
        m = (a[:, 2] >= lo) & (a[:, 2] < hi)
        if m.sum(): print(f"        sure {lo:.2f}-{min(hi, 1):.2f} at the stop: {int(m.sum()):4d} episodes, {100 * a[m, 0].mean():5.1f}% right")
