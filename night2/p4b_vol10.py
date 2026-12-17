"""P4b: why the reorder controller (B) misses on vol_10 under lso, and why it is fragile. Diagnosis only.

    python night2/p4b_vol10.py            (tables; writes night2/out/p4/study_vol10.log)
    python night2/p4b_vol10.py --panels   (also the frame panel night2/out/p4/vol_10_frames.png)

Episodes: night2/out/j1/{lso,cv5}.npz (B|50|<vol>). Ranker ratings P[row, dir]: J1 dumps copied from Jess to
night2/out/p4/dump_vol10/<split>_<vol>.npz. A move from b to b+DIRS[d] is taken iff S(new) > S(b) and P[row(b), d] > 0.2.
S = column 133. Columns 134-136 never used.
"""
import sys, time
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p4_frames as P4
from p4_frames import env, S_at, KN

OUT = HERE / "out" / "p4"
DD = OUT / "dump_vol10"
DIRS = np.array([sg * np.eye(3, dtype=int)[ax] for ax in range(3) for sg in (1, -1)])
PTHR = 0.2
T0 = time.time()
CASES = [("vol_10", "lso"), ("vol_10", "cv5"), ("vol_09", "lso"), ("vol_09", "cv5")]


def prog(i, n, what):
    el = time.time() - T0
    left = el / i * (n - i) if i else float("nan")
    print(f"[{el:6.1f}s, ~{left:5.0f}s left] {i}/{n} {what}", flush=True)


def margins(vid, sp, t, S0, mode):
    Pm = np.load(DD / f"{sp}_{vid}.npz")["P"]
    L = []
    r0 = t.rows([(0, 0, 0)])[0]
    L.append(f"  [{sp}] moves ONTO opt (from neighbour n, dir to opt): S(opt)-S(n), ranker P, taken?")
    for d in range(6):
        nb = -DIRS[d]
        rn = t.rows([tuple(nb)])[0]
        sn = t.F[rn, 133]
        p = Pm[rn, d]
        ok = (S0 > sn) and p > PTHR
        L.append(f"    from {tuple(int(x) for x in nb)}: dS={S0-sn:+.3f} P={p:.3f} -> {'move' if ok else ('REJECT S' if S0 <= sn else 'REJECT ranker')}")
    L.append(f"  [{sp}] moves OFF opt (to neighbour q): S(q)-S(opt), ranker P, leaves?")
    for d in range(6):
        q = tuple(int(x) for x in DIRS[d])
        sq = S_at(t, q)[0]
        p = Pm[r0, d]
        L.append(f"    to {q}: dS={sq-S0:+.3f} P={p:.3f} -> {'LEAVES' if (sq > S0 and p > PTHR) else 'stays'}")
    rm = t.rows([mode])[0]
    L.append(f"  [{sp}] at commonest stop {mode}: ranker P per dir " +
             ", ".join(f"{tuple(int(x) for x in DIRS[d])}:{Pm[rm, d]:.2f}" for d in range(6)))
    return L, Pm


def causes(vid, t, R, Pm, S0):
    succ = R[:, 0] == 1
    miss = ~succ
    fin = R[miss, 2:5].astype(int); land = R[miss, 5:8].astype(int)
    imaged, held = R[miss, 10] == 1, R[miss, 11] == 1
    Sf = S_at(t, fin)
    out = []
    for i in range(miss.sum()):
        f = fin[i]
        d1 = np.abs(f).sum()
        if R[miss][i, 1] >= 50: out.append("ran out of budget"); continue
        if held[i]: out.append("held opt, then left it"); continue
        if d1 == 1 and imaged[i]:
            d = int(np.where((DIRS == -f).all(1))[0][0])          # direction from stop to opt
            rf = t.rows([tuple(f)])[0]
            if Sf[i] >= S0: out.append("at a neighbour, opt imaged, rejected by S")
            elif Pm[rf, d] <= PTHR: out.append("at a neighbour, opt imaged, rejected by ranker")
            else: out.append("at a neighbour, opt imaged, other")
            continue
        if d1 == 1: out.append("at a neighbour, opt never imaged"); continue
        if np.abs(land[i]).sum() >= 3: out.append("jumped 3+ off, never arrived")
        else: out.append("other (landed 0-2 off, stopped 2+ away)")
    return Counter(out), miss.sum()


def run(vid, sp, zz):
    t = env.table(vid)
    R = zz[sp][f"B|50|{vid}"]
    L, mode = P4.study(vid, {f"B|50|{vid}": R})
    L[0] = L[0].replace("##", f"## [{sp}]")
    S0 = S_at(t, [0, 0, 0])[0]
    ML, Pm = margins(vid, sp, t, S0, tuple(int(x) for x in mode))
    L += ML
    c, nm = causes(vid, t, R, Pm, S0)
    L.append(f"  [{sp}] cause split (P-aware) among {nm} misses:")
    L += [f"    {k}: {v} ({v/max(nm,1)*100:.1f}%)" for k, v in c.most_common()]
    land = R[:, 5:8].astype(int)
    L.append(f"  [{sp}] landing offset mean (signed) " + " ".join(f"{KN[j]}:{land[:, j].mean():+.2f}" for j in range(3)) +
             f"; exact landing {np.mean((land == 0).all(1))*100:.0f}%")
    return L, mode


if __name__ == "__main__":
    zz = {sp: np.load(HERE / "out" / "j1" / f"{sp}.npz") for sp in ("lso", "cv5")}
    allL, modes = [], {}
    for i, (v, sp) in enumerate(CASES):
        prog(i, len(CASES), f"study {v} {sp}")
        L, modes[(v, sp)] = run(v, sp, zz)
        allL += L
        print("\n".join(L), flush=True)
    prog(len(CASES), len(CASES), "tables done")
    (OUT / "study_vol10.log").write_text("\n".join(allL))
    if "--panels" in sys.argv:
        prog(len(CASES), len(CASES) + 1, "panel vol_10 (lso stop)")
        P4.panels("vol_10", modes[("vol_10", "lso")])
        prog(len(CASES) + 1, len(CASES) + 1, "panel done")
