"""P4: frame study of the four worst volumes (vol_16, vol_17, vol_14, vol_21) for the reorder controller (B) under lso.

    python night2/p4_frames.py            (steps 1-3: tables, writes night2/out/p4/study.log)
    python night2/p4_frames.py --panels   (step 4: image panels, needs SEM-FASTGym + dataset)

Reads night2/out/j1/lso.npz (B|50|<vol>, one row per start in table(vol).starts() order) and tables/<vol>.npz.
Sharpness S = feature column 133 (log normalised variance). Columns 134-136 are never used.
"""
import sys, time, itertools
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import env

VOLS = ["vol_16", "vol_17", "vol_14", "vol_21"]
OUT = HERE / "out" / "p4"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
KN = ["focus", "stigx", "stigy"]


def prog(i, n, what):
    el = time.time() - T0
    left = el / max(i, 1e-9) * (n - i) if i else float("nan")
    print(f"[{el:6.1f}s, ~{left:5.0f}s left] {i}/{n} {what}", flush=True)


def S_at(t, offs):
    r = t.rows(np.atleast_2d(offs))
    s = np.full(len(r), np.nan)
    s[r >= 0] = t.F[r[r >= 0], 133]
    return s


def study(vid, z):
    t = env.table(vid)
    R = z[f"B|50|{vid}"]
    starts = t.starts()
    n = len(R)
    succ = R[:, 0] == 1
    fin = R[:, 2:5].astype(int)
    land = R[:, 5:8].astype(int)
    L = []
    p = lambda *a: L.append(" ".join(str(x) for x in a))
    p(f"\n## {vid}  half={t.half}  starts={n}  exact={succ.mean()*100:.1f}%  images={R[:,1].mean():.2f}")
    # 1. final offsets
    miss = ~succ
    c = Counter(map(tuple, fin[miss]))
    p(f"misses {miss.sum()} ({miss.mean()*100:.1f}% of starts). Final offset (focus, stigx, stigy) among misses:")
    for o, k in c.most_common(8):
        p(f"  {o}: {k} ({k/miss.sum()*100:.1f}% of misses, {k/n*100:.1f}% of starts)")
    for j in range(3):
        v = Counter(fin[miss, j])
        p(f"  per knob {KN[j]}: " + ", ".join(f"{a:+d}:{b/miss.sum()*100:.0f}%" for a, b in sorted(v.items())))
    # 2. sharpness
    S0 = S_at(t, [0, 0, 0])[0]
    nb = [tuple(int(d * (j == k)) for j in range(3)) for k in range(3) for d in (-1, 1)]
    nbS = S_at(t, nb)
    p(f"S(opt)={S0:.4f}; neighbours: " + ", ".join(f"{o}:{s:.4f}({s-S0:+.4f})" for o, s in zip(nb, nbS)))
    mode = c.most_common(1)[0][0] if c else (0, 0, 0)
    Sm = S_at(t, mode)[0]
    p(f"most common wrong stop {mode}: S={Sm:.4f} ({Sm-S0:+.4f} vs opt)")
    rec = starts
    Srec = S_at(t, rec)
    order = np.argsort(-Srec)
    rank = int(np.where((rec[order] == 0).all(1))[0][0]) + 1
    p(f"rank of optimum by S among {len(rec)} recorded points: {rank}; top 5: " +
      ", ".join(f"{tuple(rec[i])}:{Srec[i]:.4f}" for i in order[:5]))
    # local maxima of S over recorded lattice (6-neighbour)
    lm = []
    for i, o in enumerate(rec):
        ns = S_at(t, [o + np.array(d) for d in nb])
        if np.all(Srec[i] > ns[~np.isnan(ns)]):
            lm.append((tuple(o), Srec[i]))
    lm.sort(key=lambda a: -a[1])
    p(f"local maxima of S (6-neighbour, recorded): {len(lm)}: " + ", ".join(f"{o}:{s:.4f}" for o, s in lm[:6]))
    for j in range(3):
        h = t.half[j] + env.MARGIN
        offs = [tuple(d * (k == j) for k in range(3)) for d in range(-h, h + 1)]
        s = S_at(t, offs)
        p(f"  profile {KN[j]} through opt: " + " ".join(f"{d:+d}:{v:.3f}{'*' if abs(d)>t.half[j] else ''}" for d, v in zip(range(-h, h + 1), s)))
    if any(m != 0 for m in mode):
        j = [k for k in range(3) if mode[k] != 0]
        for jj in j:
            h = t.half[jj] + env.MARGIN
            offs = [tuple(mode[k] if k != jj else d for k in range(3)) for d in range(-h, h + 1)]
            s = S_at(t, offs)
            p(f"  profile {KN[jj]} through stop {mode}: " + " ".join(f"{d:+d}:{v:.3f}" for d, v in zip(range(-h, h + 1), s)))
    # 3. causes
    Sf = S_at(t, fin[miss]) if miss.any() else np.array([])
    ld = np.abs(land[miss]).sum(1)
    fd = np.abs(fin[miss]).sum(1)
    img = R[miss, 1]
    imaged, held = R[miss, 10] == 1, R[miss, 11] == 1
    cause = np.full(miss.sum(), "", object)
    sharper = Sf > S0
    cause[img >= 50] = "budget"
    m = cause == ""
    cause[m & held] = "held opt then left"
    m = cause == ""
    cause[m & imaged & sharper] = "opt imaged, stop sharper (sharpness rejects)"
    cause[m & imaged & ~sharper] = "opt imaged and sharper, not taken (ranker veto)"
    m = cause == ""
    cause[m & ~imaged & sharper] = "opt never imaged, stop sharper than opt"
    m = cause == ""
    cause[m & ~imaged & (ld >= 2)] = "opt never imaged, landed >=2 off, stuck below opt"
    m = cause == ""
    cause[m] = "opt never imaged, landed <=1 off, stuck below opt"
    cc = Counter(cause)
    p("causes among misses:")
    for k, v in cc.most_common():
        p(f"  {k}: {v} ({v/len(cause)*100:.1f}% of misses)")
    p(f"  miss landing distance (sum of steps) 0/1/2/3+: " + "/".join(f"{np.mean(np.minimum(ld,3)==k)*100:.0f}%" for k in range(4)) +
      f"; final distance 1/2/3+: " + "/".join(f"{np.mean(np.minimum(fd,3)==k)*100:.0f}%" for k in (1, 2, 3)))
    p(f"  misses stopping at a point with S above S(opt): {sharper.mean()*100:.1f}%; mean images in misses {img.mean():.1f}")
    # success by landing distance, all starts
    lda = np.minimum(np.abs(land).sum(1), 3)
    p("  all starts by landing distance 0/1/2/3+: share " + "/".join(f"{np.mean(lda==k)*100:.0f}" for k in range(4)) +
      "%, exact " + "/".join(f"{succ[lda==k].mean()*100:.0f}" if (lda == k).any() else "-" for k in range(4)) + "%")
    return L, mode


def panels(vid, mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sem_fastgym import SEMSimulator
    t = env.table(vid)
    sim = SEMSimulator(env.DATA, volume_id=vid, open_world_margin=env.MARGIN)
    sim.reset(volume_id=vid, start=(0, 0, 0))
    pts = [(0, 0, 0), tuple(mode)]
    for j in range(3):
        if mode[j] != 0:
            for d in (-1, 1):
                pts.append(tuple(d * (k == j) for k in range(3)))
            pts.append(tuple(mode[k] + (np.sign(mode[k]) if k == j else 0) for k in range(3)))
    seen, P = set(), []
    for q in pts:
        q = tuple(int(c) for c in q)
        if q not in seen:
            seen.add(q); P.append(q)
    fig, ax = plt.subplots(len(P), 2, figsize=(6.4, 3.1 * len(P)))
    ax = np.atleast_2d(ax)
    for i, q in enumerate(P):
        im = np.asarray(sim._render_at(q), float)
        if im.ndim == 3:
            im = im.mean(-1)
        h, w = im.shape
        c = min(h, w) // 3
        crop = im[h // 2 - c // 2: h // 2 + c // 2, w // 2 - c // 2: w // 2 + c // 2]
        F = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(im - im.mean()))))
        s = S_at(t, q)[0]
        lab = "OPT" if q == (0, 0, 0) else ("STOP" if q == tuple(mode) else "")
        ax[i, 0].imshow(crop, cmap="gray"); ax[i, 0].set_title(f"{lab} {q} S={s:.3f}", fontsize=9)
        ax[i, 1].imshow(F, cmap="magma", vmin=np.percentile(F, 50), vmax=np.percentile(F, 99.9))
        ax[i, 1].set_title("log power spectrum", fontsize=8)
        for a in ax[i]:
            a.axis("off")
    fig.suptitle(f"{vid}: offsets (focus, stigx, stigy); S = col 133", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"{vid}_frames.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    z = np.load(HERE / "out" / "j1" / "lso.npz")
    allL, modes = [], {}
    for i, v in enumerate(VOLS):
        prog(i, len(VOLS), f"study {v}")
        L, modes[v] = study(v, z)
        allL += L
        print("\n".join(L), flush=True)
    (OUT / "study.log").write_text("\n".join(allL))
    if "--panels" in sys.argv:
        T0 = time.time()
        for i, v in enumerate(VOLS):
            prog(i, len(VOLS), f"panel {v}")
            panels(v, modes[v])
        prog(len(VOLS), len(VOLS), "panels done")
