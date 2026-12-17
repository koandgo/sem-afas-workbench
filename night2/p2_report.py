"""P2 report: tables from night2/out/p2/p2_<scheme>_<policy>.npz (written by p2_stages.py).

    python night2/p2_report.py [cv5] [--smoke]
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
OUT = HERE / "out" / "p2"
P1 = HERE / "out" / "p1"
MAXIMG = 8
J02 = {3: ("+2 focus only", 52.8), 4: ("+-2 focus only", 61.5), 5: ("+2 on each knob", 72.5), 6: ("+-2 stigmators, no focus", 77.1),
       7: ("+2 focus, +-2 both stigmators", 83.5), 8: ("cross +-2 (j02 run)", 86.2)}
NAMES = {"A": "A: start, focus +-2, jump after every image", "B": "B: start, focus +2, jump after every image",
         "C": "C: A to L1, 2 stigmator probes, jumps", "D": "D: B to L1 (image 3), 2 stigmator probes, jumps"}


def load(scheme, pol, smoke=False):
    f = OUT / f"p2_{scheme}_{pol}{'_smoke' if smoke else ''}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    V = {}
    for k in z.files:
        v, w = k.split("|")
        V.setdefault(v, {})[w] = z[k]
    return V


def cross(vols):
    """v3_clean's cross: landing = s - rint(u) from the cv5 dump (P1 copy), 8 images."""
    V = {}
    for v in vols:
        z = np.load(P1 / "dump" / f"{v}.npz")
        land = z["s"] - np.rint(z["u"]).astype(int)
        held = np.full((len(land), MAXIMG + 1, 3), 99, int); held[:, 8] = land
        used = np.minimum(np.arange(MAXIMG + 1), 8)[None].repeat(len(land), 0)
        V[v] = dict(s=z["s"], held=held, used=used, leftk=np.zeros((len(land), MAXIMG + 1), bool),
                    synth=np.zeros((len(land), MAXIMG + 1), bool))
    return V


def cat(V, w, vols):
    return np.concatenate([V[v][w] for v in vols])


def stats(V, k, vols, mask=None):
    h = cat(V, "held", vols)[:, k]; u = cat(V, "used", vols)[:, k]; lf = cat(V, "leftk", vols)[:, k]
    if mask is not None:
        h, u, lf = h[mask], u[mask], lf[mask]
    has = (h != 99).all(1)
    ch = np.where(has, np.abs(h).max(1), 99)
    l1 = np.abs(h[has]).sum(1)
    return dict(n=len(h), exact=100 * (ch == 0).mean(), w1=100 * (ch <= 1).mean(), w2=100 * (ch <= 2).mean(),
                moves=l1.mean() if len(l1) else np.nan, left=100 * lf.mean(), used=u.mean(), none=100 * (~has & ~lf).mean())


def boot_w1(Va, ka, Vb, kb, vols, nb=2000):
    a = [(np.abs(Va[v]["held"][:, ka]).max(1) <= 1) for v in vols]
    b = [(np.abs(Vb[v]["held"][:, kb]).max(1) <= 1) for v in vols]
    na = np.array([len(x) for x in a], float)
    da = np.array([x.sum() - y.sum() for x, y in zip(a, b)], float)
    idx = np.random.default_rng(0).integers(0, len(vols), (nb, len(vols)))
    bs = da[idx].sum(1) / na[idx].sum(1)
    return 100 * da.sum() / na.sum(), *(100 * np.percentile(bs, [2.5, 97.5]))


def main(scheme="cv5", smoke=False):
    pols = [p for p in "ABCD" if load(scheme, p, smoke) is not None]
    R = {p: load(scheme, p, smoke) for p in pols}
    vols = sorted(R[pols[0]])
    R["X"] = cross(vols) if scheme == "cv5" else None
    L = []
    pr = lambda x="": (print(x), L.append(x))
    n_ep = sum(len(R[pols[0]][v]["s"]) for v in vols)
    pr(f"## P2 headline ({scheme}, {len(vols)} volumes, {n_ep} starts): position held after at most k images\n")
    pr("Held position = the latest landing taken within k images (a probe is not a landing). Within 1 / 2 = largest knob error <= 1 / 2 steps.")
    pr("Moves = mean single-knob steps from the held landing to the optimum (episodes with a landing). Images = mean images actually used (stays and free repeats use fewer).\n")
    pr("| Policy | k | exact | within 1 | within 2 | moves | left area | no landing yet | images used |")
    pr("|---|---|---|---|---|---|---|---|---|")
    best = None
    for p in pols + (["X"] if R["X"] else []):
        for k in range(3, MAXIMG + 1):
            d = stats(R[p], k, vols)
            if d["none"] > 99.9:
                continue
            nm = NAMES.get(p, "cross +-2 (v3_clean jump)") if p != "X" else "cross +-2 (v3_clean jump, 8 images)"
            pr(f"| {nm if k == 3 or (p == 'X') or (p == 'A' and k == 4) else ''} | {k} | {d['exact']:.1f}% | {d['w1']:.1f}% | {d['w2']:.1f}% | "
               f"{d['moves']:.2f} | {d['left']:.2f}% | {d['none']:.1f}% | {d['used']:.2f} |")
            if p != "X" and k <= 6 and (best is None or d["w1"] > best[2]):
                best = (p, k, d["w1"])
    if scheme == "cv5":
        pr("\nj02 fixed patterns (night/out/j02_patterns, landing within 1 step; their models also saw the start image's own features): "
           + "; ".join(f"{k} images {nm} {w:.1f}%" for k, (nm, w) in J02.items()))
    # gate
    pr("")
    if best:
        p, k, w = best
        gate = w >= 86.0
        pr(f"**Gate (>= 86% within one step in 6 images or fewer): {'PASSED' if gate else 'FAILED'}.** Best: policy {p} at {k} images, {w:.1f}% within one step.")
        if R["X"]:
            dw = boot_w1(R[p], k, R["X"], 8, vols)
            pr(f"Paired against the 8-image cross on identical episodes: {dw[0]:+.1f} points within one step (95% over volumes {dw[1]:+.1f} to {dw[2]:+.1f}).")
    # splits
    raster = [v for v in vols if int(v[-2:]) <= 13]; outward = [v for v in vols if int(v[-2:]) >= 14]
    pr("\n## Within one step by group (k = 4, 5, 6, 8)\n")
    pr("| Group | " + " | ".join(f"{p} k={k}" for p in pols for k in (4, 5, 6, 8)) + (" | cross k=8 |" if R["X"] else " |"))
    pr("|---|" + "---|" * (len(pols) * 4 + (1 if R["X"] else 0)))
    sd = np.abs(cat(R[pols[0]], "s", vols)).max(1)
    groups = [(f"start distance {d}", vols, sd == d) for d in range(6) if (sd == d).any()]
    groups += [("raster vol_01-13", raster, None), ("outward vol_14-40", outward, None)]
    for nm, vs, m in groups:
        row = []
        for p in pols + (["X"] if R["X"] else []):
            for k in ((4, 5, 6, 8) if p != "X" else (8,)):
                row.append(f"{stats(R[p], k, vs, m)['w1']:.1f}%")
        n = len(cat(R[pols[0]], "s", vs)) if m is None else int(m.sum())
        pr(f"| {nm} (n={n}) | " + " | ".join(row) + " |")
    pr("\n## Margin-free episodes (no image charged so far was a synthetic margin frame; evaluation-only bookkeeping)\n")
    pr("| Policy | k | share margin-free | within 1 (margin-free) | within 1 (touched a margin frame) |")
    pr("|---|---|---|---|---|")
    for p in pols:
        for k in (4, 5, 6, 8):
            sy = cat(R[p], "synth", vols)[:, k]
            a, b = stats(R[p], k, vols, ~sy), stats(R[p], k, vols, sy) if sy.any() else {"w1": np.nan}
            pr(f"| {p} | {k} | {100 * (~sy).mean():.1f}% | {a['w1']:.1f}% | {b['w1']:.1f}% |")
    # per knob after k
    pr("\n## Exact per knob (focus / stig x / stig y) and stays\n")
    for p in pols:
        cells = []
        for k in (4, 5, 6, 8):
            h = cat(R[p], "held", vols)[:, k]
            has = (h != 99).all(1)
            cells.append(f"k={k}: " + " / ".join(f"{100 * ((h[:, a] == 0) & has).mean():.0f}%" for a in range(3)))
        st = cat(R[p], "stay", vols)
        pr(f"- {p}: " + "; ".join(cells) + f"; estimate said stay (episode settles) in {100 * (st >= 0).mean():.1f}% of episodes")
    if R["X"]:
        h = cat(R["X"], "held", vols)[:, 8]
        pr(f"- cross: k=8: " + " / ".join(f"{100 * (h[:, a] == 0).mean():.0f}%" for a in range(3)))
    (OUT / f"report_{scheme}{'_smoke' if smoke else ''}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return best


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "cv5", "--smoke" in sys.argv)
