"""P3 report: tables from night2/out/p3/{cv5,lso,r2o}.npz.   python night2/p3_report.py
r2o: vol_14-40 from r2o models, vol_01-13 repeat cv5 (J1's convention).  Scoring-day volumes are never shown alone."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import j1_baseline as J1   # noqa: E402

OUT = HERE / "out" / "p3"
ALL, RASTER, OUTWARD, DAY_OF, CHOOSING = J1.ALL, J1.RASTER, J1.OUTWARD, J1.DAY_OF, J1.CHOOSING
CHOOSE = [v for v in ALL if DAY_OF[v] in CHOOSING]
CTRLS = ["ref", "ref_R3", "C", "C_R3", "D", "D_R3"]
NAME = {"ref": "reorder (J1 B)", "ref_R3": "reorder, walk limit 3", "C": "C + reorder", "C_R3": "C + reorder, walk limit 3",
        "D": "D + reorder", "D_R3": "D + reorder, walk limit 3"}
BUD = [10, 12, 15, 20, 25]


def load(split):
    f = OUT / f"{split}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    R = {}
    for k in z.files:
        c, B, v = k.split("|")
        R.setdefault(c, {}).setdefault(B, {})[v] = z[k]
    if split == "r2o":
        cv = load("cv5")
        for c in R:
            for B in R[c]:
                for v in RASTER:
                    R[c][B][v] = cv[c][B][v]
    return R


def cat(R, c, B, vols, col=None):
    a = np.concatenate([R[c][B][v] for v in vols])
    return a if col is None else a[:, col]


def summ(R, c, vols, m=None):
    A = cat(R, c, "50", vols)
    if m is not None:
        A = A[m]
    ok, n, fin = A[:, 0] == 1, A[:, 1], np.abs(A[:, 2:5]).max(1)
    d = dict(exact=100 * ok.mean(), mean=n.mean(), p90=np.percentile(n, 90), o25=100 * (n > 25).mean(), w1=100 * (fin <= 1).mean(),
             w2=100 * (fin <= 2).mean(), n0=A[:, 8].mean())
    if m is None:
        for B in BUD:
            d[f"b{B}"] = 100 * (cat(R, c, str(B), vols, 0) == 1).mean()
    return d


def boot(R, a, b, vols, nb=2000):
    na = np.array([len(R[a]["50"][v]) for v in vols], float)
    de = np.array([(R[a]["50"][v][:, 0] == 1).sum() - (R[b]["50"][v][:, 0] == 1).sum() for v in vols], float)
    dn = np.array([R[a]["50"][v][:, 1].astype(float).sum() - R[b]["50"][v][:, 1].sum() for v in vols], float)
    idx = np.random.default_rng(0).integers(0, len(vols), (nb, len(vols)))
    be, bn = de[idx].sum(1) / na[idx].sum(1), dn[idx].sum(1) / na[idx].sum(1)
    return (100 * de.sum() / na.sum(), *(100 * np.percentile(be, [2.5, 97.5])), dn.sum() / na.sum(), *np.percentile(bn, [2.5, 97.5]))


def vol_changes(R, a, b, vols):
    return {v: 100 * ((R[a]["50"][v][:, 0] == 1).mean() - (R[b]["50"][v][:, 0] == 1).mean()) for v in vols}


def vtxt(v, d):
    return f"{v[-2:]}*" if DAY_OF[v] not in CHOOSING else f"{v[-2:]} {d:+.1f}"


def main():
    L = []
    pr = lambda x="": (print(x), L.append(x))
    splits = [s for s in ("cv5", "lso", "r2o") if load(s) is not None]
    verdict = {}
    for sp in splits:
        R = load(sp)
        ctrls = [c for c in CTRLS if c in R]
        n_ep = sum(len(R["ref"]["50"][v]) for v in ALL)
        pr(f"\n## {sp} (all 40 volumes, {n_ep} starts, 50-image budget{'; raster volumes repeat cv5' if sp == 'r2o' else ''})\n")
        pr("| controller | exact | images mean / p90 | > 25 images | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | images before finish | exact vs reorder (95%) | images vs reorder (95%) |")
        pr("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c in ctrls:
            d = summ(R, c, ALL)
            b = "| |" if c == "ref" else "| {:+.2f} ({:+.2f} to {:+.2f}) | {:+.2f} ({:+.2f} to {:+.2f}) |".format(*boot(R, c, "ref", ALL))
            pr(f"| {NAME[c]} | {d['exact']:.2f}% | {d['mean']:.2f} / {d['p90']:.0f} | {d['o25']:.1f}% | {d['w1']:.1f}% | {d['w2']:.1f}% | "
               + " | ".join(f"{d[f'b{B}']:.1f}%" for B in BUD) + f" | {d['n0']:.2f} {b}")
        pr("\nBudget columns: true reruns of the finish at that budget. Groups (exact / mean images):\n")
        pr("| controller | raster 01-13 | outward 14-40 | choosing days |")
        pr("|---|---|---|---|")
        for c in ctrls:
            pr(f"| {NAME[c]} | " + " | ".join(f"{summ(R, c, vs)['exact']:.1f}% / {summ(R, c, vs)['mean']:.2f}" for vs in (RASTER, OUTWARD, CHOOSE)) + " |")
        pr("\nPer volume, exact success change against reorder (volumes changing by more than 2 points; * = scoring day, number withheld):\n")
        for c in ctrls[1:]:
            dv = vol_changes(R, c, "ref", ALL)
            big = sorted([(d, v) for v, d in dv.items() if abs(d) > 2])
            pr(f"- {NAME[c]}: " + (", ".join(vtxt(v, d) for d, v in big) or "none")
               + f"; volumes losing > 5 points: {sum(d < -5 for d in dv.values())}")
        pr("\nBy start distance (largest offset of the start; exact / mean images):\n")
        sd = np.abs(np.concatenate([J1_starts(v) for v in ALL])).max(1)
        pr("| start distance | n | " + " | ".join(NAME[c] for c in ctrls) + " |")
        pr("|---|---|" + "---|" * len(ctrls))
        for k in range(6):
            m = sd == k
            if m.any():
                pr(f"| {k} | {int(m.sum())} | " + " | ".join(f"{summ(R, c, ALL, m)['exact']:.1f}% / {summ(R, c, ALL, m)['mean']:.2f}" for c in ctrls) + " |")
        pr("\nMargin-free starts (no image before the finish was a synthetic margin frame; bookkeeping only), each controller on its own margin-free starts next to reorder on the same starts:\n")
        for c in ctrls:
            m = np.concatenate([R[c]["mf"][v] for v in ALL]).astype(bool)
            a, r = summ(R, c, ALL, m), summ(R, "ref", ALL, m)
            pr(f"- {NAME[c]}: {100 * m.mean():.1f}% of starts; {a['exact']:.2f}% / {a['mean']:.2f} images, reorder on the same starts {r['exact']:.2f}% / {r['mean']:.2f}")
        for c in ("C", "D", "C_R3", "D_R3"):
            if c in R:
                b = boot(R, c, "ref", ALL); dv = vol_changes(R, c, "ref", ALL)
                verdict.setdefault(c, {})[sp] = (b, sum(d < -5 for d in dv.values()))
    pr("\n## Rule (exact not lower by more than 0.5 points under lso and r2o, mean images lower, no volume losing > 5 points)\n")
    for c, V in verdict.items():
        parts, ok = [], True
        for sp in ("lso", "r2o"):
            if sp not in V:
                parts.append(f"{sp} not run"); ok = False; continue
            b, nl = V[sp]
            ok &= b[0] >= -0.5 and b[3] < 0 and nl == 0
            parts.append(f"{sp}: {b[0]:+.2f} points ({b[1]:+.2f} to {b[2]:+.2f}), {b[3]:+.2f} images ({b[4]:+.2f} to {b[5]:+.2f}), {nl} volumes losing > 5")
        tr = "" if ok else "; trade: " + "; ".join(f"{sp} {-V[sp][0][3]:.2f} images saved for {-V[sp][0][0]:.2f} points" for sp in ("lso", "r2o") if sp in V)
        pr(f"- {NAME[c]}: {'PASS' if ok else 'FAIL'}. " + "; ".join(parts) + tr)
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


_S = {}


def J1_starts(v):
    import env
    if v not in _S:
        _S[v] = env.table(v).starts()
    return _S[v]


if __name__ == "__main__":
    main()
