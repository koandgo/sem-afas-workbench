"""Score the margin-free-jump replay (finish/fc07_marginfree.py output) on the 2,000 standard starts.

    python local/score_marginfree50.py
Reads local/v3_run/finish/out/fc07_fold*.npz and outputs/fixed_starts_50.csv, writes outputs/starts50/marginfree_table.md.
Mean +- SD are between the 40 per-sample averages; paired difference with a bootstrap over samples."""
import csv, glob, numpy as np
from pathlib import Path
OUT = Path("local/v3_run/finish/out")
rows = list(csv.DictReader(open("outputs/fixed_starts_50.csv", encoding="utf-8")))
want = {}
for r in rows:
    want.setdefault(r["volume_id"], []).append((int(r["off_z"]), int(r["off_x"]), int(r["off_y"]), r["stratum"], int(r["probes_in_margin"])))
R, S = {}, {}
for f in sorted(glob.glob(str(OUT / "fc07_fold*.npz"))):
    z = np.load(f)
    for k in z.files:
        v, j, *rest = k.split("#")
        if j == "meta":
            S.setdefault(v, {})[rest[0]] = z[k]
        else:
            R.setdefault(f"{j}#{rest[0]}", {}).setdefault(v, {})[rest[1]] = z[k]
vols = sorted(want)
idx = {}
for v in vols:
    pos = {tuple(s): i for i, s in enumerate(S[v]["s"])}
    idx[v] = np.array([pos[w[:3]] for w in want[v]])
    assert len(idx[v]) == 50
mp = {v: np.array([w[4] > 0 for w in want[v]]) for v in vols}


def per_sample(cfg, budget, sel=None):
    ok, n = [], []
    for v in vols:
        i = idx[v] if sel is None else idx[v][sel[v]]
        o, m = R[cfg][v]["ok"][i], R[cfg][v]["n"][i]
        ok.append(100 * np.mean(o * (m <= budget))); n.append(m.mean())
    return np.array(ok), np.array(n)


def fmt(a):
    return f"{a.mean():5.1f} ± {a.std():4.1f}"


def paired(a, b, B=4000):
    rng = np.random.default_rng(0)
    d = a - b
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return f"{d.mean():+.1f} ({np.percentile(bs, 2.5):+.1f} to {np.percentile(bs, 97.5):+.1f})"


cfgs = [("old#v3", "v3_clean as published (jump trained with margin frames)"), ("int#v3", "v3_clean with margin-free jump"),
        ("old#all|0", "direction reorder, old jump"), ("int#all|0", "direction reorder, margin-free jump"),
        ("old#all|0.02", "direction stop<0.02, old jump"), ("int#all|0.02", "direction stop<0.02, margin-free jump")]
out = ["# Margin-free jump on the 2,000 standard starts", "",
       "Replay of their `finish/fc07_marginfree.py` (5 official folds, 50-image budget), selected to our starts. Mean ± SD between the 40 samples.", "",
       "| Method | Success % (limit 25) | Images (limit 25) | Success % (limit 50) | Images (limit 50) |", "|---|---|---|---|---|"]
for c, lab in cfgs:
    s25, n25 = per_sample(c, 25); s50, n50 = per_sample(c, 50)
    out.append(f"| {lab} | {fmt(s25)} | {fmt(n25)} | {fmt(s50)} | {fmt(n50)} |")
a, b = per_sample("int#v3", 50), per_sample("old#v3", 50)
out += ["", f"Margin-free minus old jump (v3 finish, limit 50), paired over samples: success {paired(a[0], b[0])} points, images {paired(a[1], b[1])}.", ""]
out += ["## By whether a probe touches the margin (v3 finish, limit 50, pooled over starts)", "", "| Starts | n | old jump | margin-free jump |", "|---|---|---|---|"]
for lab, sel in (("no probe on margin", {v: ~mp[v] for v in vols}), ("a probe on margin", mp)):
    n = sum(int(sel[v].sum()) for v in vols)
    cell = []
    for c in ("old#v3", "int#v3"):
        o = np.concatenate([R[c][v]["ok"][idx[v][sel[v]]] for v in vols]); m = np.concatenate([R[c][v]["n"][idx[v][sel[v]]] for v in vols])
        cell.append(f"{100 * (o * (m <= 50)).mean():.1f}% / {m.mean():.2f}")
    out.append(f"| {lab} | {n} | {cell[0]} | {cell[1]} |")
Path("outputs/starts50/marginfree_table.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
