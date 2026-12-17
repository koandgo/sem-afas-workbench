"""How far from the optimum each focus-pair round leaves us (reads finish/out/pairjump_fold*.npz and fc07_fold*.npz; seconds)."""
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent / "out"
D = {}
for f in range(5):
    z = np.load(OUT / f"pairjump_fold{f}.npz"); c = np.load(OUT / f"fc07_fold{f}.npz")
    for v in sorted({k.split("#")[0] for k in z.files}):
        s = z[f"{v}#meta#s"]
        D.setdefault("at the start", []).append(s)
        for tag in ("all", "int"):
            for r in (1, 2, 3):
                L = z[f"{v}#meta#L_{tag}R{r}"].astype(float); L[~z[f"{v}#meta#alive_{tag}R{r}"]] = np.nan
                D.setdefault(f"after pair {r} (trained {tag})", []).append(L)
        D.setdefault("cross +/-2 (v3_clean), for reference", []).append(s - np.rint(c[f"{v}#meta#u_old"]))
D = {k: np.vstack(v) for k, v in D.items()}
n = len(D["at the start"])
print(f"{n} episodes, all 40 volumes. 'Moves away' = single-knob steps still needed (focus + stig x + stig y).\n")
print(f"{'':40s} mean   median   " + "".join(f"{k:>7d}" for k in range(6)) + "     6+   moves away")
for k, L in D.items():
    dead = np.isnan(L).any(1); m = np.abs(L[~dead]).sum(1)
    print(f"{k:40s} {m.mean():5.2f}   {np.median(m):4.0f}     " + "".join(f"{100 * (m == j).mean():6.1f}%" for j in range(6)) + f"{100 * (m >= 6).mean():6.1f}%   left the area: {100 * dead.mean():.1f}%")
print(f"\n{'mean error per knob (steps)':40s}  focus   stig x   stig y     knob exactly right: focus   stig x   stig y")
for k, L in D.items():
    a = np.abs(L[~np.isnan(L).any(1)])
    print(f"{k:40s}  {a[:, 0].mean():5.2f}    {a[:, 1].mean():5.2f}    {a[:, 2].mean():5.2f}" + " " * 26 + "".join(f"{100 * (a[:, j] == 0).mean():6.1f}% " for j in range(3)))
