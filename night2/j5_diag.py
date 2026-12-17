"""J5 diagnostic: how good is the re-jump estimate at the landing itself, with all six neighbours imaged?

    python night2/j5_diag.py            (about 1-2 min; needs J1 dumps and the j5 re-jump models)

For every episode (all 40 volumes, split's models), the landing L of the first jump, its six neighbours as imaged (the
finish's input when it has checked all six), and the re-jump estimate L - round(prediction).  Compares, per knob and on
all three, how often the landing and the estimate are exactly on the optimum, and how the "2 or more on some knob"
decision does against the truth.  r2o: vol_14-40 only.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import j5_rejump as S                                          # noqa: E402


def main():
    import env
    t0 = time.time()
    out = []
    for sp in ("lso", "r2o", "cv5"):
        Ls, Rs = [], {"nb": [], "all": []}
        U = [u for u in S.units([sp]) if sp != "r2o" or u[3] in S.OUTWARD]
        for j, (_, pname, tr, v) in enumerate(U):
            z = np.load(S.J1OUT / "dump" / sp / f"{v}.npz")
            s, u = z["s"], z["u"]
            t = env.table(v)
            L = s - np.rint(u).astype(int)
            ok = t.in_area(L)
            s, L = s[ok], L[ok]
            rc = t.rows(L)
            D = np.full((len(L), 6, S.ND), np.nan, np.float32)
            for d in range(6):
                rn = t.rows(L + S.DIRS[d]); m = rn >= 0
                D[m, d] = t.F[rn[m]][:, :S.ND] - t.F[rc[m]][:, :S.ND]
            X = D.reshape(len(L), -1)
            for var in ("nb", "all"):
                xx = X if var == "nb" else np.hstack([X, S.all_extra(t, s, L)])
                pr = np.stack([m.predict(xx) for m in S.load_rj(var, tr)["m"]], 1)
                Rs[var].append(np.rint(pr).astype(int))
            Ls.append(L)
            print(f"[{time.time() - t0:5.0f}s] {sp} {v} ({j + 1}/{len(U)}), ~{(time.time() - t0) / (j + 1) * (len(U) - j - 1):.0f}s left for {sp}", flush=True)
        L = np.vstack(Ls)
        far = np.abs(L).max(1) >= 2
        out.append(f"\n### {sp}: {len(L)} landings inside the area; landing exact on all three {100 * (L == 0).all(1).mean():.1f}%, "
                   f"2+ on some knob {100 * far.mean():.1f}%")
        out.append("| estimate | exact focus / stig x / stig y | exact all three | mean L1 error | fires (2+ predicted) | precision | recall | among far landings: closer / exact |")
        out.append("|---|---|---|---|---|---|---|---|")
        out.append(f"| landing (first jump) | " + " / ".join(f"{100 * (L[:, a] == 0).mean():.1f}%" for a in range(3))
                   + f" | {100 * (L == 0).all(1).mean():.1f}% | {np.abs(L).sum(1).mean():.2f} | | | | |")
        for var in ("nb", "all"):
            r = np.vstack(Rs[var]); E = L - r
            fire = np.abs(r).max(1) >= 2
            cl = np.abs(E[far]).sum(1) < np.abs(L[far]).sum(1)
            out.append(f"| re-jump {var}, all six neighbours | " + " / ".join(f"{100 * (E[:, a] == 0).mean():.1f}%" for a in range(3))
                       + f" | {100 * (E == 0).all(1).mean():.1f}% | {np.abs(E).sum(1).mean():.2f} | {100 * fire.mean():.1f}% | "
                       f"{100 * (fire & far).sum() / max(1, fire.sum()):.0f}% | {100 * (fire & far).sum() / max(1, far.sum()):.0f}% | "
                       f"{100 * cl.mean():.0f}% / {100 * (E[far] == 0).all(1).mean():.0f}% |")
    txt = "\n".join(out)
    print(txt)
    (S.OUT / "diag.md").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
