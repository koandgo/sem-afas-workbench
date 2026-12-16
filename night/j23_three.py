"""J23 the three failing volumes: where the scores peak and where the best controller ends up. Description only."""
import numpy as np
import nlib as L
from nlib import env

JOB = "j23_three"
VOLS = ["vol_14", "vol_16", "vol_17", "vol_21", "vol_15"]


def main():
    z = np.load(L.OUT / "j22_final" / "R.npz")
    zo = {v: np.load(L.OUT / "j20_orderblind" / f"crit_{v}.npz") for v in VOLS}
    rows, rows2, rows3 = [], [], []
    for v in VOLS:
        t = env.table(v)
        rec = t.recorded
        off = t.off[rec]
        r0 = int(t.rows(np.zeros((1, 3), int))[0])
        for name, col in (("Sharpness (normalised variance)", L.LV), ("Spectrum cut-off frequency", 132)):
            s = t.F[:, col].astype(float)
            best = off[np.argmax(s[rec])]
            near = np.abs(t.off).max(1) <= 1
            rk_all = int((s[rec] > s[r0]).sum()) + 1
            rk_near = int((s[rec & near] > s[r0]).sum()) + 1
            nb6 = [int(t.rows((sg * L.E[ax])[None])[0]) for ax in range(3) for sg in (1, -1)]
            rows.append([v, name, f"({best[0]:+d}, {best[1]:+d}, {best[2]:+d})", f"{rk_all} of {int(rec.sum())}", f"{rk_near} of 27", f"{sum(s[n] > s[r0] for n in nb6)} of 6"])
        pp = zo[v]["pp_diff_ob_cv5"]
        nb = [(ax, si, int(t.rows((sg * L.E[ax])[None])[0])) for ax in range(3) for si, sg in enumerate((1, -1))]
        leave = sum(pp[r0, ax, si] > 0.5 for ax, si, _ in nb)
        back = sum(pp[rn, ax, 1 - si] > 0.5 for ax, si, rn in nb)
        rows2.append([v, f"{leave} of 6", f"{back} of 6"])
        R = z[f"cross2|d|cv5|50__{v}"]
        fin = R[:, 2:5].astype(int)
        u, c = np.unique(fin, axis=0, return_counts=True)
        o = np.argsort(-c)[:4]
        land = np.abs(R[:, 5:8].astype(int)).max(1)
        rows3.append([v, len(R), L.pct((R[:, 0] == 0).mean()), "; ".join(f"({u[i][0]:+d}, {u[i][1]:+d}, {u[i][2]:+d}) {L.pct(c[i] / len(R), 0)}" for i in o), L.pct((land == 0).mean()), L.pct((land <= 1).mean()), L.pct(R[:, 11].mean())])
    body = ("vol_14, vol_16 and vol_17 are 10 of the 12 missing points. This section only describes them (vol_21 and the healthy vol_15 are shown for comparison). Positions are (focus, stigmator x, stigmator y) in lattice steps from the labelled optimum.\n\n"
            "**Where the clean scores peak:**\n\n")
    body += L.md_table(["Volume", "Score", "Position of the highest score in the recorded lattice", "Rank of the labelled optimum, all recorded frames", "Rank among the 27 frames within one step", "Neighbours (of six) that score higher than the optimum"], rows)
    body += "\n**The order-blind ranker at the optimum:**\n\n"
    body += L.md_table(["Volume", "Neighbours the ranker would move to from the optimum (should be 0)", "Neighbours from which it would move back to the optimum (should be 6)"], rows2)
    body += "\n**Where the recommended controller ends up** (difference-only jump, sharper AND order-blind ranker, stencil second opinion; 5 folds):\n\n"
    body += L.md_table(["Volume", "Episodes", "Exact success", "Most common final positions (share of episodes)", "Jump lands exactly", "Jump lands within 1 step", "Episodes that imaged the optimum at some point"], rows3)
    body += ("\n**How to read it.** If nearly all episodes of a volume end on the same position next to the optimum, the controller is consistent and the images simply look best there: either the label is one step off the best-looking frame, or drift has changed the frames since the optimum was recorded (it was the first frame). "
             "Neither can be fixed by a better search. If the final positions are scattered, the problem is the jump or the comparison, and better models could help.\n")
    body += "\n**Sharpness along the focus axis through the optimum** (stigmators at the optimum; value minus the value at the optimum, so the optimum is 0.000 and a positive number means that frame scores higher):\n\n"
    rows = []
    for v in VOLS:
        t = env.table(v)
        h = int(t.half[0])
        r0 = int(t.rows(np.zeros((1, 3), int))[0])
        vals = {zz: float(t.F[int(t.rows(np.array([[zz, 0, 0]]))[0]), L.LV] - t.F[r0, L.LV]) for zz in range(-h, h + 1)}
        rows.append([v] + [f"{vals[zz]:+.3f}" if zz in vals else "" for zz in range(-5, 6)])
    body += L.md_table(["Volume"] + [f"focus {zz:+d}" for zz in range(-5, 6)], rows)
    body += "\n**Where the difference-only jump lands on the focus axis** (landing focus minus the optimum, share of episodes; 5 folds):\n\n"
    rows = []
    U = L.s1_load("cv5", "cross2", "diffonly")
    for v in VOLS:
        land, ok = L.landing(v, U[v])
        e = land[ok][:, 0]
        rows.append([v] + [L.pct((e == k).mean(), 0) for k in range(-3, 4)] + [L.pct((np.abs(e) > 3).mean(), 0), f"{e.mean():+.2f}"])
    body += L.md_table(["Volume"] + [f"{k:+d}" for k in range(-3, 4)] + ["beyond ±3", "mean error (steps)"], rows)
    body += "\nA jump that lands on a second peak of the sharpness profile, rather than scattered around the optimum, is following what the images look like.\n"
    L.write_section(JOB, 1, "The three failing volumes (J23)", body)


if __name__ == "__main__":
    main()
