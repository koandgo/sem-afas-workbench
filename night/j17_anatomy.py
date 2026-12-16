"""J17 what is left: anatomy of the remaining failures of the candidate controllers (reads J14's stored episodes)."""
import numpy as np
import nlib as L
from nlib import env

JOB = "j17_anatomy"
NAMES = {"0": "A. Clean reference", "2": "C. Difference-only jump + sharper AND ranker", "8": "I. Difference-only jump + sharpness only + two diagonal tests"}


def main():
    z = np.load(L.OUT / "j14_best" / "R.npz")
    get = lambda k: {v: z[f"{k}__{v}"] for v in env.ALL_VOLS}
    body = "Where the remaining failures of three of tonight's controllers come from. All starts, 50-image budget.\n\n"
    for sch, lab in (("cv5", "5 folds"), ("lso", "whole days held out")):
        rows = []
        for k, nm in NAMES.items():
            R = get(f"{k}|{sch}")
            A = np.vstack(list(R.values()))
            fail = A[:, 0] != 0
            fe = np.abs(A[fail, 2:5])
            one = (fe.sum(1) == 1)
            diag = (fe.max(1) == 1) & (fe.sum(1) >= 2)
            far = fe.max(1) >= 2
            rows.append([nm, len(A), int(fail.sum()), L.pct(one.mean()), L.pct(diag.mean()), L.pct(far.mean()), L.pct(A[fail, 10].mean()), L.pct((A[fail, 0] == 3).mean()), L.pct((A[fail, 0] == 2).mean())])
        body += f"**Kind of failure ({lab}).** Shares are of the failed episodes.\n\n"
        body += L.md_table(["Controller", "Episodes", "Failed", "Stopped 1 step away on one knob", "Stopped 1 step away on two or three knobs (diagonal)", "Stopped 2 or more steps away", "Had imaged the optimum and left it", "Ran out of images", "Left the area"], rows) + "\n"
    for k, nm in NAMES.items():
        R = get(f"{k}|cv5"); Rl = get(f"{k}|lso")
        tot = sum(int((r[:, 0] != 0).sum()) for r in R.values())
        vs = sorted(env.ALL_VOLS, key=lambda v: -(R[v][:, 0] != 0).sum())[:10]
        body += f"**Ten volumes with the most failures: {nm}** ({tot} failures in total, 5 folds).\n\n"
        cum, rows = 0, []
        for v in vs:
            n = int((R[v][:, 0] != 0).sum()); cum += n
            rows.append([v, L.DATE_OF[v], len(R[v]), L.pct((R[v][:, 0] == 0).mean()), L.pct((Rl[v][:, 0] == 0).mean()), n, L.pct(n / max(tot, 1)), L.pct(cum / max(tot, 1))])
        body += L.md_table(["Volume", "Acquisition day", "Episodes", "Exact success (5 folds)", "Exact success (day held out)", "Failures", "Share of all failures", "Running share"], rows) + "\n"
    R = get("2|cv5"); A = np.vstack(list(R.values()))
    st = np.vstack([env.table(v).starts() for v in env.ALL_VOLS]); sd = np.abs(st).max(1)
    body += "**Candidate C by true start distance** (largest offset on any knob; not known to the controller):\n\n"
    body += L.md_table(["Start distance", "Episodes", "Exact success", "Mean images", "Median images", "90th percentile images"],
                       [[d, int((sd == d).sum()), L.pct((A[sd == d, 0] == 0).mean()), f"{A[sd == d, 1].mean():.1f}", int(np.median(A[sd == d, 1])), int(np.percentile(A[sd == d, 1], 90))] for d in range(0, 6) if (sd == d).any()])
    s = A[:, 1]
    body += f"\n**Candidate C, images per episode:** median {int(np.median(s))}, 90th percentile {int(np.percentile(s, 90))}, maximum {int(s.max())}; " + ", ".join(f"{L.pct((s <= b).mean())} of episodes finish within {b} images" for b in (14, 15, 17, 20, 25, 30)) + ".\n"
    ok = A[:, 0] == 0
    land_ok = np.abs(A[:, 5:8]).max(1) == 0
    body += f"\n**Cost of confirming.** In candidate C the jump lands exactly in {L.pct(land_ok.mean())} of episodes; those episodes still use {A[land_ok, 1].mean():.1f} images on average (8 to land, the rest to confirm), and {L.pct(ok[land_ok].mean())} of them end in success. Episodes that land 1 step off use {A[np.abs(A[:, 5:8]).max(1) == 1, 1].mean():.1f} images and succeed {L.pct(ok[np.abs(A[:, 5:8]).max(1) == 1].mean())} of the time.\n"
    L.write_section(JOB, 1, "What is left: anatomy of the remaining failures (J17)", body)


if __name__ == "__main__":
    main()
