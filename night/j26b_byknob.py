"""J26b: the J26 direct order test split by knob (choosing-day, shell-ordered volumes).

Within one shell the recording order on the focus knob is tied to the sign of the offset (the +1 neighbour is recorded
later in 86% of cases), so on focus "closer neighbour recorded earlier" mostly means "offset is positive". The two
stigmator knobs are balanced (about 50%), so only they give a clean test. Refits two stencils and saves their
predictions in out/j26_stencilorder/preds.npz. About 5 minutes on 8 cores.
"""
import numpy as np
import nlib as L
from nlib import env, E
import j16_stencil2 as J
import j16b_stencil3 as JB
import j19_order as O
import j26_stencilorder as S
import score as SC

KNOB = ["focus", "stigmator x", "stigmator y"]
VARS = ["sten_all", "sten_raster"]


def main():
    tasks = [t for t in S.fit_tasks() if t[0] in VARS]
    print(f"[j26b] step 1/2: {len(tasks)} fits, estimate 5 min", flush=True)
    preds = {}
    for var, mk, ax, out, n in L.pmap(JB.fit_task, tasks, max(1, L.ncpu() - 1), "j26b fits"):
        for v, p in out.items():
            preds.setdefault(v, {}).setdefault(var, np.full((len(p), 3), np.nan))[:, ax] = p
    np.savez_compressed(L.OUT / S.JOB / "preds.npz", **{f"{var}__{v}": preds[v][var] for v in preds for var in VARS})
    print("[j26b] step 2/2: per-knob table", flush=True)
    vols = [v for v in SC.vols_of(SC.CHOOSING_DAYS) if v in S.SH]
    acc = {}
    for v in vols:
        t, X, ok, rec = J.feats(v)
        acq, c = O.acq_index(v), t.off
        m = rec & (np.abs(c).max(1) <= 2)
        for ax in range(3):
            a = c[m, ax]
            same = np.abs(np.delete(c[m], ax, 1)).max(1) >= np.abs(a) + 1
            pe = acq[t.rows(c[m] + E[ax])] < acq[t.rows(c[m] - E[ax])]
            ce = np.where(a > 0, ~pe, pe)
            one = np.abs(a) == 1
            for var in VARS:
                hit = np.rint(preds[v][var][m, ax]) == a
                for k, sel in (("early", one & same & ce), ("late", one & same & ~ce), ("pos_early", one & same & ce & (a > 0)), ("pos_late", one & same & ~ce & (a > 0)),
                               ("neg_early", one & same & ce & (a < 0)), ("neg_late", one & same & ~ce & (a < 0)), ("x_pos", one & ~same & (a > 0)), ("x_neg", one & ~same & (a < 0))):
                    acc.setdefault((var, ax, k), []).append(hit[sel])
    f = lambda var, ax, k: (lambda h: f"{L.pct(h.mean())} ({len(h)})" if len(h) else "-")(np.concatenate(acc[(var, ax, k)]))
    rows = [[S.LABEL[var], KNOB[ax]] + [f(var, ax, k) for k in ("early", "late", "pos_early", "pos_late", "neg_early", "neg_late", "x_pos", "x_neg")] for var in VARS for ax in range(3)]
    tab = L.md_table(["Stencil trained on", "Knob", "One shell: closer EARLIER", "One shell: closer LATER", "Offset +1, closer earlier", "Offset +1, closer later",
                      "Offset -1, closer earlier", "Offset -1, closer later", "Different shells, offset +1", "Different shells, offset -1"], rows)
    (L.OUT / S.JOB / "byknob.md").write_text(tab, encoding="utf-8")
    print("\n" + tab)


if __name__ == "__main__":
    main()
