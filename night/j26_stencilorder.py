"""J26 (PLAN step 6c): does the stencil second opinion read recording order?

The stencil cannot be trained order-blind (a centre and its six neighbours always span two shells), so two other tests:

 1. Direct order test at fixed distance.  Take positions exactly one step off on a knob.  Where the centre and both of
    its neighbours on that knob lie in one acquisition shell, recording order says nothing about distance, so a model
    that reads order would be right when the closer neighbour was recorded earlier and wrong when it was recorded later.
 2. Swap only the stencil's training set and score end to end (jump and order-blind ranker unchanged, days held out):
      sten_all       every volume not recorded on the test volume's day (the stencil in "new_stencil")
      sten_raster    raster-ordered volumes only (vol_01 to 13; for those, the other raster day): cannot learn shell order
      sten_shell13_k 13 random shell-ordered volumes not from the test day (same size as the raster set; 3 draws)

Episodes are saved in out/j26_stencilorder/R.npz under score.py's key layout.  Score with score.py, not from here.
About 3 minutes on 8 cores.
"""
import time
import numpy as np
import nlib as L
from nlib import env, E
import j16_stencil2 as J
import j16b_stencil3 as JB
import j19_order as O
import j22_final as F
import score as SC

JOB = "j26_stencilorder"
RA, SH = [f"vol_{i:02d}" for i in range(1, 14)], [f"vol_{i:02d}" for i in range(14, 41)]
NDRAW = 3
VARIANTS = ["sten_all", "sten_raster"] + [f"sten_shell13_{k}" for k in range(NDRAW)]
LABEL = {"sten_all": "All volumes from other days (current stencil)", "sten_raster": "Raster-ordered volumes only", "sten_shell13": "13 shell-ordered volumes (3 draws pooled)"}
BUDGETS = (50, 25)
CFG = next(f for f in F.FINS if f[0] == "b")[2]


def fit_tasks():
    tasks = []
    for d, tr, va in L.splits("lso"):
        tasks.append(("sten_all", d, tr, va))
        if d in ("03-29", "04-03"):
            tasks.append(("sten_raster", d, [v for v in RA if v not in va], va))
        pool = [v for v in SH if v not in va]
        for k in range(NDRAW):
            rng = np.random.default_rng(1000 * k + sorted(L.DATES).index(d))
            tasks.append((f"sten_shell13_{k}", d, sorted(rng.choice(pool, 13, replace=False).tolist()), va))
    tasks.append(("sten_raster", "shell", RA, SH))
    return [(var, name, tr, va, "reg2", ax) for var, name, tr, va in tasks for ax in range(3)]


def ep_task(task):
    v, preds = task
    starts = env.table(v).starts()
    aux = L.load_aux("lso", "clean", v)
    aux["pp_rank"] = np.load(L.OUT / "j20_orderblind" / f"crit_{v}.npz")["pp_diff_ob_lso"].astype(float)
    V = L.Vol(v, aux)
    U = L.s1_load("lso", "cross2", "diffonly")[v]
    out = {}
    for name in ["ring"] + VARIANTS:
        for ms in BUDGETS:
            out[f"{name}|lso|{ms}"] = np.array([F.run_ep(V, s, U[i], preds.get(name), L.PATTERNS["cross2"], CFG, name != "ring", ms)
                                                for i, s in enumerate(starts)], np.int16)
    return v, out


def order_rows(v, preds):
    """Per (centre, knob) rows for the direct test: one record per stencil variant. Centres within 2 steps, all six neighbours recorded."""
    t, X, ok, rec = J.feats(v)
    acq = O.acq_index(v)
    c = t.off
    m = rec & (np.abs(c).max(1) <= 2)
    out = []
    for ax in range(3):
        a = c[m, ax]
        other = np.abs(np.delete(c[m], ax, 1)).max(1)
        rp, rn = t.rows(c[m] + E[ax]), t.rows(c[m] - E[ax])
        plus_earlier = acq[rp] < acq[rn]                         # the +1 neighbour was recorded before the -1 neighbour
        same_shell = other >= np.abs(a) + 1                      # centre and both neighbours on this knob lie in one shell
        closer_earlier = np.where(a > 0, ~plus_earlier, plus_earlier)   # one step off: the closer neighbour is the one toward 0
        out.append((np.flatnonzero(m), np.full(m.sum(), ax), a, same_shell, closer_earlier, plus_earlier))
    rows, ax, a, same, ce, pe = [np.concatenate([o[k] for o in out]) for k in range(6)]
    P = {n: preds[n][rows, ax] for n in VARIANTS}
    whole = {}
    d = np.abs(c).max(1)
    for n in VARIANTS:
        h = np.rint(preds[n])
        whole[n] = (int((h[rec & (d == 0)] == 0).all(1).sum()), int((rec & (d == 0)).sum()),
                    int((h[rec & (d == 1)] == c[rec & (d == 1)]).all(1).sum()), int((rec & (d == 1)).sum()))
    return {"a": a, "same": same, "ce": ce, "pe": pe, "P": P, "whole": whole}


def pool(recs, key):
    """Pool the three shell13 draws into one variant."""
    if key != "sten_shell13":
        return [r["P"][key] for r in recs], 1
    return [np.concatenate([r["P"][f"sten_shell13_{k}"] for k in range(NDRAW)]) for r in recs], NDRAW


def order_table(recs_by_group):
    rows, js = [], {}
    f = lambda hit: f"{L.pct(hit.mean())} ({len(hit):,})" if len(hit) else "-"
    for gl, recs in recs_by_group.items():
        for key in ("sten_all", "sten_raster", "sten_shell13"):
            Ps, rep = pool(recs, key)
            cat = lambda k: np.concatenate([np.tile(r[k], rep) for r in recs])
            P, a, same, ce, pe = np.concatenate(Ps), cat("a"), cat("same"), cat("ce"), cat("pe")
            hit = np.rint(P) == a
            one, zero = np.abs(a) == 1, a == 0
            lean = np.where(pe, -P, P)                            # positive = prediction leans toward the earlier-recorded neighbour
            wk = [f"sten_shell13_{k}" for k in range(NDRAW)] if key == "sten_shell13" else [key]
            w = np.array([r["whole"][k] for r in recs for k in wk]).sum(0)
            rows.append([gl, LABEL[key], f(hit[one & same & ce]), f(hit[one & same & ~ce]), f(hit[one & ~same]), f(hit[zero & same]),
                         f"{lean[zero & same].mean():+.3f}", L.pct(w[0] / w[1]), L.pct(w[2] / w[3])])
            js[f"{gl}|{key}"] = {"one_same_closer_earlier": float(hit[one & same & ce].mean()), "one_same_closer_later": float(hit[one & same & ~ce].mean()),
                                 "one_cross": float(hit[one & ~same].mean()), "zero_same": float(hit[zero & same].mean()), "lean_to_earlier": float(lean[zero & same].mean()),
                                 "stay_at_optimum": float(w[0] / w[1]), "point_from_one_step": float(w[2] / w[3]), "n_same_ce": int((one & same & ce).sum()), "n_same_cl": int((one & same & ~ce).sum())}
    head = ["Test volumes", "Stencil trained on", "One step off, one shell: right when the closer neighbour was recorded EARLIER (cases)", "... recorded LATER (cases)",
            "One step off, neighbours in different shells: right", "On the knob's optimum, one shell: says stay", "Lean toward the earlier neighbour (steps)",
            "At the optimum: says stay on all three knobs", "One step away: points exactly to the optimum"]
    return L.md_table(head, rows), js


def main():
    t0 = time.time()
    print(f"[j26] step 1/4: fit stencil models ({len(fit_tasks())} small fits), estimate 1 to 2 min", flush=True)
    preds = {}
    for var, mk, ax, out, n in L.pmap(JB.fit_task, fit_tasks(), max(1, L.ncpu() - 1), "j26 stencil fits"):
        for v, p in out.items():
            preds.setdefault(v, {}).setdefault(var, np.full((len(p), 3), np.nan))[:, ax] = p
    assert all(set(preds[v]) == set(VARIANTS) for v in env.ALL_VOLS)

    print(f"[j26] step 2/4: replay episodes, 40 volumes x 6 controllers x 2 budgets, estimate 1 to 2 min ({time.time() - t0:.0f}s so far)", flush=True)
    res = {}
    for v, d in L.pmap(ep_task, [(v, preds[v]) for v in env.ALL_VOLS], max(1, L.ncpu() - 1), "j26 episodes"):
        for k, R in d.items():
            res.setdefault(k, {})[v] = R
    (L.OUT / JOB).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(L.OUT / JOB / "R.npz", **{f"{k}__{v}": R for k, dct in res.items() for v, R in dct.items()})
    z = np.load(L.OUT / "j22_final" / "R.npz")
    same = {n: all((res[f"{n}|lso|50"][v] == z[f"cross2|{fk}|lso|50__{v}"]).all() for v in env.ALL_VOLS) for n, fk in (("ring", "b"), ("sten_all", "d"))}
    print(f"[j26] check against saved overnight episodes: ring identical {same['ring']}, current stencil identical {same['sten_all']}", flush=True)

    print(f"[j26] step 3/4: direct order test on the choosing-day volumes ({time.time() - t0:.0f}s so far)", flush=True)
    choose = SC.vols_of(SC.CHOOSING_DAYS)
    groups = {"Shell-ordered (choosing days)": [v for v in choose if v in SH], "Raster-ordered (choosing days)": [v for v in choose if v in RA]}
    pr = L.Prog(len(choose), "j26 order test")
    recs = {}
    for gl, vs in groups.items():
        for v in vs:
            recs.setdefault(gl, []).append(order_rows(v, preds[v])); pr.tick(v)
    table, js = order_table(recs)

    print(f"[j26] step 4/4: write section ({time.time() - t0:.0f}s so far)", flush=True)
    body = ("**Question.** Does the stencil second opinion gain from recording order in the shell-ordered volumes? It cannot be trained order-blind. "
            "**Direct test.** Positions within 2 steps of the optimum whose six neighbours are recorded frames, choosing-day volumes only, each scored by a model that held its day out. "
            "For a knob that is exactly one step off, the prediction is right if it rounds to that one step. \"One shell\" means the centre and both neighbours on that knob were recorded in the same shell, "
            "so recording order carries no distance information there. A model that reads order would be right far more often in the EARLIER column than in the LATER column.\n\n" + table +
            "\nEnd-to-end scores for the same stencils come from `score.py` (file `out/j26_stencilorder/R.npz`, names `ring`, `sten_all`, `sten_raster`, `sten_shell13_0` to `_2`).\n")
    L.save_json(JOB, "summary.json", {"order_test": js, "identical_to_saved": same})
    L.write_section(JOB, 1, "Stencil: direct order test and raster-only training (J26, plan step 6c)", body)
    print("\n" + table)
    print(f"[j26] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
