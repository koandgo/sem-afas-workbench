"""J28: swap the finisher's sharpness score for the RL baseline's sharpness measures.

Our ring accepts a neighbour only if it is "sharper" (and the ranker agrees). "Sharper" has meant log normalised
variance (feature 133). The benchmark's RL agent instead observes two scalars (sem_fastgym/features.py):
    steer_lmin_s2   weakest-direction gradient energy (smaller eigenvalue of the Sobel structure tensor, sigma 2 px)
    polar_total     summed Fourier magnitude in the annulus 6 <= |k| <= 63, after a 7x7 median filter and a Hann window
Here only that score is swapped. The jump, the ranker, the stencil and every threshold stay as in j22_final.

Scores tried (crit name: meaning):
    lv        log normalised variance: the current one; must reproduce the saved j22 episodes exactly
    lmin      steer_lmin_s2
    polar     polar_total
    lmin_n    steer_lmin_s2 / mean^2     gain-normalised controls: the two RL measures grow with image brightness,
    polar_n   polar_total / mean         which SCORING.md does not allow a controller to use (QUIRKS.md)

Controllers: "new" (j22 finish b) and "new_stencil" (finish d), six probes, days held out and 5 folds, 50 and 25 steps.
Saved in out/j28_rlsharp/R.npz under score.py's key layout as  new_<crit>  and  newsten_<crit>.  Score with score.py.

Steps: 1 measure tables (needs the SEM-FASTGym dataset, about 3 min on 16 threads; skipped if already saved)
       2 stencil models (about 1 min)   3 episodes (about 2 min)
"""
import itertools
import os
import sys
import time
import numpy as np
import nlib as L
from nlib import env
import j16b_stencil3 as JB
import j22_final as F
import score as SC

JOB = "j28_rlsharp"
CRITS = ["lv", "lmin", "polar", "lmin_n", "polar_n"]
FINS = {"new": "b", "newsten": "d"}
SCHEMES = {"lso": (50, 25), "cv5": (50, 25)}
T0 = time.time()


def say(k, msg):
    print(f"[j28 step {k}/3] {msg}  (total elapsed {time.time() - T0:.0f}s)", flush=True)


def crit_file(v):
    return L.OUT / JOB / f"crit_{v}.npz"


def build_task(v):
    """RL sharpness measures for every table row of one volume, rendered exactly as build_table.py renders them."""
    from sem_fastgym import SEMSimulator
    from sem_fastgym.features import extract_observation
    t = env.table(v)
    sim = SEMSimulator(env.DATA, volume_id=v, open_world_margin=env.MARGIN)
    sim.reset(volume_id=v, start=(0, 0, 0))
    half = tuple(int(h) for h in sim._grid_images.half)
    offs = np.array(list(itertools.product(*[range(-h - env.MARGIN, h + env.MARGIN + 1) for h in half])), int)
    assert np.array_equal(offs, t.off), f"{v}: lattice order differs from the feature table"
    M = np.empty((len(offs), 2))
    for i, o in enumerate(offs):
        M[i] = extract_observation(sim._render_at(tuple(int(c) for c in o)))
    np.savez(crit_file(v), steer_lmin_s2=M[:, 0], polar_total=M[:, 1])
    return v


def crits(v):
    z, t = np.load(crit_file(v)), env.table(v)
    lmin, polar = np.log(np.maximum(z["steer_lmin_s2"], 1e-12)), np.log(np.maximum(z["polar_total"], 1e-12))
    lmean = np.log(np.maximum(t.F[:, 134].astype(float) * 255.0, 1e-6))        # feature 134 = mean grey level / 255
    lvar = t.F[:, L.LV].astype(float) + 2 * lmean                               # log variance (feature 133 = log(var / mean^2))
    return {"lmin": lmin, "polar": polar, "lmin_n": lmin - 2 * lmean, "polar_n": polar - lmean,
            "lmin_v": lmin - lvar, "polar_v": polar - 0.5 * lvar,            # contrast-normalised: unchanged by gain AND by offset (J30)
            **{f"lmin_lo{k}": lmin - _lowpow(t.F, k) for k in (2, 4)}, "polar_lo4": polar - 0.5 * _lowpow(t.F, 4)}


def _lowpow(Fm, k):
    """Log power in the k coarsest spectrum rings (0.008 to about 0.012 / 0.018 cycles per pixel, features 0..k-1), with the
    noise normalisation of feat.py undone (log noise = f135 + f136 - const). Scales with gain^2, ignores an offset, and
    changes little with focus because blur of a few pixels does not reach periods of 55 pixels and more."""
    Fm = Fm.astype(float)
    return np.log(np.exp(Fm[:, :k]).mean(1)) + Fm[:, 135] + Fm[:, 136]


def ep_task(task):
    v, preds = task
    starts = env.table(v).starts()
    zo = np.load(L.OUT / "j20_orderblind" / f"crit_{v}.npz")
    C = crits(v)
    out = {}
    for sch, budgets in SCHEMES.items():
        aux = L.load_aux(sch, "clean", v)
        aux["pp_rank"] = zo[f"pp_diff_ob_{sch}"].astype(float)
        V = L.Vol(v, aux, C)
        U = L.s1_load(sch, "cross2", "diffonly")[v]
        for c in CRITS:
            for name, fk in FINS.items():
                cfg = {**next(f for f in F.FINS if f[0] == fk)[2], "crit": c}
                for ms in budgets:
                    out[f"{name}_{c}|{sch}|{ms}"] = np.array([F.run_ep(V, s, U[i], preds[sch], L.PATTERNS["cross2"], cfg, fk == "d", ms)
                                                              for i, s in enumerate(starts)], np.int16)
    return v, out


def main():
    (L.OUT / JOB).mkdir(parents=True, exist_ok=True)
    nw = max(1, L.ncpu() - 2)
    todo = [v for v in env.ALL_VOLS if not crit_file(v).exists()]
    say(1, f"measure tables: {len(todo)} of 40 volumes to build on {nw} workers")
    if todo:
        sys.path.insert(0, str(env.REPO))
        L.pmap(build_task, sorted(todo, key=lambda v: -len(env.table(v).off)), nw, "measure tables")

    say(2, "stencil models (36 fits)")
    tasks = [(sch, name, tr, va, "reg2", ax) for sch in SCHEMES for name, tr, va in L.splits(sch) for ax in range(3)]
    preds = {}
    for sch, mk, ax, out, n in L.pmap(JB.fit_task, tasks, min(nw, 12), "stencil models"):
        for v, p in out.items():
            preds.setdefault(v, {}).setdefault(sch, np.full((len(p), 3), np.nan))[:, ax] = p

    say(3, f"episodes: {len(CRITS)} scores x 2 controllers x 2 hold-outs x 2 budgets on 40 volumes")
    res = {}
    for v, d in L.pmap(ep_task, [(v, preds[v]) for v in env.ALL_VOLS], nw, "episodes"):
        for k, R in d.items():
            res.setdefault(k, {})[v] = R
    np.savez_compressed(L.OUT / JOB / "R.npz", **{f"{k}__{v}": R for k, dct in res.items() for v, R in dct.items()})

    # the lv arm must be the saved j22 controller, episode for episode
    z = np.load(L.OUT / "j22_final" / "R.npz")
    bad = []
    for name, fk in FINS.items():
        for sch, bs in SCHEMES.items():
            for ms in bs:
                bad += [v for v in env.ALL_VOLS if not np.array_equal(res[f"{name}_lv|{sch}|{ms}"][v], z[f"cross2|{fk}|{sch}|{ms}__{v}"])]
    print("CHECK lv arm reproduces j22_final:", "IDENTICAL" if not bad else f"DIFFERS in {len(bad)} arrays, e.g. {bad[:3]}", flush=True)

    ch = SC.vols_of(SC.CHOOSING_DAYS)                    # scoring days stay hidden, as SCORING.md requires
    g = lambda k: L.summ({v: res[k][v] for v in ch})
    rows = []
    for name in FINS:
        for c in CRITS:
            r = [f"{name}_{c}"]
            for sch in SCHEMES:
                s = g(f"{name}_{c}|{sch}|50")
                r += [L.pct(s["exact"]), f"{s['images']:.2f}", L.pct(g(f"{name}_{c}|{sch}|25")["exact"])]
            rows.append(r)
    print("\nQuick view, choosing days only (use score.py for anything quoted):\n")
    print(L.md_table(["Controller", "Days held out", "steps", "at 25", "5 folds", "steps", "at 25"], rows))
    say(3, "done")


if __name__ == "__main__":
    main()
