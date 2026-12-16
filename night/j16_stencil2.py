"""J16 second stencil.  The ring finish compares the landing with each neighbour one at a time.  Here a model looks at
the landing and ALL SIX of its one-step neighbours together (as differences from the landing) and predicts the remaining
offset on every axis: the same idea as the first jump, one step out instead of two.  Clean inputs: feature differences
only.  Training uses only positions whose six neighbours are recorded frames (no synthetic margin frames)."""
import sys
import numpy as np
import nlib as L
from nlib import env, E

JOB = "j16_stencil2"
CRITF = str(L.OUT / "j06_ranker" / "crit_{v}.npz")
NB = [tuple(int(c) for c in sg * E[ax]) for ax in range(3) for sg in (1, -1)]
RK = {"fin": "ring", "crit": "lv", "pair": "pp_rank", "thr": 0.2, "need_sharper": True}
SMOKE = "--smoke" in sys.argv
IT = 20 if SMOKE else 200


def feats(v):
    t = env.table(v)
    nb = np.stack([t.rows(t.off + np.array(d)) for d in NB], 1)                # (N, 6) rows of the six neighbours, -1 = outside
    ok = (nb >= 0).all(1)
    X = np.full((len(t.off), 6 * len(L.DIFF)), np.nan, np.float32)
    c = t.F[ok][:, L.DIFF]
    X[ok] = np.hstack([t.F[nb[ok, k]][:, L.DIFF] - c for k in range(6)])
    rec = t.recorded & ok
    rec[ok] &= t.recorded[nb[ok]].all(1)                                       # centre and all six neighbours are recorded frames
    return t, X, ok, rec


def fit_task(task):
    scheme, name, tr, va, near, ax = task
    Xs, ys = [], []
    for v in tr:
        t, X, ok, rec = feats(v)
        m = rec & ((np.abs(t.off).max(1) <= 2) if near else True)
        Xs.append(X[m]); ys.append(t.off[m, ax])
    m = L.hgb_reg(IT).fit(np.vstack(Xs), np.concatenate(ys).astype(np.float32))
    out = {}
    for v in va:
        t, X, ok, rec = feats(v)
        p = np.full(len(X), np.nan)
        p[ok] = m.predict(X[ok])
        out[v] = p
    return scheme, near, ax, out, sum(len(x) for x in Xs)


def stencil(ep, b, hint, P):
    """Image the six neighbours of b (hint order). Returns the predicted offset of b (3,) or None if the budget ran out."""
    order = np.argsort(-np.abs(hint))
    seq = [(ax, 1 if hint[ax] >= 0 else -1) for ax in order] + [(ax, -1 if hint[ax] >= 0 else 1) for ax in order]
    for ax, sg in seq:
        p = (b[0] + sg * int(E[ax][0]), b[1] + sg * int(E[ax][1]), b[2] + sg * int(E[ax][2]))
        if p not in ep.imgs:
            if ep.left <= 1:
                return None
            ep.move(p)
    return P[ep.imgs[b]]


def run_ep(V, s, u, P, proc, ms):
    ep = L.Ep(V, s, ms)
    land, hop = (99, 99, 99), (99, 99, 99)
    try:
        for p in L.PATTERNS["cross2"]:
            ep.move(L.ep_start0(s, p))
        c = tuple(int(q) for q in (np.asarray(s) - np.rint(u)).astype(int))
        land = c
        ep.look(c)
        hint = (-u) - (np.array(c) - np.asarray(s))
        b = c
        for rnd in range(3 if proc == "iter" else 1):
            r = stencil(ep, b, hint, P)
            if r is None or np.isnan(r).any():
                break
            h = np.rint(r).astype(int)
            hint = -(r - h)
            if rnd == 0:
                hop = tuple(int(x) for x in np.array(b) - h)
            if not h.any():
                if proc in ("stop", "iter", "stop0_ring"):
                    L._finalize(ep, b); raise L.Done
                break
            if ep.left <= 1:
                break
            b = tuple(int(x) for x in np.array(b) - h)
            ep.look(b)
        if proc in ("ring", "stop0_ring") and ep.left > 1:
            L.ring(ep, b, hint, RK)
        else:
            L._finalize(ep, b)
    except L.Done:
        pass
    ep.stop()
    return (L.OUTC[ep.outcome], ep.steps, *ep.abs, *land, *hop, int(ep.opt_imaged))


PROCS = [("stop", "Stencil, one corrective move, stop"), ("iter", "Stencil, move, repeat the stencil until it predicts no move (at most 3 rounds), stop"),
         ("stop0_ring", "Stencil; stop if it predicts no move, else move and run the ranker ring"), ("ring", "Stencil, move, then always run the ranker ring")]


def ep_task(task):
    v, cfgs, preds = task
    t = env.table(v)
    starts = t.starts()
    z = np.load(CRITF.format(v=v))
    out = {}
    for name, sch, near, proc, ms in cfgs:
        V = L.Vol(v, {"pp_rank": z["pp_rank" if sch == "cv5" else "pp_ranklso"].astype(float)})
        U = L.s1_load(sch, "cross2", "diffonly")[v]
        P = preds[(sch, near)]
        R = np.zeros((len(starts), 12), np.int16)
        for i, s in enumerate(starts):
            R[i] = run_ep(V, s, U[i], P, proc, ms)
        out[name] = R
    return v, out


def main():
    tasks = [(sch, name, tr, va, near, ax) for sch in ("cv5", "lso") for name, tr, va in L.splits(sch) for near in (False, True) for ax in range(3)]
    if SMOKE:
        tasks = [t for t in tasks if t[0] == "cv5"][:6]
    preds, ntr = {}, {}
    for sch, near, ax, out, n in L.pmap(fit_task, tasks, 8, "stencil models"):
        ntr[(sch, near)] = n
        for v, p in out.items():
            preds.setdefault(v, {}).setdefault((sch, near), np.full((len(p), 3), np.nan))[:, ax] = p
    L.s1_run("cv5", ["cross2"], ["diffonly"]); L.s1_run("lso", ["cross2"], ["diffonly"])
    vols = sorted(preds) if SMOKE else env.ALL_VOLS
    schs = ("cv5",) if SMOKE else ("cv5", "lso")
    cfgs = [(f"{proc}|{int(near)}|{sch}|{ms}", sch, near, proc, ms) for proc, _ in PROCS for near in (False, True) for sch in schs for ms in ((50,) if sch == "lso" else (50, 20, 15))]
    res = {}
    for v, d in L.pmap(ep_task, [(v, cfgs, preds[v]) for v in vols], 12, "stencil episodes"):
        for k, R in d.items():
            res.setdefault(k, {})[v] = R
    ref = L.replay([("C|cv5", "cv5", "cross2", "diffonly", "", "clean", RK, 50), ("C|lso", "lso", "cross2", "diffonly", "", "clean", {**RK, "pair": "pp_ranklso"}, 50),
                    ("C|cv5|20", "cv5", "cross2", "diffonly", "", "clean", RK, 20), ("C|cv5|15", "cv5", "cross2", "diffonly", "", "clean", RK, 15)], critf=CRITF, tag="reference ring")
    ref = {k: {v: R for v, R in d.items() if v in vols} for k, d in ref.items()}
    S = {k: L.summ(v) for k, v in {**res, **ref}.items()}
    L.save_json(JOB, "summary.json", S)

    # how good is the stencil's first correction, by how far off the landing was
    rows = []
    for near in (False, True):
        A = np.vstack([res[f"stop|{int(near)}|cv5|50"][v] for v in vols])
        e0, e1 = np.abs(A[:, 5:8]).max(1), np.abs(A[:, 8:11]).max(1)
        okm = e0 < 50
        for lab, m in (("landed exactly", e0 == 0), ("landed 1 step off", e0 == 1), ("landed 2 or more steps off", (e0 >= 2) & okm), ("all landings", okm)):
            rows.append(["all positions with recorded neighbours" if not near else "positions within 2 steps of the optimum", lab, int(m.sum()), L.pct((e1[m] == 0).mean()), L.pct((e1[m] <= 1).mean())])
    body = ("**Question.** The ring finish looks at the landing and one neighbour at a time. Can one model that sees the landing and all six neighbours together decide better, and so stop sooner? "
            "The model gets the six neighbour-minus-landing feature differences (nothing about a single image on its own) and predicts the remaining offset on each axis. "
            "It is trained only on positions whose six neighbours are recorded frames, never on synthetic margin frames. The first jump is the difference-only jump. "
            f"Training rows per model: about {ntr.get(('cv5', False), 0)} (all positions) or {ntr.get(('cv5', True), 0)} (positions within 2 steps of the optimum).\n\n"
            "**How often the position after the stencil's correction is the optimum** (5 folds):\n\n")
    body += L.md_table(["Stencil model trained on", "Landing", "Episodes", "Exactly at the optimum after the correction", "Within 1 step after"], rows)
    body += "\n**End to end.** The reference is tonight's ranker ring with the same jump (candidate C). A stencil episode costs 8 images to the landing, 6 for the neighbours, and 1 to move to the final position.\n\n"
    rows = []

    def row(lab, a, l, b20, b15):
        d = L.boot_diff({**res, **ref}[a], ref["C|cv5"])
        return [lab, f"{L.pct(S[a]['exact'])} / {S[a]['images']:.2f}", f"{L.pct(S[l]['exact'])} / {S[l]['images']:.2f}" if l in S else "-", L.pct(S[a]["weak8"]), L.pct(S[a]["other32"]), L.pct(S[b20]["exact"]), L.pct(S[b15]["exact"]),
                "reference" if a == "C|cv5" else f"{100 * d[0]:+.1f} ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})", f"{d[3]:+.2f}"]
    rows.append(row("Reference: ranker ring (candidate C)", "C|cv5", "C|lso", "C|cv5|20", "C|cv5|15"))
    for near in (False, True):
        for proc, lab in PROCS:
            k = f"{proc}|{int(near)}"
            rows.append(row(lab + (" [model trained near the optimum]" if near else " [model trained on all positions]"), f"{k}|cv5|50", f"{k}|lso|50", f"{k}|cv5|20", f"{k}|cv5|15"))
    body += L.md_table(["Finish", "Exact success / mean images (5 folds)", "Exact success / mean images (days held out)", "Weak 8", "Other 32", "Exact at 20 images", "Exact at 15 images", "Change vs reference, points (95% interval)", "Images change"], rows)
    body += "\nPer-volume exact success, weak volumes (5 folds): " + "; ".join(f"{v}: ring {L.pct(S['C|cv5']['per_volume'][v], 0)}, stencil-stop {L.pct(S['stop|0|cv5|50']['per_volume'][v], 0)}, stencil+ring {L.pct(S['ring|0|cv5|50']['per_volume'][v], 0)}" for v in L.WEAK8 if v in vols) + ".\n"
    body += "\nNot tested: a stencil model that also sees the six jump probes; choosing between stencil and ring per episode; a stencil with diagonal neighbours.\n"
    L.write_section(JOB, 4, "A second stencil: all six neighbours judged together (J16)", body)


if __name__ == "__main__":
    main()
