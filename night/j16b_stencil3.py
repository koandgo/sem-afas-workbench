"""J16b second stencil, follow-up.  (1) Better stencil models: classifier instead of regression, wider training radius.
(2) An image-efficient way to use it: run the ranker ring first, and consult the stencil only where the ring wants to
stop (all six neighbours are already imaged there, so the second opinion is free unless it disagrees)."""
import sys
import numpy as np
import nlib as L
from nlib import env, E
import j16_stencil2 as J

JOB = "j16b_stencil3"
SMOKE = "--smoke" in sys.argv
IT = 20 if SMOKE else 200
RK = J.RK
MODELS = [("reg2", "regression, trained within 2 steps"), ("reg3", "regression, trained within 3 steps"), ("clf2", "classifier, trained within 2 steps"), ("clf3", "classifier, trained within 3 steps")]


def fit_task(task):
    scheme, name, tr, va, mk, ax = task
    rad, clf = int(mk[-1]), mk.startswith("clf")
    Xs, ys = [], []
    for v in tr:
        t, X, ok, rec = J.feats(v)
        m = rec & (np.abs(t.off).max(1) <= rad)
        Xs.append(X[m]); ys.append(t.off[m, ax])
    X, y = np.vstack(Xs), np.concatenate(ys)
    if clf:
        from sklearn.ensemble import HistGradientBoostingClassifier
        m = HistGradientBoostingClassifier(max_iter=IT, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(X, np.clip(y, -1, 1).astype(int))
        cls = list(m.classes_)

        def pred(A):
            pr = m.predict_proba(A)
            g = lambda c: pr[:, cls.index(c)] if c in cls else np.zeros(len(A))
            return np.array(cls)[pr.argmax(1)] + 0.3 * (g(1) - g(-1))          # whole part = decision, fraction = lean (used as hint)
    else:
        m = L.hgb_reg(IT).fit(X, y.astype(np.float32))
        pred = m.predict
    out = {}
    for v in va:
        t, Xv, ok, rec = J.feats(v)
        p = np.full(len(Xv), np.nan)
        p[ok] = pred(Xv[ok])
        out[v] = p
    return scheme, mk, ax, out, len(X)


PROCS = [("ring", "Stencil at the landing, move, then ranker ring"), ("ring_stencil", "Ranker ring first; stencil as a second opinion where the ring stops (at most 2 corrections)"),
         ("ring_stencil1", "Ranker ring first; stencil second opinion, corrections limited to 1 step per knob")]


def run_ep(V, s, u, P, proc, ms):
    ep = L.Ep(V, s, ms)
    land = (99, 99, 99)
    nfix = 0
    try:
        for p in L.PATTERNS["cross2"]:
            ep.move(L.ep_start0(s, p))
        c = tuple(int(q) for q in (np.asarray(s) - np.rint(u)).astype(int))
        land = c
        ep.look(c)
        hint = (-u) - (np.array(c) - np.asarray(s))
        b = c
        if proc == "ring":
            r = J.stencil(ep, b, hint, P)
            if r is not None and not np.isnan(r).any():
                h = np.rint(r).astype(int)
                hint = -(r - h)
                if h.any() and ep.left > 1:
                    b = tuple(int(x) for x in np.array(b) - h)
                    ep.look(b)
            if ep.left > 1:
                L.ring(ep, b, hint, RK)
            else:
                L._finalize(ep, b)
        else:
            seen = set()
            while True:
                info = L.ring(ep, b, hint, {**RK, "no_final": True})
                b, hint = info["b"], info["hint"]
                if b in seen or len(seen) >= 3 or ep.left <= 1:
                    break
                seen.add(b)
                r = J.stencil(ep, b, hint, P)
                if r is None or np.isnan(r).any():
                    break
                h = np.rint(r).astype(int)
                if proc == "ring_stencil1":
                    h = np.clip(h, -1, 1)
                if not h.any() or ep.left <= 1:
                    break
                b2 = tuple(int(x) for x in np.array(b) - h)
                if b2 in seen:
                    break
                hint = -(r - np.rint(r))
                ep.look(b2); b = b2; nfix += 1
            L._finalize(ep, b)
    except L.Done:
        pass
    ep.stop()
    return (L.OUTC[ep.outcome], ep.steps, *ep.abs, *land, nfix, 0, 0, int(ep.opt_imaged))


def ep_task(task):
    v, cfgs, preds = task
    starts = env.table(v).starts()
    z = np.load(J.CRITF.format(v=v))
    out = {}
    for name, sch, mk, proc, ms in cfgs:
        V = L.Vol(v, {"pp_rank": z["pp_rank" if sch == "cv5" else "pp_ranklso"].astype(float)})
        U = L.s1_load(sch, "cross2", "diffonly")[v]
        R = np.zeros((len(starts), 12), np.int16)
        for i, s in enumerate(starts):
            R[i] = run_ep(V, s, U[i], preds[(sch, mk)], proc, ms)
        out[name] = R
    return v, out


def main():
    tasks = [(sch, name, tr, va, mk, ax) for sch in ("cv5", "lso") for name, tr, va in L.splits(sch) for mk, _ in MODELS for ax in range(3)]
    if SMOKE:
        tasks = [t for t in tasks if t[0] == "cv5"][:12]
    preds, ntr = {}, {}
    for sch, mk, ax, out, n in L.pmap(fit_task, tasks, 8, "stencil models"):
        ntr[mk] = n
        for v, p in out.items():
            preds.setdefault(v, {}).setdefault((sch, mk), np.full((len(p), 3), np.nan))[:, ax] = p
    vols = sorted(preds) if SMOKE else env.ALL_VOLS
    schs = ("cv5",) if SMOKE else ("cv5", "lso")
    cfgs = [(f"{proc}|{mk}|{sch}|{ms}", sch, mk, proc, ms) for proc, _ in PROCS for mk, _ in MODELS for sch in schs for ms in ((50,) if sch == "lso" else (50, 25, 20))]
    res = {}
    for v, d in L.pmap(ep_task, [(v, cfgs, preds[v]) for v in vols], 12, "stencil episodes"):
        for k, R in d.items():
            res.setdefault(k, {})[v] = R
    ref = L.replay([("C|cv5|50", "cv5", "cross2", "diffonly", "", "clean", RK, 50), ("C|lso|50", "lso", "cross2", "diffonly", "", "clean", {**RK, "pair": "pp_ranklso"}, 50),
                    ("C|cv5|25", "cv5", "cross2", "diffonly", "", "clean", RK, 25), ("C|cv5|20", "cv5", "cross2", "diffonly", "", "clean", RK, 20)], critf=J.CRITF, tag="reference ring")
    ref = {k: {v: R for v, R in d.items() if v in vols} for k, d in ref.items()}
    allr = {**res, **ref}
    S = {k: L.summ(v) for k, v in allr.items()}
    L.save_json(JOB, "summary.json", S)
    np.savez_compressed(L.OUT / JOB / "R.npz", **{f"{k}__{v}": R for k, d in allr.items() for v, R in d.items()})
    # stencil decision quality at the optimum and next to it (all recorded positions of held-out volumes, 5 folds)
    rows = []
    for mk, lab in MODELS:
        at0, adj, n0, n1 = 0, 0, 0, 0
        for v in vols:
            t = env.table(v)
            P = preds[v][("cv5", mk)]
            h = np.rint(P)
            d = np.abs(t.off).max(1)
            okp = ~np.isnan(P).any(1) & t.recorded
            m0, m1 = okp & (d == 0), okp & (d == 1)
            at0 += (h[m0] == 0).all(1).sum(); n0 += m0.sum()
            adj += (h[m1] == t.off[m1]).all(1).sum(); n1 += m1.sum()
        rows.append([lab, ntr.get(mk, 0), L.pct(at0 / max(n0, 1)), L.pct(adj / max(n1, 1))])
    body = ("Follow-up to the second stencil. Two changes: better stencil models, and a cheaper way to use them. In \"ring first\" the ranker ring runs as usual; where it wants to stop, all six neighbours are already imaged, so the stencil model gives a second opinion at no cost. "
            "Only if it predicts a move does the controller take it and let the ring continue from there. Jump: difference-only. Stencil inputs: neighbour-minus-centre differences only, trained on recorded frames only.\n\n"
            "**Stencil decision on held-out volumes** (5 folds):\n\n")
    body += L.md_table(["Stencil model", "Training rows", "Says \"stay\" at the optimum (share of 40 volumes)", "Points exactly to the optimum from a position 1 step away (26 positions per volume)"], rows)
    body += "\n**End to end:**\n\n"
    rows = []

    def row(lab, k):
        d = L.boot_diff(allr[f"{k}|cv5|50"], ref["C|cv5|50"])
        dl = L.boot_diff(allr[f"{k}|lso|50"], ref["C|lso|50"]) if f"{k}|lso|50" in allr else None
        a, l = S[f"{k}|cv5|50"], S.get(f"{k}|lso|50")
        return [lab, f"{L.pct(a['exact'])} / {a['images']:.2f}", f"{L.pct(l['exact'])} / {l['images']:.2f}" if l else "-", L.pct(a["weak8"]), L.pct(a["other32"]), L.pct(S[f"{k}|cv5|25"]["exact"]), L.pct(S[f"{k}|cv5|20"]["exact"]),
                "reference" if k == "C" else f"{100 * d[0]:+.1f} ({100 * d[1]:+.1f} to {100 * d[2]:+.1f}) / {d[3]:+.2f}", "reference" if k == "C" or dl is None else f"{100 * dl[0]:+.1f} ({100 * dl[1]:+.1f} to {100 * dl[2]:+.1f}) / {dl[3]:+.2f}"]
    rows.append(row("Reference: ranker ring (candidate C)", "C"))
    for proc, pl in PROCS:
        for mk, ml in MODELS:
            rows.append(row(f"{pl} [{ml}]", f"{proc}|{mk}"))
    body += L.md_table(["Finish", "Exact success / mean images (5 folds)", "Exact success / mean images (days held out)", "Weak 8", "Other 32", "Exact at 25 images", "Exact at 20 images",
                        "Change vs reference, 5 folds: points (95% interval) / images", "Change vs reference, days held out: points (95% interval) / images"], rows)
    best = max(((S[f"{proc}|{mk}|lso|50"]["exact"], proc, mk) for proc, _ in PROCS for mk, _ in MODELS), default=None) if not SMOKE else None
    if best:
        k = f"{best[1]}|{best[2]}|cv5|50"
        body += f"\nPer-volume exact success for the row with the best days-held-out result ({best[1]}, {best[2]}; 5 folds), weak volumes and others it changes: " + "; ".join(
            f"{v}: ring {L.pct(S['C|cv5|50']['per_volume'][v], 0)} → {L.pct(S[k]['per_volume'][v], 0)}" for v in env.ALL_VOLS if v in L.WEAK8 or abs(S['C|cv5|50']['per_volume'][v] - S[k]['per_volume'][v]) > 0.1) + ".\n"
    body += "\nThis is a sweep on the evaluation episodes; the days-held-out columns are the safer guide. Not tested: a stencil that also sees diagonal neighbours or the jump probes; the pixel network inside the stencil.\n"
    L.write_section(JOB, 4, "Second stencil, follow-up: classifier models and ring-first use (J16b)", body)


if __name__ == "__main__":
    main()
