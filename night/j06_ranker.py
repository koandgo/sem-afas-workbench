"""J06 learned image comparison (clean ranker).

Question: can a comparison learned on OTHER volumes, from clean features only, tell which of two nearby images is closer
to the optimum better than normalised variance does, and does it improve the ring finisher end to end?

Clean protocol: inputs are clean image features of the anchor image, the feature difference partner - anchor, and the
relative offset between the two images (which the controller knows because it made the move).  No brightness-level
features (134, 136), no context, no volume id, no absolute position.  Pairs that involve a synthetic margin frame are
left out of TRAINING (so the model cannot learn the margin signature); the model never sees whether a frame is synthetic.

Run:  python -u j06_ranker.py        (NIGHT_SMOKE=1 for the reduced smoke run)
"""
import os
import threading
import time
import numpy as np
import nlib as L
from nlib import env

JOB = "j06_ranker"
SMOKE = os.environ.get("NIGHT_SMOKE") == "1"
SM = "_smoke" if SMOKE else ""
WORKERS = 3 if SMOKE else 7
IT = 20 if SMOKE else 200
MAXROWS = 20000 if SMOKE else 250000
S1TAG = "_smoke_j06" if SMOKE else ""
E = L.E
AX6 = [sg * E[ax] for ax in range(3) for sg in (1, -1)]          # order = (axis, sidx): sidx 0 = +1 step, 1 = -1 step
DIAG12 = [np.array(d, int) for d in L.DIAG2]
AX2 = [2 * d for d in AX6]
DS = AX6 + DIAG12 + AX2                                          # the 24 relative offsets partner - anchor
GROUPS = {"all": "All clean features (anchor image, difference, offset)",
          "shape": "Spectrum shape only (20 radial band differences, mean removed)",
          "ellipse": "Spectrum ellipse only (16 angular harmonic differences)",
          "scalar": "Two scalars only (cut-off frequency and normalised variance differences)"}
A1 = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
SIX = ["vol_14", "vol_16", "vol_17", "vol_21", "vol_22", "vol_24"]
REFCFG = {"fin": "ring", "crit": "lv", "pair": "pp", "thr": 0.2, "need_sharper": True}
T0 = time.time()


def heartbeat():
    while True:
        time.sleep(40)
        print(f"[{JOB} heartbeat] still running, {time.time() - T0:.0f}s since start", flush=True)


# ------------------------------------------------------------------------------------------------ features / data
def feats(FA, FB, d, group):
    """FA, FB: (n,137) features of anchor and partner; d: (n,3) relative offset partner - anchor."""
    D = FB[:, L.DIFF] - FA[:, L.DIFF]                              # DIFF = columns 0..133, so D column = feature index
    group = group.replace("_ob", "")                              # "_ob" only changes which TRAINING pairs are used
    d = np.asarray(d, np.float32)
    if group == "all":
        cols = [FA[:, L.F0["clean"]], D, d]
    elif group == "shape":
        b = D[:, :20]
        cols = [b - b.mean(1, keepdims=True), d]                  # a common gain / noise level change cancels
    elif group == "ellipse":
        cols = [D[:, 116:132], d]
    elif group == "scalar":
        cols = [D[:, 132:134], d]
    elif group == "diff":                                         # all feature differences, nothing about one image alone
        cols = [D, d]
    else:
        raise ValueError(group)
    return np.hstack(cols).astype(np.float32)


def pair_data(vols, group):
    X, Y = [], []
    for v in vols:
        t = env.table(v)
        rA = t.rows(L.GT)
        FA, lA = t.F[rA], np.abs(L.GT).sum(1)
        for d in DS:
            B = L.GT + d
            rB = t.rows(B)
            lB = np.abs(B).sum(1)
            ok = (rB >= 0) & (lB != lA)
            if group.endswith("_ob") and int(v[-2:]) >= 14:        # order-blind: in shell-ordered volumes train only on pairs inside
                ok &= np.abs(B).max(1) == np.abs(L.GT).max(1)      # one acquisition shell, where recording order says nothing about distance
            ok &= t.recorded[np.maximum(rB, 0)]                   # training only: no synthetic margin frames
            if ok.any():
                X.append(feats(FA[ok], t.F[rB[ok]], np.tile(d, (int(ok.sum()), 1)), group))
                Y.append((lB < lA)[ok])
    return np.vstack(X), np.concatenate(Y).astype(int)


def tabulate(m, v, group, dlist):
    """P(the image at row + d is closer to the optimum than the image at row), for every table row and d in dlist."""
    t = env.table(v)
    n = len(t.off)
    assert (t.rows(t.off) == np.arange(n)).all()
    blocks, where = [], []
    for k, d in enumerate(dlist):
        r = t.rows(t.off + d)
        ok = np.flatnonzero(r >= 0)
        blocks.append(feats(t.F[ok], t.F[r[ok]], np.tile(d, (len(ok), 1)), group))
        where.append((k, ok))
    p = m.predict_proba(np.vstack(blocks))[:, 1]
    out = np.full((n, len(dlist)), np.nan, np.float32)
    i = 0
    for k, ok in where:
        out[ok, k] = p[i:i + len(ok)]
        i += len(ok)
    return out


def fit_task(task):
    """task = (scheme, split_name, train_vols, val_vols, group).  Returns (scheme, group, {vol: (pp (N,3,2), diag (N,12))},
    info).  Tables cached in night/cache/j06<smoke>_<scheme>_<group>_<split>.npz."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    scheme, sname, tr, va, group = task
    f = L.CACHE / f"j06{SM}_{scheme}_{group}_{sname}_{L._key(tr, IT, MAXROWS)}.npz"
    if f.exists():
        z = np.load(f)
        return scheme, group, {v: (z[f"{v}__pp"], z[f"{v}__dg"]) for v in va}, {"split": sname, "cached": True}
    t0 = time.time()
    X, Y = pair_data(tr, group)
    n_all = len(Y)
    if n_all > MAXROWS:
        idx = np.sort(np.random.default_rng(0).choice(n_all, MAXROWS, replace=False))
        X, Y = X[idx], Y[idx]
    m = HistGradientBoostingClassifier(max_iter=IT, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                       random_state=0, early_stopping=False).fit(X, Y)
    del X
    out, sv = {}, {}
    for v in va:
        pp = tabulate(m, v, group, AX6).reshape(-1, 3, 2)
        dg = tabulate(m, v, group, DIAG12) if group.replace("_ob", "") in ("all", "diff") else np.zeros((1, 12), np.float32)
        out[v] = (pp, dg)
        sv[f"{v}__pp"], sv[f"{v}__dg"] = pp, dg
    tmp = f.with_name(f.stem + f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **sv)
    os.replace(tmp, f)
    return scheme, group, out, {"split": sname, "cached": False, "rows_available": int(n_all), "rows_used": int(len(Y)),
                                "positive_share": float(Y.mean()), "seconds": time.time() - t0}


# ------------------------------------------------------------------------------------------------ static metrics
def vol_metrics(v, pp):
    """pp = (N,3,2) ranker table, or None for the normalised-variance sign.  Adjacent axis pairs, anchor within 1 step."""
    t = env.table(v)
    lv = t.F[:, L.LV]
    rA, lA = t.rows(A1), np.abs(A1).sum(1)
    hit = []
    for ax in range(3):
        for si, sg in enumerate((1, -1)):
            B = A1 + sg * E[ax]
            rB = t.rows(B)
            closer = np.abs(B).sum(1) < lA
            pred = (lv[rB] > lv[rA]) if pp is None else (pp[rA, ax, si] > 0.5)
            hit.append(pred == closer)
    r0 = int(t.rows(np.zeros((1, 3), int))[0])
    stays, returns = True, True
    for ax in range(3):
        for si, sg in enumerate((1, -1)):
            rn = int(t.rows((sg * E[ax])[None])[0])
            if pp is None:
                stays &= bool(lv[rn] < lv[r0]); returns &= bool(lv[r0] > lv[rn])
            else:
                stays &= bool(pp[r0, ax, si] < 0.5); returns &= bool(pp[rn, ax, 1 - si] > 0.5)
    return {"acc": float(np.mean(hit)), "stays": stays, "returns": returns, "both": stays and returns}


def agg(M, vols, key):
    x = [M[v][key] for v in vols if v in M]
    return float(np.mean(x)) if x else float("nan")


def cnt(M, vols, key):
    x = [M[v][key] for v in vols if v in M]
    return f"{int(np.sum(x))} of {len(x)}"


def smoke_s1():
    """Smoke only: synthetic stage-1 predictions (true offset + noise) so the replay path runs without training stage 1."""
    f = L.s1_file("cv5", "cross2", "clean", S1TAG)
    if f.exists():
        return
    rng, d = np.random.default_rng(0), {}
    for v in env.ALL_VOLS:
        t = env.table(v)
        s = t.starts()
        u = s + rng.normal(0, 0.6, s.shape)
        u[~L.s1_legal(t, s, L.PATTERNS["cross2"])] = np.nan
        d[f"{v}_u"] = u
    np.savez(f, **d)


# ------------------------------------------------------------------------------------------------ main
def main():
    threading.Thread(target=heartbeat, daemon=True).start()
    odir = L.OUT / JOB
    odir.mkdir(parents=True, exist_ok=True)
    print(f"[{JOB}] {'SMOKE' if SMOKE else 'FULL'} run, {WORKERS} workers. Estimated total: "
          f"{'2-4 min' if SMOKE else '10-20 min on the 16-thread machine (fits about 8-15 min, replay about 2-4 min)'}", flush=True)
    if SMOKE:
        smoke_s1()
    else:
        L.s1_run("cv5", ["cross2"], ["clean"])
        L.pair_run("cv5", ["clean"])

    cv5, lso = L.splits("cv5"), L.splits("lso")
    if SMOKE:
        cv5, lso = cv5[:2], lso[:2]
    tasks = [("lso", n, tr, va, "all") for n, tr, va in lso] + [("cv5", n, tr, va, "all") for n, tr, va in cv5]
    tasks += [("cv5", n, tr, va, g) for g in ("shape", "ellipse", "scalar") for n, tr, va in cv5]
    res = L.pmap(fit_task, tasks, WORKERS, f"{JOB} fits")       # big fits first so the ETA is pessimistic early
    T = {}                                                       # (scheme, group) -> {vol: (pp, diag)}
    fitinfo = []
    for scheme, group, out, info in res:
        T.setdefault((scheme, group), {}).update(out)
        fitinfo.append({"scheme": scheme, "group": group, **info})
    Tc, Tl = T[("cv5", "all")], T[("lso", "all")]
    for v in env.ALL_VOLS:
        d = {}
        if v in Tc:
            d["pp_rank"], d["pp_rankdiag"] = Tc[v]
        if v in Tl:
            d["pp_ranklso"], d["pp_ranklsodiag"] = Tl[v]
        if d:
            np.savez_compressed(odir / f"crit_{v}.npz", **d)
    print(f"[{JOB}] tables saved, {time.time() - T0:.0f}s elapsed; static metrics next (seconds), then replay", flush=True)

    # ---- static metrics
    M = {"lv": {v: vol_metrics(v, None) for v in env.ALL_VOLS},
         "cv5": {v: vol_metrics(v, Tc[v][0]) for v in Tc}, "lso": {v: vol_metrics(v, Tl[v][0]) for v in Tl}}
    for g in ("shape", "ellipse", "scalar"):
        M[g] = {v: vol_metrics(v, pq[0]) for v, pq in T[("cv5", g)].items()}
    other = [v for v in env.ALL_VOLS if v not in L.WEAK8]
    sets = [("All 40 volumes", env.ALL_VOLS), ("Weak 8 volumes", L.WEAK8), ("The six where normalised variance fails (vol_14, 16, 17, 21, 22, 24)", SIX), ("Other 32 volumes", other)]

    # ---- end-to-end replay
    cfgs = [("ref", "cv5", "cross2", "clean", S1TAG, "clean", REFCFG, 50),
            ("lv_only", "cv5", "cross2", "clean", S1TAG, "", {"fin": "ring", "crit": "lv", "pair": None, "need_sharper": True}, 50)]
    rows_spec = []                                               # (name, description, trained with)
    for key, how in (("pp_rank", "5 folds"), ("pp_ranklso", "whole days held out")):
        for ns, thrs in ((False, (0.3, 0.5, 0.7)), (True, (0.2, 0.5))):
            for th in thrs:
                name = f"{key}_ns{int(ns)}_t{th}"
                cfgs.append((name, "cv5", "cross2", "clean", S1TAG, "", {"fin": "ring", "crit": "lv", "pair": key, "thr": th, "need_sharper": ns}, 50))
                rows_spec.append((name, ("Sharper by normalised variance AND ranker" if ns else "Ranker alone") + f", accept above {th}", how))
    full_lso = (not SMOKE) and L.s1_file("lso", "cross2", "clean").exists()
    lso_ref = full_lso and all(L.aux_file("lso", "clean", v).exists() for v in env.ALL_VOLS)
    if full_lso:
        for ns in (False, True):
            cfgs.append((f"fulllso_ns{int(ns)}_t0.5", "lso", "cross2", "clean", "", "", {"fin": "ring", "crit": "lv", "pair": "pp_ranklso", "thr": 0.5, "need_sharper": ns}, 50))
        if lso_ref:
            cfgs.append(("fulllso_ref", "lso", "cross2", "clean", "", "clean", REFCFG, 50))
    print(f"[{JOB}] replay of {len(cfgs)} controllers on all episodes, estimated {'under 1 min' if SMOKE else '2-4 min'}", flush=True)
    R = L.replay(cfgs, critf=str(odir / "crit_{v}.npz"), workers=WORKERS, tag=f"{JOB} replay")
    np.savez_compressed(odir / "replay_R.npz", **{f"{k}__{v}": R[k][v] for k in R for v in R[k]})
    S = {k: L.summ(R[k]) for k in R}
    BD = {k: L.boot_diff(R[k], R["ref"]) for k in R if k != "ref"}
    if lso_ref:
        for k in ("fulllso_ns0_t0.5", "fulllso_ns1_t0.5"):
            BD[k + "_vs_fulllso_ref"] = L.boot_diff(R[k], R["fulllso_ref"])

    def e2e(name, label, how, bd=None):
        s, b = S[name], bd or BD.get(name)
        ex = ["-", "-", "-"] if b is None else [f"{100 * b[0]:+.2f} ({100 * b[1]:+.2f} to {100 * b[2]:+.2f})", f"{b[3]:+.2f} ({b[4]:+.2f} to {b[5]:+.2f})", f"{b[6]} / {b[7]}"]
        return [label, how, L.pct(s["exact"]), L.pct(s["weak8"]), L.pct(s["other32"]), f"{s['images']:.2f}", *ex]

    # ---- report
    nv = {k: len(M[k]) for k in M}
    navail = [f["rows_available"] for f in fitinfo if f["group"] == "all" and "rows_available" in f] or [0]
    b = ""
    if SMOKE:
        b += "**SMOKE RUN: reduced models, synthetic jump predictions, partial volume coverage. These numbers are not results.**\n\n"
    b += ("**Question.** The finisher decides between two neighbouring images with normalised variance (a sharpness score: image variance divided by squared mean). "
          "That score points the wrong way in a few volumes. Can a comparison *learned on other volumes* do better, using only clean image features?\n\n"
          "**What was built.** A gradient-boosted classifier (the \"ranker\") looks at two images the controller has taken and answers: is the second one closer to the optimum than the first? "
          "Its inputs are the clean features of the first image (135 numbers: no mean brightness, no total power), the feature difference between the two images (134 numbers), and the move between them (3 integers, which the controller knows because it made the move). "
          "It does not see the magnification, the step size, the volume, or any absolute position. "
          "Training pairs: first image within 3 steps of the optimum on every axis; second image one step away on one axis, one step on two axes, or two steps on one axis (24 moves). "
          "\"Closer\" means a smaller sum of absolute offsets; ties are dropped. Pairs touching a synthetic margin frame are left out of training. "
          f"Each fit of the full ranker had {min(navail):,} to {max(navail):,} training pairs available and used {'all of them' if max(navail) <= MAXROWS else f'a random {MAXROWS:,} of them'}, with {IT} boosting rounds and no early stopping. "
          "Each volume is scored by a ranker that never saw it: once with the benchmark's 5 folds, once with the volume's whole acquisition day held out (7 days).\n\n")

    b += "#### (a) Which of two adjacent images is closer?\n\n"
    b += ("The table shows, per volume, how often each method picks the closer image of an adjacent pair (one step on one axis), for first images within 1 step of the optimum (27 positions, 162 pairs per volume). "
          "For normalised variance, \"picks\" means the image with the higher score. Weak-8 volumes are in bold. 50% is a coin flip.\n\n")
    rows = []
    for name, vs in sets:
        rows.append([f"*{name}*", L.pct(agg(M["lv"], vs, "acc")), L.pct(agg(M["cv5"], vs, "acc")), L.pct(agg(M["lso"], vs, "acc"))])
    for v in env.ALL_VOLS:
        f_ = (lambda s: f"**{s}**") if v in L.WEAK8 else (lambda s: s)
        rows.append([f_(v), f_(L.pct(M["lv"][v]["acc"])), f_(L.pct(M["cv5"][v]["acc"]) if v in M["cv5"] else "not run"), f_(L.pct(M["lso"][v]["acc"]) if v in M["lso"] else "not run")])
    b += L.md_table(["Volume", "Normalised variance picks the closer image", "Ranker, 5 folds", "Ranker, whole days held out"], rows)
    d_all = agg(M["lso"], env.ALL_VOLS, "acc") - agg(M["lv"], [v for v in env.ALL_VOLS if v in M["lso"]], "acc")
    d_six = agg(M["lso"], SIX, "acc") - agg(M["lv"], [v for v in SIX if v in M["lso"]], "acc")
    b += (f"\nWith whole days held out, the ranker differs from normalised variance by {100 * d_all:+.1f} points over all volumes it was run on and by {100 * d_six:+.1f} points on the six problem volumes. "
          "For the controller, a positive number here means fewer wrong accept/reject decisions next to the optimum; the day-held-out column is the one a new session would see.\n\n")

    b += "#### (b) Is the optimum a fixed point?\n\n"
    b += ("The table counts volumes where the comparison keeps the controller on the optimum. \"Stays\" = from the optimum, none of the 6 neighbours is judged closer. "
          "\"Returns\" = from each of the 6 neighbours, the step back to the optimum is judged closer. For normalised variance both are the same condition (the optimum scores higher than all 6 neighbours).\n\n")
    rows = []
    for lab, k in (("Normalised variance", "lv"), ("Ranker, 5 folds", "cv5"), ("Ranker, whole days held out", "lso")):
        rows.append([lab, cnt(M[k], env.ALL_VOLS, "stays"), cnt(M[k], env.ALL_VOLS, "returns"), cnt(M[k], env.ALL_VOLS, "both"), cnt(M[k], L.WEAK8, "both"), cnt(M[k], other, "both")])
    b += L.md_table(["Comparison", "Stays at optimum (volumes)", "Returns from all 6 neighbours", "Both", "Both, weak 8", "Both, other 32"], rows)
    fails = {k: [v for v in env.ALL_VOLS if v in M[k] and not M[k][v]["both"]] for k in ("lv", "cv5", "lso")}
    b += ("\nVolumes where the optimum is not a fixed point: normalised variance: " + (", ".join(fails["lv"]) or "none") + "; ranker with 5 folds: " + (", ".join(fails["cv5"]) or "none")
          + "; ranker with whole days held out: " + (", ".join(fails["lso"]) or "none") + ". A finisher using a comparison cannot reliably stop on the optimum in a volume listed here, whatever its search order.\n\n")

    b += "#### (c) End to end: ring finisher with the ranker\n\n"
    b += ("The table shows full episodes (all 40 volumes, every start, 50-image budget, episode-weighted). The jump is always the clean cross-probe jump from the 5-fold models; only the finisher's accept rule changes. "
          "The clean reference accepts a neighbour when it is sharper by normalised variance and the existing per-axis pair model gives more than 0.2. "
          "\"Ranker alone\" accepts when the ranker's probability exceeds the threshold. \"AND ranker\" also requires higher normalised variance. "
          "Differences are against the clean reference on identical episodes, with a 95% interval from resampling volumes. **The threshold sweep is exploratory**: thresholds were not chosen on training volumes, so the best row is biased upward.\n\n")
    rows = [e2e("ref", "Clean reference (normalised variance AND existing pair model above 0.2)", "5 folds"), e2e("lv_only", "Normalised variance alone, no learned veto", "-")]
    rows += [e2e(n, lab, how) for n, lab, how in rows_spec]
    b += L.md_table(["Accept rule", "Ranker trained with", "Exact success", "Weak 8 volumes", "Other 32", "Mean images", "Change in exact success, points (95% interval)", "Change in mean images (95% interval)", "Volumes better / worse"], rows)
    best = max((n for n, _, how in rows_spec if how != "5 folds"), key=lambda n: S[n]["exact"])
    bb = BD[best]
    b += (f"\nBest day-held-out row: {dict((n, l) for n, l, _ in rows_spec)[best]} gives {L.pct(S[best]['exact'])} exact success at {S[best]['images']:.2f} images, "
          f"{100 * bb[0]:+.2f} points against the clean reference (95% interval {100 * bb[1]:+.2f} to {100 * bb[2]:+.2f}). "
          "If the interval includes zero, the ranker is not a demonstrated improvement to the finish. Rows trained with 5 folds that beat their day-held-out twin show session memorisation, not a better comparison.\n\n")
    if full_lso:
        b += "The next table repeats two rows with the jump also taken from day-held-out models, so nothing in the controller has seen the test day.\n\n"
        rows = ([e2e("fulllso_ref", "Clean reference, everything day-held-out", "whole days held out", bd=L.boot_diff(R["fulllso_ref"], R["ref"]))] if lso_ref else [])
        for ns in (0, 1):
            k = f"fulllso_ns{ns}_t0.5"
            rows.append(e2e(k, ("Sharper AND ranker" if ns else "Ranker alone") + ", accept above 0.5, jump also day-held-out" + (" (difference is against the day-held-out reference)" if lso_ref else ""), "whole days held out", bd=BD.get(k + "_vs_fulllso_ref")))
        b += L.md_table(["Accept rule", "Ranker trained with", "Exact success", "Weak 8 volumes", "Other 32", "Mean images", "Change in exact success, points (95% interval)", "Change in mean images (95% interval)", "Volumes better / worse"], rows)
        b += "\nThis is the strictest version of the comparison. The first row's difference (if present) is against the 5-fold clean reference.\n\n"
    else:
        b += "Not tested here: the jump from day-held-out models combined with the ranker (the day-held-out jump predictions were not available when this job ran).\n\n"
    b += "The next table shows exact success per problem volume for the reference and for the ranker at threshold 0.5.\n\n"
    cols = [("ref", "Clean reference"), ("pp_rank_ns0_t0.5", "Ranker alone, 5 folds"), ("pp_ranklso_ns0_t0.5", "Ranker alone, days held out"), ("pp_rank_ns1_t0.5", "Sharper AND ranker, 5 folds"), ("pp_ranklso_ns1_t0.5", "Sharper AND ranker, days held out")]
    b += L.md_table(["Volume"] + [c[1] for c in cols], [[v] + [L.pct(S[k]["per_volume"][v]) for k, _ in cols] for v in L.WEAK8])
    b += "\nA volume that improves only in a 5-fold column is being recognised from its same-day sibling, not judged better.\n\n"

    b += "#### (d) Which features carry the comparison?\n\n"
    b += ("The table compares rankers trained the same way (5 folds only) on one feature group at a time. The single-group rankers see only the feature difference between the two images plus the move, not the first image's own features. "
          "Accuracy is the adjacent-pair accuracy of part (a); the last column is the fixed-point count of part (b).\n\n")
    rows = [["Normalised variance sign (no learning)", L.pct(agg(M["lv"], env.ALL_VOLS, "acc")), L.pct(agg(M["lv"], L.WEAK8, "acc")), L.pct(agg(M["lv"], SIX, "acc")), L.pct(agg(M["lv"], other, "acc")), cnt(M["lv"], env.ALL_VOLS, "both")]]
    for g, lab in GROUPS.items():
        k = "cv5" if g == "all" else g
        rows.append([lab, L.pct(agg(M[k], env.ALL_VOLS, "acc")), L.pct(agg(M[k], L.WEAK8, "acc")), L.pct(agg(M[k], SIX, "acc")), L.pct(agg(M[k], other, "acc")), cnt(M[k], env.ALL_VOLS, "both")])
    b += L.md_table(["Inputs", "Pair accuracy, all volumes", "Weak 8", "The six problem volumes", "Other 32", "Optimum is a fixed point (volumes)"], rows)
    b += ("\nThe group whose row is closest to the all-features row carries the comparison. The spectrum-shape group cannot use overall gain or brightness by construction, so if it holds up on the six problem volumes it is the safest input for a finisher. "
          "This ablation was not repeated with whole days held out.\n\n")

    b += "#### (e) vol_16 and vol_17: read with care\n\n"
    g = lambda k, v: L.pct(M[k][v]["acc"]) if v in M[k] else "not run"
    b += ("vol_16 and vol_17 were recorded on the same day and sit in different folds. Under the 5 folds, the ranker that scores vol_16 was trained on vol_17 and the other way round, so it can learn that day's peculiar behaviour (there, normalised variance rises away from the optimum) and look good without having learned a general comparison. "
          f"Pair accuracy near the optimum: vol_16 normalised variance {g('lv', 'vol_16')}, ranker 5 folds {g('cv5', 'vol_16')}, ranker with the day held out {g('lso', 'vol_16')}; "
          f"vol_17 normalised variance {g('lv', 'vol_17')}, ranker 5 folds {g('cv5', 'vol_17')}, ranker with the day held out {g('lso', 'vol_17')}. "
          f"End to end (ranker alone, threshold 0.5): vol_16 {L.pct(S['pp_rank_ns0_t0.5']['per_volume']['vol_16'])} with 5 folds against {L.pct(S['pp_ranklso_ns0_t0.5']['per_volume']['vol_16'])} with the day held out; "
          f"vol_17 {L.pct(S['pp_rank_ns0_t0.5']['per_volume']['vol_17'])} against {L.pct(S['pp_ranklso_ns0_t0.5']['per_volume']['vol_17'])}; the clean reference gets {L.pct(S['ref']['per_volume']['vol_16'])} and {L.pct(S['ref']['per_volume']['vol_17'])}. "
          "The day-held-out number is the one to trust. Holding the day out removes both siblings from training, so it is also the harshest test: no other session in the data is known to behave like this one.\n\n")
    b += ("**Not tested.** Using the ranker's diagonal and two-step comparisons in the finisher (the diagonal tables are saved but unused); choosing the threshold on training volumes; calibration of the probabilities; "
          "budgets other than 50 images. The ranker was trained only on first images within 3 steps of the optimum, so its answers further out are extrapolation.\n")

    quirks = None
    gap = [(v, M["cv5"][v]["acc"] - M["lso"][v]["acc"]) for v in ("vol_16", "vol_17") if v in M["cv5"] and v in M["lso"]]
    if not SMOKE and gap and max(x for _, x in gap) > 0.10:
        quirks = ("| Learned comparisons memorise the session (J06) | A clean-feature image-pair ranker scores " + ", ".join(f"{v} {100 * x:+.0f} points" for v, x in gap)
                  + " higher in adjacent-pair accuracy under the 5 folds than with the acquisition day held out. | Even without brightness or context inputs, a pairwise model recognises a session from image texture and replays its behaviour. | Not used: day-held-out numbers are reported as the trusted ones. |")
    L.write_section(JOB, 4, "Learned image comparison (clean ranker)", b, quirks=quirks)
    L.save_json(JOB, "summary.json", {"smoke": SMOKE, "max_iter": IT, "max_rows": MAXROWS, "fits": fitinfo, "static": M,
                                      "replay": S, "boot_vs_ref": {k: list(map(float, x)) for k, x in BD.items()}, "full_lso": bool(full_lso)})
    tag = "SMOKE (not results) " if SMOKE else ""
    print(f"[{JOB}] {tag}pair accuracy all vols: lv {L.pct(agg(M['lv'], env.ALL_VOLS, 'acc'))}  ranker cv5 {L.pct(agg(M['cv5'], env.ALL_VOLS, 'acc'))} (n={nv['cv5']})  ranker lso {L.pct(agg(M['lso'], env.ALL_VOLS, 'acc'))} (n={nv['lso']})", flush=True)
    print(f"[{JOB}] {tag}fixed point: lv {cnt(M['lv'], env.ALL_VOLS, 'both')}  cv5 {cnt(M['cv5'], env.ALL_VOLS, 'both')}  lso {cnt(M['lso'], env.ALL_VOLS, 'both')}", flush=True)
    for k in R:
        print(f"[{JOB}] {tag}{k}: exact {L.pct(S[k]['exact'], 2)} weak8 {L.pct(S[k]['weak8'])} images {S[k]['images']:.2f}" + (f"  d_exact {100 * BD[k][0]:+.2f}" if k in BD else ""), flush=True)
    print(f"[{JOB}] done in {time.time() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
