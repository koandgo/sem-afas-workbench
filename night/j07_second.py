"""J07 second opinion after the jump.

After the jump the controller holds 8 images (start, 6 probes at +/-2, landing). A second model that sees all 8
(a) predicts the remaining offset of the landing -> one corrective hop, (b) predicts "the landing is the optimum" ->
stop without the confirmation ring.  Clean protocol only (no brightness-level features, no context, no absolute position).

Training landings are honest: stage-1 predictions on the TRAINING volumes come from an inner grouped split of the
training volumes, so the second model never sees a landing produced by a model that trained on that volume.

Usage:  python -u j07_second.py [--no-lso]
Smoke:  NIGHT_SMOKE=1 (2 folds / 1 day, 12 boosting iterations, 2-way inner split, thinned training volumes and rows).
"""
import os
import sys
import time
import traceback

SMOKE = os.environ.get("NIGHT_SMOKE") == "1"
import numpy as np
import nlib as L
from nlib import env

ARM = "diffonly" if "--diff" in sys.argv else os.environ.get("J07_ARM", "clean")           # stage-1 arm; "diffonly" = no absolute image features anywhere
JOB = "j07_second" if ARM == "clean" else "j07b_seconddiff"
AT = "" if ARM == "clean" else "_" + ARM
ST = "_smoke_j07" if SMOKE else ""          # tag of the held-out stage-1 prediction file
SMK = "_smoke" if SMOKE else ""             # tag in every cache file name
IT1 = 12 if SMOKE else 200                  # stage-1 boosting iterations
IT2 = 12 if SMOKE else 200                  # second-opinion boosting iterations
NIN = 2 if SMOKE else 4                     # inner split count
MAXROWS = 3000 if SMOKE else None
W = 3 if SMOKE else 7
NSPL = {"cv5": 2, "lso": 1} if SMOKE else {}
THIN = 3 if SMOKE else 1                    # smoke: stage-1 models train on every 3rd training volume
PAT = L.PATTERNS["cross2"]
REFCFG = {"fin": "ring", "crit": "lv", "pair": "pp", "thr": 0.2, "need_sharper": True}
STOPS = [0.90, 0.95, 0.98]
TAUS = [0.1, 0.15, 0.2, 0.3]
PGRID = [0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
TGRID = [0.05, 0.1, 0.15, 0.2, 0.3]
AXN = ["focus", "stigmator x", "stigmator y"]
SCHEME_NAME = {"cv5": "the benchmark's 5 folds", "lso": "leave one acquisition day out (7 days)"}
T0 = time.time()


def say(msg):
    print(f"[{JOB} {time.time() - T0:6.0f}s] {msg}", flush=True)


def use_splits(scheme):
    return L.splits(scheme)[:NSPL.get(scheme)]


def inner_groups(scheme, tr):
    """Inner grouped split of the training volumes (by volume for cv5, by acquisition day for leave-session-out)."""
    if scheme == "lso":
        dates = sorted({L.DATE_OF[v] for v in tr})
        g = {d: i % NIN for i, d in enumerate(dates)}
        return [[v for v in tr if g[L.DATE_OF[v]] == k] for k in range(NIN)]
    return [tr[k::NIN] for k in range(NIN)]


def named_s1_task(task):
    name, t = task
    return name, L.s1_fit_task(t)


def inner_file(scheme):
    return L.CACHE / f"j07_inner_{scheme}_it{IT1}_k{NIN}{SMK}{AT}.npz"


def so_file(scheme):
    return L.CACHE / f"j07_so_{scheme}_it{IT1}_{IT2}_k{NIN}{SMK}{AT}.npz"


def inner_run(scheme):
    """Out-of-fold stage-1 predictions on the training volumes of every outer split. Keys '<split>__<vol>'."""
    f = inner_file(scheme)
    if not f.exists():
        tasks = []
        for name, tr, va in use_splits(scheme):
            for g in inner_groups(scheme, tr):
                if not g:
                    continue
                itr = sorted(set(tr) - set(g))[::THIN]
                tasks += [(name, ("cross2", ARM, itr, sorted(g), ax, IT1, False)) for ax in range(3)]
        res = L.pmap(named_s1_task, tasks, W, f"inner stage-1 {scheme}")
        d = {}
        for name, (_, _, ax, out) in res:
            for v, u in out.items():
                d.setdefault(f"{name}__{v}", np.full((len(u), 3), np.nan))[:, ax] = u
        tmp = f.with_name(f.stem + ".tmp.npz")
        np.savez(tmp, **d)
        os.replace(tmp, f)
    z = np.load(f)
    return {k: z[k] for k in z.files}


def heldout_run(scheme):
    """Held-out stage-1 predictions {vol: u}. Real run: the shared file. Smoke: reduced recipe under our own tag."""
    if not SMOKE:
        L.s1_run(scheme, ["cross2"], [ARM], workers=W)
    elif not L.s1_file(scheme, "cross2", ARM, ST).exists():
        tasks = [(name, ("cross2", ARM, tr[::THIN], va, ax, IT1, False)) for name, tr, va in use_splits(scheme) for ax in range(3)]
        res = L.pmap(named_s1_task, tasks, W, f"held-out stage-1 {scheme} (smoke)")
        d = {}
        for _, (_, _, ax, out) in res:
            for v, u in out.items():
                d.setdefault(f"{v}_u", np.full((len(u), 3), np.nan))[:, ax] = u
        np.savez(L.s1_file(scheme, "cross2", ARM, ST), **d)
    return L.s1_load(scheme, "cross2", ARM, ST)


def rows_for(v, u):
    """Second-opinion inputs for every start of a volume whose landing is inside the table.
    Returns X, true landing offset (n_kept, 3), keep mask over starts."""
    t = env.table(v)
    s = t.starts()
    ok = ~np.isnan(u).any(1)
    land = np.full(s.shape, 99, int)
    land[ok] = s[ok] - np.rint(u[ok]).astype(int)
    r = np.full(len(s), -1, int)
    r[ok] = t.rows(land[ok])
    keep = r >= 0
    sk, uk = s[keep], u[keep]
    f0, fl = t.F[t.rows(sk)], t.F[r[keep]]
    parts = [L.s1_X(t, sk, PAT, ARM)]                         # clean: start features + 6 probe differences; diffonly: differences only
    if ARM == "clean":
        parts.append(fl[:, L.F0["clean"]])                    # landing image, clean features (absolute)
    X = np.hstack(parts + [fl[:, L.DIFF] - f0[:, L.DIFF],     # landing minus start
                   uk, uk - np.rint(uk), -np.rint(uk)]).astype(np.float32)   # raw prediction, rounding residual, jump vector
    return X, land[keep], keep


def so_task(task):
    """task = (scheme, split, train_vols, val_vols, k). k 0..2 = residual regression per axis, 3 = 'landing is exact' classifier."""
    scheme, name, tr, va, k = task
    zi = np.load(inner_file(scheme))
    zh = np.load(L.s1_file(scheme, "cross2", ARM, ST))
    Xs, Ys = [], []
    for v in tr:
        X, land, _ = rows_for(v, zi[f"{name}__{v}"])
        Xs.append(X); Ys.append(land)
    X, Y = np.vstack(Xs), np.vstack(Ys)
    if MAXROWS and len(X) > MAXROWS:
        i = np.random.default_rng(0).choice(len(X), MAXROWS, replace=False)
        X, Y = X[i], Y[i]
    if k < 3:
        m = L.hgb_reg(IT2).fit(X, Y[:, k].astype(np.float32))
        pred = m.predict
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        y = (Y == 0).all(1).astype(int)
        m = HistGradientBoostingClassifier(max_iter=IT2, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(X, y)
        pred = (lambda A: m.predict_proba(A)[:, 1]) if len(m.classes_) == 2 else (lambda A: np.full(len(A), float(m.classes_[0])))
    out = {}
    for v in va:
        Xv, _, keep = rows_for(v, zh[f"{v}_u"])
        p = np.full(len(keep), np.nan)
        if keep.any():
            p[keep] = pred(Xv)
        out[v] = p
    return name, k, out, len(X)


def so_run(scheme):
    """Held-out second-opinion outputs {vol: (rp (n,3) predicted landing offset, p (n,) P(landing exact))}."""
    f = so_file(scheme)
    if not f.exists():
        tasks = [(scheme, name, tr, va, k) for name, tr, va in use_splits(scheme) for k in range(4)]
        res = L.pmap(so_task, tasks, W, f"second-opinion models {scheme}")
        d = {}
        for name, k, out, n in res:
            for v, p in out.items():
                d.setdefault(f"{v}_o", np.full((len(p), 4), np.nan))[:, k] = p
        d["n_train_rows"] = np.array([r[3] for r in res])
        tmp = f.with_name(f.stem + ".tmp.npz")
        np.savez(tmp, **d)
        os.replace(tmp, f)
    z = np.load(f)
    return {k[:-2]: (z[k][:, :3], z[k][:, 3]) for k in z.files if k.endswith("_o")}, int(np.mean(z["n_train_rows"]))


def hop_plan(u, rp, p, stop_thr=None):
    """Replacement stage-1 prediction u2: start - round(u2) = hopped position, rounding residual of u2 = that of rp.
    With stop_thr: episodes with P(landing exact) > stop_thr get an exactly integer u2 (zero residual), which the replay's
    conf_tau rule turns into 'stop at the landing'."""
    valid = ~np.isnan(rp).any(1)
    u2, hopped, stopped = u.copy(), np.zeros(len(u), bool), np.zeros(len(u), bool)
    h = np.rint(rp[valid])
    frac = np.clip(rp[valid] - h, -0.49, 0.49)
    tiny = np.abs(frac).max(1) < 1e-6
    frac[tiny, 0] = 1e-3                                   # never trigger the stop rule by accident
    u2[valid] = np.rint(u[valid]) + h + frac
    hopped[valid] = (h != 0).any(1)
    if stop_thr is not None:
        stopped = valid & (np.nan_to_num(p, nan=0.0) > stop_thr)
        u2[stopped] = np.rint(u[stopped])
        hopped[stopped] = False
    return u2, hopped, stopped


def leak_check(scheme, inner, U):
    num = den = 0
    for name, tr, va in use_splits(scheme):
        for v in tr:
            land, ok = L.landing(v, inner[f"{name}__{v}"])
            num += (np.abs(land[ok]).max(1) == 0).sum(); den += ok.sum()
    e_in = num / max(den, 1)
    e_out = L.landing_stats(U, [v for _, _, va in use_splits(scheme) for v in va])["exact"]
    say(f"{scheme}: landing exact on training volumes via inner models {100 * e_in:.1f}%  vs held-out {100 * e_out:.1f}%")
    if e_in - e_out > 0.08 and not SMOKE:
        raise RuntimeError(f"LEAKAGE SUSPECTED ({scheme}): inner landings on training volumes are {100 * (e_in - e_out):.1f} points more exact than held-out landings")
    if abs(e_in - e_out) > 0.08:
        say(f"WARNING {scheme}: inner and held-out landing exactness differ by more than 8 points")
    return float(e_in), float(e_out)


def run_scheme(scheme):
    spl = use_splits(scheme)
    vols = sorted(v for _, _, va in spl for v in va)
    say(f"=== {scheme}: {len(spl)} splits, {len(vols)} held-out volumes ===")
    if not SMOKE:
        L.pair_run(scheme, ["clean"], workers=W)
    U = heldout_run(scheme)
    inner = inner_run(scheme)
    e_in, e_out = leak_check(scheme, inner, U)
    SO, ntrain = so_run(scheme)

    # ---- per-episode arrays
    cols = {k: [] for k in ("vol", "s", "u", "rp", "p", "valid")}
    for v in vols:
        s = env.table(v).starts()
        rp, p = SO[v]
        cols["vol"].append(np.array([v] * len(s))); cols["s"].append(s); cols["u"].append(U[v]); cols["rp"].append(rp); cols["p"].append(p)
        cols["valid"].append(~np.isnan(rp).any(1))
    vol_of, s, u, rp, p, valid = (np.concatenate(cols[k]) for k in ("vol", "s", "u", "rp", "p", "valid"))
    n_all = len(s)
    land = np.full(s.shape, 99, int)
    land[valid] = s[valid] - np.rint(u[valid]).astype(int)
    h = np.zeros(s.shape, int)
    h[valid] = np.rint(rp[valid]).astype(int)
    after = land - h
    inside = np.zeros(n_all, bool)
    for v in vols:
        m = (vol_of == v) & valid
        inside[m] = env.table(v).rows(after[m]) >= 0
    e0 = np.abs(land).max(1)
    e1 = np.where(inside, np.abs(after).max(1), 99)
    hopped = valid & (h != 0).any(1)
    weak = np.isin(vol_of, L.WEAK8)
    sd = np.abs(s).max(1)
    fracmax = np.full(n_all, np.nan)
    fracmax[valid] = np.abs(u[valid] - np.rint(u[valid])).max(1)

    def acc(m):
        m = m & valid
        if not m.any():
            return None
        return {"n": int(m.sum()), "exact_before": float((e0[m] == 0).mean()), "w1_before": float((e0[m] <= 1).mean()),
                "exact_after": float((e1[m] == 0).mean()), "w1_after": float((e1[m] <= 1).mean()), "hopped": float(hopped[m].mean()),
                "fixed": float((hopped[m] & (e1[m] == 0)).mean()), "broke": float((hopped[m] & (e0[m] == 0)).mean()),
                "closer": float((hopped[m] & (e1[m] < e0[m])).mean()), "farther": float((hopped[m] & (e1[m] > e0[m])).mean())}

    groups = [("All episodes", np.ones(n_all, bool)), ("Weak 8 volumes", weak), ("Other 32 volumes", ~weak)]
    A = {name: acc(m) for name, m in groups}
    A_d = {int(d): acc(sd == d) for d in range(0, 6) if ((sd == d) & valid).any()}
    ax_stats = [{"axis": AXN[a], "before": float((land[valid, a] == 0).mean()), "after": float(((after[valid, a] == 0) & inside[valid]).mean()),
                 "mae_before": float(np.abs(land[valid, a]).mean()), "resid_mae": float(np.abs(rp[valid, a] - land[valid, a]).mean())} for a in range(3)]

    # ---- risk-coverage for stopping at the landing (share of ALL episodes; wrong = landing is not the optimum)
    def rc(sel):
        sel = sel & valid
        return {"cover": float(sel.sum() / n_all), "wrong": float((e0[sel] != 0).mean()) if sel.any() else float("nan"),
                "cover_weak": float(sel[weak].mean()) if weak.any() else float("nan"), "wrong_weak": float((e0[sel & weak] != 0).mean()) if (sel & weak).any() else float("nan")}
    RC_p = {t: rc(np.nan_to_num(p, nan=0.0) > t) for t in PGRID}
    RC_t = {t: rc(np.nan_to_num(fracmax, nan=9.0) < t) for t in TGRID}

    # ---- end to end
    plans = {"hop": None, **{f"hop_stop{int(100 * t)}": t for t in STOPS}}
    hopmask = {}
    for pname, thr in plans.items():
        d, hm = {}, {}
        for v in vols:
            u2, hp, _ = hop_plan(U[v], SO[v][0], SO[v][1], thr)
            d[f"{v}_u"], hm[v] = u2, hp
        tag = ST + ("_hop" if thr is None else f"_j07stop{int(100 * thr)}")
        np.savez(L.s1_file(scheme, "cross2", ARM, tag), **d)
        hopmask[pname] = (tag, hm)
    cfgs = [("ref", scheme, "cross2", ARM, ST, "clean", REFCFG, 50)]
    cfgs += [("hop", scheme, "cross2", ARM, hopmask["hop"][0], "clean", REFCFG, 49)]
    cfgs += [(k, scheme, "cross2", ARM, hopmask[k][0], "clean", {**REFCFG, "conf_tau": 1e-9}, 49) for k in plans if k != "hop"]
    cfgs += [(f"tau{t}", scheme, "cross2", ARM, ST, "clean", {**REFCFG, "conf_tau": t}, 50) for t in TAUS]
    have_pair = all(L.aux_file(scheme, "clean", v).exists() for v in vols)
    if not have_pair:
        say(f"NOTE {scheme}: clean pair tables missing -> the ring finisher runs without the pair veto (expected only in smoke mode)")
    res = L.pmap(L.replay_task, [(v, cfgs, None) for v in vols], W, f"replay {scheme}")
    R = {}
    for v, d in res:
        for k, r in d.items():
            R.setdefault(k, {})[v] = r.copy()
    for k in plans:                                        # the replay charges 8 images for stage 1: add the hop image
        for v in vols:
            R[k][v][:, 1] += hopmask[k][1][v].astype(np.int16)
    for v in vols:                                         # the replayed landing must be the hopped position
        m = (vol_of == v) & valid
        assert np.array_equal(R["hop"][v][valid[vol_of == v], 5:8].astype(int), after[m]), f"hop bookkeeping mismatch in {v}"
    S = {k: L.summ(R[k]) for k in R}
    B = {k: [float(x) for x in L.boot_diff(R[k], R["ref"])] for k in R if k != "ref"}
    stop_share = {k: float(np.mean(np.concatenate([(R[k][v][:, 1] == 8) & (R[k][v][:, 0] != 2) for v in vols]))) for k in R}
    for k in R:
        say(f"{scheme} {k:12s} exact {100 * S[k]['exact']:.2f}%  weak8 {100 * S[k]['weak8']:.1f}%  images {S[k]['images']:.2f}")

    out = L.OUT / JOB
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"episodes_{scheme}.npz", vol=vol_of, start=s, u=u, resid_pred=rp, p_exact=p, valid=valid, landing=land, after_hop=after,
                        **{f"R_{k}_{v}": R[k][v] for k in R for v in vols})
    return {"scheme": scheme, "n_splits": len(spl), "n_vols": len(vols), "n_episodes": int(n_all), "valid_share": float(valid.mean()),
            "inner_exact": e_in, "heldout_exact": e_out, "n_train_rows": ntrain, "acc": A, "acc_by_dist": A_d, "axes": ax_stats,
            "rc_clf": RC_p, "rc_tau": RC_t, "e2e": {k: {kk: vv for kk, vv in S[k].items()} for k in S}, "boot": B, "stop_share": stop_share,
            "have_pair": bool(have_pair)}


# ------------------------------------------------------------------------------------------------------- report
def ci(b):
    return f"{100 * b[0]:+.2f} ({100 * b[1]:+.2f} to {100 * b[2]:+.2f})"


def e2e_table(r):
    names = {"ref": "Clean reference (jump, then ring)", "hop": "Second opinion: corrective hop, then ring"}
    names.update({f"hop_stop{int(100 * t)}": f"Second opinion: stop at landing if P(exact) > {t:.2f}, else hop, then ring" for t in STOPS})
    names.update({f"tau{t}": f"Simple rule: stop at landing if stage-1 rounding residual < {t}" for t in TAUS})
    rows = []
    for k, nm in names.items():
        if k not in r["e2e"]:
            continue
        S = r["e2e"][k]
        b = r["boot"].get(k)
        rows.append([nm, L.pct(S["exact"], 2), L.pct(S["weak8"]), L.pct(S["other32"]), f"{S['images']:.2f}", L.pct(r["stop_share"][k]),
                     "-" if b is None else ci(b), "-" if b is None else f"{b[3]:+.2f} ({b[4]:+.2f} to {b[5]:+.2f})", "-" if b is None else f"{int(b[6])} / {int(b[7])}"])
    return L.md_table(["Controller", "Exact success", "Weak 8 volumes", "Other 32 volumes", "Mean images", "Episodes finished in 8 images",
                       "Change in exact success vs reference, points (95% interval)", "Change in mean images (95% interval)", "Volumes better / worse"], rows)


def acc_rows(d):
    return [[k, a["n"], L.pct(a["exact_before"]), L.pct(a["exact_after"]), L.pct(a["w1_before"]), L.pct(a["w1_after"]), L.pct(a["hopped"]),
             L.pct(a["fixed"]), L.pct(a["broke"])] for k, a in d.items() if a]


ACC_HEAD = ["Episodes", "n", "Landing exact, before hop (8 images)", "Exact after hop (9 images)", "Within 1 step before", "Within 1 step after",
            "Share that hop", "Hop reaches the optimum", "Hop leaves the optimum"]


def body_for(r, full):
    sm = "**SMOKE TEST NUMBERS, NOT RESULTS.** " if SMOKE else ""
    b = f"{sm}**Split: {SCHEME_NAME[r['scheme']]}.** {r['n_episodes']} episodes on {r['n_vols']} volumes. "
    b += f"The landing is inside the imaged area, so a second opinion exists, in {L.pct(r['valid_share'], 2)} of episodes; the tables on landing accuracy use those episodes. "
    b += f"Each second-opinion model trained on about {r['n_train_rows']} landings. "
    b += f"Honesty check: the stage-1 jump lands exactly in {L.pct(r['inner_exact'])} of training-volume episodes when predicted by inner models that did not train on that volume, against {L.pct(r['heldout_exact'])} on the held-out volumes. Similar values mean the second model trained on landings as bad as the ones it is tested on.\n\n"
    b += "This table shows how often the position is exactly the optimum before and after one corrective hop (the hop moves by the rounded predicted remaining offset; no hop when that is zero).\n\n"
    b += L.md_table(ACC_HEAD, acc_rows(r["acc"]))
    a = r["acc"]["All episodes"]
    b += f"\nThe hop changes exactness by {100 * (a['exact_after'] - a['exact_before']):+.1f} points for one extra image in {L.pct(a['hopped'])} of episodes. 'Hop leaves the optimum' is the damage: episodes that had landed exactly and were moved away.\n\n"
    if full:
        b += "The same, by how far the start was from the optimum (largest offset on any axis, in lattice steps).\n\n"
        b += L.md_table(["Start distance"] + ACC_HEAD[1:], acc_rows({str(k): v for k, v in r["acc_by_dist"].items()}))
        b += "\nThis shows whether the hop helps mainly for far starts, where the first jump is least accurate.\n\n"
        b += "Per axis: share of episodes with zero error on that axis before and after the hop, and the mean absolute error of the predicted remaining offset.\n\n"
        b += L.md_table(["Axis", "Exact on this axis before hop", "Exact after hop", "Mean landing error before (steps)", "Mean error of the predicted remaining offset (steps)"],
                        [[x["axis"], L.pct(x["before"]), L.pct(x["after"]), f"{x['mae_before']:.3f}", f"{x['resid_mae']:.3f}"] for x in r["axes"]])
        b += "\nAn axis where the predicted remaining offset is no more accurate than the landing error itself gains nothing from the hop.\n\n"
        b += "Skipping the confirmation ring: the share of all episodes that would stop at the landing with 8 images, and how many of those stops are wrong (the landing is not the optimum). First the second-opinion classifier at several probability thresholds, then the simple rule on the stage-1 rounding residual (the largest distance of the three predicted offsets from a whole number). This is a full sweep, so it is exploratory.\n\n"
        rows = [[f"Classifier, P(landing exact) > {t}", L.pct(x["cover"]), L.pct(x["wrong"], 2), L.pct(x["cover_weak"]), L.pct(x["wrong_weak"], 2)] for t, x in r["rc_clf"].items()]
        rows += [[f"Simple rule, rounding residual < {t}", L.pct(x["cover"]), L.pct(x["wrong"], 2), L.pct(x["cover_weak"]), L.pct(x["wrong_weak"], 2)] for t, x in r["rc_tau"].items()]
        b += L.md_table(["Stop rule", "Share of episodes that stop at 8 images", "Wrong among those stops", "Share stopping, weak 8 volumes", "Wrong among stops, weak 8 volumes"], rows)
        b += "\nAt equal share of early stops, the rule with fewer wrong stops is better. Every wrong stop is a failed episode, so a rule is only useful where its wrong share is well below the reference controller's failure rate.\n\n"
    b += "End to end, all starts, 50-image budget. The hop image is counted: one image is added to every episode that hopped, and those controllers were replayed with a 49-image budget so that the total never exceeds 50.\n\n"
    b += e2e_table(r)
    b += "\nA row is a real improvement only if its interval for exact success excludes zero; fewer images at equal success is also a gain. The stop thresholds were not tuned on training volumes, so those rows are exploratory.\n"
    if not r["have_pair"]:
        b += "\n(Pair-veto tables were missing for this split, so every controller in this table ran without the pair veto.)\n"
    return b + "\n"


def write(results, lso_note):
    body = ("**Question.** After the jump the controller has 8 images: the start, six probes two steps away on each axis, and the landing. "
            "The current controller forgets the first seven once it has landed. A second model that sees all eight could (a) correct the landing with one extra move (a hop), "
            "and (b) recognise that the landing already is the optimum, so the six-image confirmation ring can be skipped.\n\n"
            "**Method.** The second-opinion model gets the stage-1 inputs, the landing image's features, the landing-minus-start feature difference, the stage-1 prediction and its rounding residual, and the jump vector. "
            "It uses no brightness-level features, no acquisition context, and no absolute position. Three regressors predict the remaining offset per axis; one classifier predicts whether the landing is exactly the optimum. "
            "The training landings come from stage-1 models that had not seen the training volume in question (an inner grouped split), so they are as imperfect as real ones.\n\n")
    for i, r in enumerate(results):
        body += body_for(r, full=(i == 0))
    body += f"**Leave-session-out.** {lso_note}\n\n"
    body += ("**Not tested.** A second hop; a hop size other than the rounded prediction; stop thresholds chosen on training volumes; "
             "using the second opinion to order or shorten the ring rather than skip it entirely; budgets other than 50 images. "
             "In the replay the landing image is not reused after a hop, which can cost at most one image in rare episodes.\n")
    if ARM != "clean":
        body = ("**This is the difference-only repeat of the second-opinion experiment.** The first version (above or below this section) gave the second model the start and landing images' own features and made the landing worse. "
                "Here the jump model and the second-opinion model see only differences between images (probe minus start, landing minus start) plus the jump's own prediction; nothing describes a single image on its own. "
                "The reference row uses the difference-only jump. Everything else is as described for the first version.\n\n") + body.split("**Method.**", 1)[1].split("\n\n", 1)[1]
    L.write_section(JOB, 3, "Second opinion after the jump" + ("" if ARM == "clean" else ", difference-only inputs (J07b)"), body)
    L.save_json(JOB, "summary.json", {"smoke": SMOKE, "results": results, "lso_note": lso_note})


def main():
    do_lso = "--no-lso" not in sys.argv
    say(f"start. smoke={SMOKE} workers={W}. Expected total: " + ("about 3 min (smoke)" if SMOKE else "about 25 min for the 5 folds, plus about 35 min for leave-session-out"))
    results = [run_scheme("cv5")]
    write(results, "Still running when this was written." if do_lso else "Not done (switched off with --no-lso).")
    say("cv5 section written")
    if do_lso:
        try:
            results.append(run_scheme("lso"))
            note = "Done: the second block of tables above repeats the headline with whole acquisition days held out, including the inner split (by day)."
        except Exception as e:                               # keep the cv5 result whatever happens here
            traceback.print_exc()
            note = f"Attempted but failed ({type(e).__name__}: {e}); only the 5-fold result is available."
        write(results, note)
    say("done")


if __name__ == "__main__":
    main()
