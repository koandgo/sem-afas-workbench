"""J08  Focus first, then stigmators (sequential probing); and controllers that never jump.

(A) start + two focus probes (3 images) -> focus model -> move to the corrected focus plane (1 image) -> four stigmator
    probes there (4 images) -> plane model -> jump (1 image) -> clean reference finisher.   9 images to the landing.
(B) no-jump baselines with the same episode machinery: hill climbs on the sharpness score, with and without the
    learned pair veto.
Everything is CLEAN: no brightness features (134, 136), no context, no absolute position / lattice size / volume id.

    python -u j08_zfirst.py [--workers 7] [--schemes cv5 lso]
NIGHT_SMOKE=1 shrinks everything (2 folds, 4 training volumes, 10 boosting rounds, every 3rd start, 3 workers).
"""
import argparse
import os
import time
import numpy as np
import nlib as L
from nlib import env

JOB = "j08_zfirst"
SMOKE = os.environ.get("NIGHT_SMOKE") == "1"
SM = "_smoke" if SMOKE else ""
VER = "v1"
REFCFG = {"fin": "ring", "crit": "lv", "pair": "pp", "thr": 0.2, "need_sharper": True}
IT = 10 if SMOKE else 200
BUDGETS = [25, 50] if SMOKE else [10, 12, 15, 20, 25, 30, 50]
SUB = 3 if SMOKE else 1                       # end-to-end: every SUB-th start (1 = every start)
Z2, XY2, CROSS2 = L.PATTERNS["z2"], L.PATTERNS["xy2"], L.PATTERNS["cross2"]
SCHEME_NAME = {"cv5": "the five official folds", "lso": "leave one acquisition day out (7 days)"}
NAMES = {
    "ref": "Clean reference: 8-image cross, jump, neighbour finish",
    "seq": "Focus first, plane model without history, jump, neighbour finish",
    "seqh": "Focus first, plane model with the three focus frames, jump, neighbour finish",
    "hill": "No jump: hill climb with step 1",
    "c2f": "No jump: hill climb with step 2, then step 1",
    "veto": "No jump: reference neighbour finisher run from the start",
    "c2fveto": "No jump: step-2 hill climb, then reference neighbour finisher",
}
JUMP, NOJUMP = ["ref", "seq", "seqh"], ["hill", "c2f", "veto", "c2fveto"]


# ------------------------------------------------------------------------------------------------ features
def centres_of(t, s, uz):
    """Centre after the focus correction: same stigmators as the start, focus moved by -round(predicted offset)."""
    c = s.copy()
    c[:, 0] = s[:, 0] - np.rint(uz).astype(int)
    return c, t.rows(c) >= 0


def hist_X(t, s, c):
    """The three earlier frames (start, start+2 focus, start-2 focus) as differences to the new centre, plus their
    focus offsets RELATIVE to the centre (integers the controller knows: it made those moves itself)."""
    fc = t.F[t.rows(c)][:, L.DIFF]
    cols, rel = [], []
    for d in (0, 2, -2):
        f = s.copy()
        f[:, 0] += d
        cols.append(t.F[t.rows(f)][:, L.DIFF] - fc)
        rel.append(f[:, 0] - c[:, 0])
    return np.hstack(cols + [np.stack(rel, 1)]).astype(np.float32)


def plane_X(t, s, c, hist):
    X = L.s1_X(t, c, XY2, "clean")
    return np.hstack([X, hist_X(t, s, c)]) if hist else X


# ------------------------------------------------------------------------------------------------ training tasks
def fit_task(task):
    """One boosted regressor, trained on task['tr'], predicting for every start of task['va'] volumes.
    kinds: z (focus model on the z2 pattern), cross (smoke-only clean 8-image cross), plane, planeh.
    Result cached as night/cache/j08<smoke>_*.npz.  Returns (task without payload, {vol: prediction per start})."""
    kind, tr, va, ax = task["kind"], task["tr"], task["va"], task["ax"]
    assert not set(tr) & set(va), "leakage: a predicted volume is in the training set"
    meta = {k: task[k] for k in ("kind", "scheme", "sname", "inner", "ax")}
    f = L.CACHE / f"j08{SM}_{kind}_{task['scheme']}_{task['sname']}_{task['inner']}_{ax}_{L._key(VER, SMOKE, tr, va, IT)}.npz"
    if f.exists():
        z = np.load(f)
        return meta, {v: z[v] for v in z.files}
    if kind in ("z", "cross"):
        pat = Z2 if kind == "z" else CROSS2
        X, Y, _ = L.s1_data(tr, pat, "clean")
    elif kind == "plane":                                   # every recorded position is a training centre
        X, Y, _ = L.s1_data(tr, XY2, "clean")
    else:                                                   # planeh: realistic centres from out-of-fold focus predictions
        X, Y = [], []
        for v in tr:
            assert v not in task["oof_src"][v], "leakage: inner focus model saw this volume"
            t = env.table(v)
            s = t.starts()
            c, ok = centres_of(t, s, task["uz_tr"][v])
            X.append(plane_X(t, s[ok], c[ok], True)); Y.append(c[ok].astype(np.float32))
        X, Y = np.vstack(X), np.vstack(Y)
    m = L.hgb_reg(IT).fit(X, Y[:, ax])
    out = {}
    for v in va:
        t = env.table(v)
        s = t.starts()
        if kind in ("z", "cross"):
            out[v] = m.predict(L.s1_X(t, s, pat, "clean"))
        else:
            c, ok = centres_of(t, s, task["uz_va"][v])
            u = np.full(len(s), np.nan)
            if ok.any():
                u[ok] = m.predict(plane_X(t, s[ok], c[ok], kind == "planeh"))
            out[v] = u
    tmp = f.with_suffix(f".tmp{os.getpid()}.npz")
    np.savez(tmp, **out); os.replace(tmp, f)
    return meta, out


def smoke_aux_file(scheme, v):
    return L.CACHE / f"j08_smoke_aux_{scheme}_{v}.npz"


def smoke_pair_task(task):
    return L.pair_fit_task(task)


# ------------------------------------------------------------------------------------------------ controllers
def ep_seq(V, s, uz, pred, ms):
    """Sequential probing. Every image is counted by Ep (look() is free only for a position already imaged)."""
    ep = L.Ep(V, s, ms)
    info, land = {"first_opt": -1, "moves": 0}, (99, 99, 99)
    s = ep.abs
    try:
        ep.move((s[0] + 2, s[1], s[2])); ep.move((s[0] - 2, s[1], s[2]))
        c = (s[0] - int(np.rint(uz)), s[1], s[2])
        ep.look(c)                                           # outside the area -> episode fails here (left area)
        for p in XY2:
            ep.look((c[0], c[1] + int(p[1]), c[2] + int(p[2])))
        land = tuple(int(c[i] - np.rint(pred[i])) for i in range(3))
        ep.look(land)
        resid = (-np.asarray(pred, float)) - (np.array(land) - np.array(c))
        info = L.ring(ep, land, resid, REFCFG)
    except L.Done:
        pass
    ep.stop()
    return (L.OUTC[ep.outcome], ep.steps, *ep.abs, *land, info["first_opt"], info["moves"], int(ep.opt_imaged), 0)


def climb(ep, b, step, crit):
    """First-improvement hill climb: image the six neighbours at +/-step one at a time, move as soon as one is sharper,
    last successful direction first. A position already imaged is never sharper than the current best (the best is the
    sharpest image so far), so it is skipped for free. Returns (best, out_of_budget)."""
    dirs = [(ax, sg) for ax in range(3) for sg in (1, -1)]
    last = None
    while True:
        rb, moved = ep.imgs[b], False
        for ax, sg in ([last] if last else []) + [d for d in dirs if d != last]:
            p = (b[0] + sg * step * int(L.E[ax][0]), b[1] + sg * step * int(L.E[ax][1]), b[2] + sg * step * int(L.E[ax][2]))
            if p in ep.imgs:
                continue
            if ep.left <= 1:                                 # keep one image to return to the best position
                return b, True
            if crit[ep.move(p)] > crit[rb]:                  # move() fails the episode if p is outside the area
                b, last, moved = p, (ax, sg), True
                break
        if not moved:
            return b, False


def ep_nojump(V, s, kind, ms):
    ep = L.Ep(V, s, ms)
    crit = V.crit["lv"]
    info = {"first_opt": -1, "moves": 0}
    try:
        b = ep.abs
        if kind == "veto":
            info = L.ring(ep, b, np.zeros(3), REFCFG)
        else:
            out = False
            if kind in ("c2f", "c2fveto"):
                b, out = climb(ep, b, 2, crit)
            if kind == "c2fveto" and not out:
                info = L.ring(ep, b, np.zeros(3), REFCFG)
            else:
                if not out and kind in ("hill", "c2f"):
                    b, out = climb(ep, b, 1, crit)
                L._finalize(ep, b)
    except L.Done:
        pass
    ep.stop()
    return (L.OUTC[ep.outcome], ep.steps, *ep.abs, 99, 99, 99, info["first_opt"], info["moves"], int(ep.opt_imaged), 0)


def e2e_task(task):
    scheme, v, predf = task
    z = np.load(predf)
    U, uz, P = z[f"{v}_cross"], z[f"{v}_uz"], {"seq": z[f"{v}_plane"], "seqh": z[f"{v}_planeh"]}
    if SMOKE:
        a = np.load(smoke_aux_file(scheme, v))
        aux = {"pp": a["pp"], "tri": a["tri"]}
    else:
        aux = L.load_aux(scheme, "clean", v)
    assert "pp" in aux, f"pair table missing for {scheme} {v}: the finisher would silently run without its veto"
    V = L.Vol(v, aux)
    idx = np.arange(len(V.t.starts()))[::SUB]
    starts = V.t.starts()[idx]
    out = {}
    for b in BUDGETS:
        for name in JUMP + NOJUMP:
            R = np.zeros((len(idx), 12), np.int16)
            for j, (i, s) in enumerate(zip(idx, starts)):
                if name == "ref":
                    o, st, fin, land, fo, mv, oi = L.episode(V, s, CROSS2, U[i], REFCFG, b)
                    R[j] = (o, st, *fin, *land, fo, mv, oi, 0)
                elif name in P:
                    R[j] = ep_seq(V, s, uz[i], P[name][i], b)
                else:
                    R[j] = ep_nojump(V, s, name, b)
            out[f"{name}_b{b}"] = R
    return scheme, v, out


# ------------------------------------------------------------------------------------------------ models for one scheme
def build_predictions(scheme, workers):
    """Returns (list of evaluated volumes, path of npz with <vol>_cross (n,3), <vol>_uz (n,), <vol>_plane, <vol>_planeh (n,3))."""
    sp = L.splits(scheme)
    if SMOKE:
        sp = [(n, tr[:4], va) for n, tr, va in sp[:2]]
    vols = sorted(v for _, _, va in sp for v in va)
    base = dict(scheme=scheme)
    zt = []
    for n, tr, va in sp:
        zt.append(dict(base, kind="z", sname=n, inner=-1, ax=0, tr=tr, va=va))
        for i in range(4):                                  # inner 4-way split grouped by volume -> out-of-fold focus predictions
            zt.append(dict(base, kind="z", sname=n, inner=i, ax=0, tr=[v for j, v in enumerate(tr) if j % 4 != i], va=[v for j, v in enumerate(tr) if j % 4 == i]))
        if SMOKE:
            zt += [dict(base, kind="cross", sname=n, inner=-1, ax=a, tr=tr, va=va) for a in range(3)]
    res = L.pmap(fit_task, zt, workers, f"{scheme} focus models")
    uz_va, uz_tr, src, cross = {}, {}, {}, {}
    for m, out in res:
        for v, u in out.items():
            if m["kind"] == "cross":
                cross.setdefault(v, np.zeros((len(u), 3)))[:, m["ax"]] = u
            elif m["inner"] < 0:
                uz_va[v] = u
            else:
                uz_tr.setdefault(m["sname"], {})[v] = u
    for t_ in zt:
        if t_["kind"] == "z" and t_["inner"] >= 0:
            for v in t_["va"]:
                src.setdefault(t_["sname"], {})[v] = t_["tr"]
    if not SMOKE:
        cross = L.s1_load(scheme, "cross2", "clean")
    pt = []
    for n, tr, va in sp:
        assert set(uz_tr[n]) == set(tr)
        for kind in ("plane", "planeh"):
            for a in range(3):
                d = dict(base, kind=kind, sname=n, inner=-1, ax=a, tr=tr, va=va, uz_va={v: uz_va[v] for v in va})
                if kind == "planeh":
                    d.update(uz_tr=uz_tr[n], oof_src=src[n])
                pt.append(d)
    res = L.pmap(fit_task, pt, workers, f"{scheme} plane models")
    P = {}
    for m, out in res:
        for v, u in out.items():
            P.setdefault((m["kind"], v), np.full((len(u), 3), np.nan))[:, m["ax"]] = u
    d = {}
    for v in vols:
        d[f"{v}_cross"], d[f"{v}_uz"], d[f"{v}_plane"], d[f"{v}_planeh"] = cross[v], uz_va[v], P[("plane", v)], P[("planeh", v)]
    f = L.OUT / JOB / f"pred_{scheme}.npz"
    np.savez_compressed(f, **d)
    if SMOKE:                                               # reduced pair tables under our own smoke name
        todo = [(n, tr, va) for n, tr, va in sp if not all(smoke_aux_file(scheme, v).exists() for v in va)]
        res = L.pmap(smoke_pair_task, [("clean", n, tr[:2], va, a) for n, tr, va in todo for a in range(3)], workers, f"{scheme} smoke pair tables")
        for n, tr, va in todo:
            for v in va:
                nrow = len(env.table(v).off)
                pp = np.full((nrow, 3, 2), np.nan, np.float32); tri = np.full((nrow, 3, 2, 3), np.nan, np.float32)
                for _, a, out in res:
                    if v in out:
                        pp[:, a], tri[:, a] = out[v]
                np.savez(smoke_aux_file(scheme, v), pp=pp, tri=tri)
    return vols, f


# ------------------------------------------------------------------------------------------------ analysis
def landing_arrays(vols, predf):
    z = np.load(predf)
    A = {k: [] for k in ("s", "weak", "cross", "seq", "seqh", "c1z", "out")}
    for v in vols:
        t = env.table(v)
        s = t.starts()
        c, ok = centres_of(t, s, z[f"{v}_uz"])
        A["s"].append(s); A["weak"].append(np.full(len(s), v in L.WEAK8)); A["c1z"].append(c[:, 0]); A["out"].append(~ok)
        A["cross"].append(s - np.rint(z[f"{v}_cross"]).astype(int))
        for k, key in (("seq", "plane"), ("seqh", "planeh")):
            p = z[f"{v}_{key}"]
            assert not np.isnan(p[ok]).any() and np.isnan(p[~ok]).all()
            land = np.full(s.shape, 99, int)
            land[ok] = c[ok] - np.rint(p[ok]).astype(int)
            A[k].append(land)
    return {k: (np.vstack(a) if a[0].ndim == 2 else np.concatenate(a)) for k, a in A.items()}


def land_stat(Ld, m=None):
    Ld = Ld if m is None else Ld[m]
    if len(Ld) == 0:
        return {"n": 0, "exact": float("nan"), "w1": float("nan"), "w2": float("nan"), "ax": [float("nan")] * 3}
    c = np.abs(Ld).max(1)
    return {"n": int(len(Ld)), "exact": float((c == 0).mean()), "w1": float((c <= 1).mean()), "w2": float((c <= 2).mean()),
            "ax": [float((Ld[:, a] == 0).mean()) for a in range(3)]}


def dtxt(bd):
    return f"{100 * bd[0]:+.1f} points ({100 * bd[1]:+.1f} to {100 * bd[2]:+.1f})"


def itxt(bd):
    return f"{bd[3]:+.2f} ({bd[4]:+.2f} to {bd[5]:+.2f})"


LAND_NAME = {"cross": "Clean 8-image cross (jump is image 8)", "seq": "Focus first, plane model without history (jump is image 9)",
             "seqh": "Focus first, plane model with the three focus frames (jump is image 9)"}


def scheme_section(scheme, vols, A, Rs, full):
    """Markdown + raw numbers for one split scheme. Rs: {name_bB: {vol: R}}."""
    js = {"landing": {}, "e2e": {}, "diff": {}}
    weak = A["weak"]
    body = ""
    rows = []
    for k in ("cross", "seq", "seqh"):
        st, sw, so = land_stat(A[k]), land_stat(A[k], weak), land_stat(A[k], ~weak)
        js["landing"][k] = {"all": st, "weak8": sw, "other32": so}
        rows.append([LAND_NAME[k], L.pct(st["exact"]), L.pct(st["w1"]), L.pct(st["w2"]), L.pct(st["ax"][0]), L.pct(st["ax"][1]), L.pct(st["ax"][2]), L.pct(sw["exact"]), L.pct(so["exact"])])
    js["landing"]["centre_left_area"] = float(A["out"].mean())
    js["landing"]["focus_exact_after_3_images"] = float((A["c1z"] == 0).mean())
    js["landing"]["focus_within1_after_3_images"] = float((np.abs(A["c1z"]) <= 1).mean())
    body += f"This table shows where the jump lands, before any finishing, for the three probing schemes on the same {len(weak)} episodes (models scored on volumes they never trained on; scheme: {SCHEME_NAME[scheme]}). \"Lands exactly\" means the jump lands on the optimum on all three axes. Distances are the largest error on any axis, in lattice steps. A focus-first episode whose corrected focus plane falls outside the imaging area counts as a miss.\n\n"
    body += L.md_table(["Probing scheme", "Lands exactly", "Lands within 1 step", "Lands within 2 steps", "Focus axis exact", "Stigmator x exact", "Stigmator y exact", "Lands exactly, weak 8 volumes", "Lands exactly, other 32"], rows)
    body += f"\nAfter only the start and the two focus probes (3 images), the focus model puts the new centre on the correct focus plane in {L.pct(js['landing']['focus_exact_after_3_images'])} of episodes and within one step in {L.pct(js['landing']['focus_within1_after_3_images'])}. The corrected plane falls outside the imaging area in {L.pct(js['landing']['centre_left_area'], 2)} of episodes; those episodes fail.\n\n"
    if full:
        rows = []
        cz = np.abs(A["c1z"])
        for lab, m in (("0 (correct focus plane)", cz == 0), ("1 step", cz == 1), ("2 or more steps", (cz >= 2))):
            m = m & ~A["out"]
            if m.any():
                r = [lab, L.pct(m.mean())]
                for k in ("seq", "seqh"):
                    r += [L.pct((np.abs(A[k][m][:, 1:]).max(1) == 0).mean()), L.pct((np.abs(A[k][m]).max(1) == 0).mean())]
                r.append(L.pct((np.abs(A["cross"][m][:, 1:]).max(1) == 0).mean()))
                rows.append(r)
        body += "This table splits the focus-first episodes by how far the corrected centre still is from the true focus plane, and shows how often both stigmators are then predicted exactly. The last column is the 8-image cross on the same episodes, for comparison.\n\n"
        body += L.md_table(["Focus error of the new centre", "Share of episodes", "Both stigmators exact, without history", "Whole landing exact, without history", "Both stigmators exact, with history", "Whole landing exact, with history", "Both stigmators exact, 8-image cross on the same episodes"], rows)
        body += "\nIf probing the stigmators in focus helps, the first row should beat the cross in the last column, and the rows below should be worse.\n\n"
        sd = np.abs(A["s"]).max(1)
        rows = [[d, int((sd == d).sum())] + [L.pct(land_stat(A[k], sd == d)[q]) for q in ("exact", "w1") for k in ("cross", "seq", "seqh")] for d in range(6) if (sd == d).any()]
        body += "This table shows the landing by how far the start is from the optimum (largest offset on any axis, in steps).\n\n"
        body += L.md_table(["Start distance", "Episodes", "Exact: 8-image cross", "Exact: focus first, no history", "Exact: focus first, with history", "Within 1: 8-image cross", "Within 1: focus first, no history", "Within 1: focus first, with history"], rows)
        body += "\nFar starts are where a cross taken out of focus has the least stigmator information, so this is where focus-first should gain if it gains at all.\n\n"
    for b in ([50, 25] if full else [50]):
        ref = Rs[f"ref_b{b}"]
        rows = []
        for name in JUMP + NOJUMP:
            S = L.summ(Rs[f"{name}_b{b}"])
            js["e2e"][f"{name}_b{b}"] = S
            if name == "ref":
                ex = ["reference", "reference"]
            else:
                bd = L.boot_diff(Rs[f"{name}_b{b}"], ref, n=300 if SMOKE else 2000)
                js["diff"][f"{name}_b{b}"] = [float(x) for x in bd]
                ex = [dtxt(bd), itxt(bd)]
            rows.append(L.e2e_row(NAMES[name], S, [L.pct(S["trunc"]), *ex]))
        body += f"This table shows complete episodes with a budget of {b} images ({L.summ(ref)['n']} episodes, {len(ref)} volumes, {SCHEME_NAME[scheme]}). Every image is counted, including the start image. The last two columns compare each controller with the clean reference on identical episodes; the range in brackets is a 95% interval from resampling volumes.\n\n"
        body += L.md_table(L.E2E_HEAD + ["Ran out of images", "Exact success minus reference", "Mean images minus reference"], rows)
        body += "\nA row is better than the reference only if its success interval lies above zero; a no-jump row that matches the reference would mean the learned jump is not needed.\n\n"
    if full:
        rows = [[NAMES[name]] + [L.pct(L.summ(Rs[f"{name}_b{b}"])["exact"]) for b in BUDGETS] for name in JUMP + NOJUMP]
        for name in JUMP + NOJUMP:
            for b in BUDGETS:
                js["e2e"].setdefault(f"{name}_b{b}", L.summ(Rs[f"{name}_b{b}"]))
        body += "This table shows exact success when every controller gets the same hard image budget (true reruns at each budget, not truncated logs).\n\n"
        body += L.md_table(["Controller"] + [f"{b} images" for b in BUDGETS], rows)
        body += "\nReading down a column compares jumping and not jumping at equal image counts.\n\n"
    return body, js


def verdict(js, b):
    e, d = js["e2e"], js["diff"]
    best_seq = max(("seq", "seqh"), key=lambda k: e[f"{k}_b{b}"]["exact"])
    best_nj = max(NOJUMP, key=lambda k: e[f"{k}_b{b}"]["exact"])
    s = f"- At {b} images: the clean reference reaches {L.pct(e[f'ref_b{b}']['exact'])} in {e[f'ref_b{b}']['images']:.1f} images. "
    s += f"The better focus-first variant ({NAMES[best_seq]}) reaches {L.pct(e[f'{best_seq}_b{b}']['exact'])} in {e[f'{best_seq}_b{b}']['images']:.1f} images, a difference of {dtxt(d[f'{best_seq}_b{b}'])}. "
    s += f"The best controller without a jump ({NAMES[best_nj]}) reaches {L.pct(e[f'{best_nj}_b{b}']['exact'])} in {e[f'{best_nj}_b{b}']['images']:.1f} images, a difference of {dtxt(d[f'{best_nj}_b{b}'])}.\n"
    return s


def judge(bd):
    return "better than" if bd[1] > 0 else ("worse than" if bd[2] < 0 else "not distinguishable from")


def margin_quirk():
    """Per volume: share of synthetic margin frames whose sharpness score exceeds that of the nearest recorded edge frame.
    Analysis only (uses the lattice size); nothing a controller sees."""
    out = {}
    for v in env.ALL_VOLS:
        t = env.table(v)
        mg = ~t.recorded
        e = np.array(t.half)
        edge = t.rows(np.clip(t.off[mg], -e, e))
        out[v] = float((t.F[mg, L.LV] > t.F[edge, L.LV]).mean())
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3 if SMOKE else 7)
    ap.add_argument("--schemes", nargs="+", default=["cv5"] if SMOKE else ["cv5", "lso"])
    a = ap.parse_args()
    W = min(a.workers, 3) if SMOKE else a.workers
    t0 = time.time()
    (L.OUT / JOB).mkdir(parents=True, exist_ok=True)
    print(f"[{JOB}] smoke={SMOKE} workers={W} schemes={a.schemes} boosting rounds={IT} budgets={BUDGETS}", flush=True)
    print(f"[{JOB}] plan per scheme: " + ("focus models (~1 min) -> plane models (~0.5 min) -> pair tables (~1 min) -> episodes (~0.3 min). Expected total about 3 min (smoke, laptop)." if SMOKE else
          "reference models (skipped when cached, else ~5 min) -> focus models (~2 min) -> plane models (~5 min) -> episodes (~3 min). Expected total 15 to 30 min on 16 threads."), flush=True)
    sections, summary, verd, npz = {}, {"smoke": SMOKE, "budgets": BUDGETS, "schemes": a.schemes}, "", {}
    for k, scheme in enumerate(a.schemes):
        print(f"[{JOB}] scheme {k + 1}/{len(a.schemes)}: {scheme}  elapsed {time.time() - t0:.0f}s", flush=True)
        if not SMOKE:
            L.s1_run(scheme, ["cross2"], ["clean"], workers=W)
            L.pair_run(scheme, ["clean"], workers=W)
        vols, predf = build_predictions(scheme, W)
        print(f"[{JOB}] {scheme}: models done, elapsed {time.time() - t0:.0f}s; now {len(vols)} volumes x {len(BUDGETS)} budgets x {len(JUMP + NOJUMP)} controllers", flush=True)
        res = L.pmap(e2e_task, [(scheme, v, str(predf)) for v in vols], W, f"{scheme} episodes")
        Rs = {}
        for _, v, out in res:
            for name, R in out.items():
                Rs.setdefault(name, {})[v] = R
                npz[f"{scheme}__{name}__{v}"] = R
        if scheme == "cv5" and not SMOKE:                   # harness check: our reference loop must equal L.replay
            chk = L.replay([("ref", "cv5", "cross2", "clean", "", "clean", REFCFG, 50)], workers=W, tag="reference check")["ref"]
            same = all(np.array_equal(chk[v], Rs["ref_b50"][v]) for v in vols)
            summary["reference_matches_shared_replay"] = bool(same)
            print(f"[{JOB}] reference loop equals shared replay: {same}", flush=True)
        A = landing_arrays(vols, predf)
        body, js = scheme_section(scheme, vols, A, Rs, full=(k == 0))
        sections[scheme], summary[scheme] = body, js
        for b in ([50, 25] if k == 0 else [50]):
            verd += verdict(js, b).replace("- At", f"- ({SCHEME_NAME[scheme]}) At")
        e = js["e2e"]
        print(f"[{JOB}] {scheme} budget 50: " + "  ".join(f"{n} {L.pct(e[f'{n}_b50']['exact'])}/{e[f'{n}_b50']['images']:.1f}img" for n in JUMP + NOJUMP), flush=True)
        print(f"[{JOB}] {scheme} landing exact: " + "  ".join(f"{n} {L.pct(js['landing'][n]['all']['exact'])}" for n in ("cross", "seq", "seqh")), flush=True)
    np.savez_compressed(L.OUT / JOB / "episodes.npz", **npz)
    L.save_json(JOB, "summary.json", summary)

    s0 = a.schemes[0]
    j0 = summary[s0]
    d50 = {n: j0["diff"][f"{n}_b50"] for n in JUMP[1:] + NOJUMP}
    best_nj = max(NOJUMP, key=lambda n: j0["e2e"][f"{n}_b50"]["exact"])
    best_seq = max(("seq", "seqh"), key=lambda n: j0["e2e"][f"{n}_b50"]["exact"])
    body = ""
    if SMOKE:
        body += "**SMOKE RUN: reduced models and episodes. These numbers are not results.**\n\n"
    body += "**What was asked.** (A) The reference controller photographs a cross of six probes around the start (two steps along focus and along each stigmator), then a model predicts the whole offset and the stage jumps: the jump is image 8. Here the probing is done in two rounds instead. First the start and two focus probes (3 images) feed a focus model. The controller moves to the corrected focus plane (image 4), takes four stigmator probes there (images 5 to 8), and a second \"plane\" model predicts the remaining offset on all three axes; the jump is image 9 (image 8 when the corrected plane is one already photographed). Two plane models were tried: one that sees only the five images taken in the corrected plane, and one that also sees the three earlier focus frames, as differences to the new centre, together with how far along focus each of them is from the new centre. The second one is trained on centres produced by a focus model that never saw the training volume in question (an inner 4-way split by volume), so it learns from realistic focus errors. (B) Controllers that never jump: they only walk to sharper neighbours.\n\n"
    body += "After the jump, every jumping controller uses the same clean reference finisher: it photographs neighbours one step away, moves to one that has a higher sharpness score (the logarithm of the normalised image variance) unless a learned image-pair check says the step went away from the optimum, and stops when no neighbour is accepted. No model here sees brightness-level features, magnification or step size, the volume, the absolute position, or the size of the recorded lattice.\n\n"
    body += "**The no-jump controllers.** \"Hill climb with step 1\" photographs the six neighbours of the best position one at a time, moves as soon as one has a higher sharpness score (trying the last successful direction first), and stops when all six are rejected. \"Step 2, then step 1\" does the same with two-step moves until none improves, then with one-step moves. \"Reference neighbour finisher run from the start\" is the reference's own finisher (sharpness plus the learned pair check) with no probes and no jump. \"Step-2 hill climb, then reference neighbour finisher\" combines the two. A move that leaves the imaging area ends the episode as a failure; no controller looks for the edge.\n\n"
    body += "**Short answer.**\n\n" + verd
    body += f"- Focus first versus the cross (budget 50, {SCHEME_NAME[s0]}): without history it is {judge(d50['seq'])} the reference, with history it is {judge(d50['seqh'])} the reference, judged by the 95% interval of the paired difference.\n"
    body += f"- Jump versus no jump (budget 50): the best no-jump controller is {judge(d50[best_nj])} the reference ({dtxt(d50[best_nj])} in exact success, {itxt(d50[best_nj])} images). The equal-budget table below gives the same comparison at every image count.\n\n"
    for scheme in a.schemes:
        body += f"#### Results with {SCHEME_NAME[scheme]}\n\n" + sections[scheme]
    body += "**What this means for the controller.** "
    body += f"The better focus-first variant changes exact success by {dtxt(d50[best_seq])} and mean images by {itxt(d50[best_seq])} against the clean reference at a 50-image budget. "
    body += "Adopt it only if that success interval is above zero in both split schemes; otherwise the extra image is not paid back. "
    body += f"The best no-jump controller changes exact success by {dtxt(d50[best_nj])} and mean images by {itxt(d50[best_nj])}; if that is clearly negative, the learned jump is worth keeping at equal image counts.\n\n"
    body += "**Not tested.** Probe steps other than 2. Re-probing focus after the stigmator correction (a third round). Using the plane model's confidence to skip the finisher. A plane model trained separately for each size of focus error. The no-jump controllers use only the normalised-variance sharpness score and the reference pair check; other clean sharpness scores are covered elsewhere in the survey. The inner split used for the history model groups by volume, not by acquisition day, so under the leave-one-day-out scheme its training centres are slightly more accurate than the ones it meets at test time."
    if "lso" not in a.schemes:
        body += " The leave-one-acquisition-day-out repeat was not run in this job."
    body += "\n"
    mq = margin_quirk()
    hi = [f"{v} {L.pct(x, 0)}" for v, x in sorted(mq.items(), key=lambda kv: -kv[1]) if x > 0.25]
    qtxt = ("| Margin frames can score sharper than the edge | The synthetic frames outside the recorded lattice are blurred copies of the nearest edge frame, yet their normalised-variance sharpness score is higher than that edge frame's in part of the volumes"
            f" (share of margin frames scoring higher, volumes above 25%: {', '.join(hi) if hi else 'none'}; median over all 40 volumes {L.pct(float(np.median(list(mq.values()))), 0)}). | A climb on this score is pulled outward and leaves the area; conversely a controller could read 'sharper but blurrier-looking' as an edge marker. | Not used. Hill climbs that walk out are counted as failures (J08). |")
    body += f"\n**Side observation (not used by any controller).** Where the no-jump climbs leave the area, the sharpness score rises outward at the edge of the lattice: the synthetic margin frames score higher than the recorded edge frame they were copied from in {len(hi)} of 40 volumes for more than a quarter of their margin frames. This is the known brightness-drift weakness of the normalised-variance score, not a property a real microscope would necessarily share.\n"
    summary["margin_sharper_than_edge_share"] = mq
    L.save_json(JOB, "summary.json", summary)
    L.write_section(JOB, 2, "Focus first, then stigmators; and not jumping at all", body, quirks=qtxt)
    print(f"[{JOB}] finished in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
