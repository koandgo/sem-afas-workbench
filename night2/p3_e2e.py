"""P3: policies C and D (night2/p2_stages.py) handed to the reorder finish, end to end, against J1's B.

    python night2/p3_e2e.py --split cv5 [--workers 1]     all units of a split (cv5, lso, r2o); parts cached
    python night2/p3_e2e.py --report                      section tables from the saved parts

Controllers (all: reorder finish, tau 0, move only if sharper AND ranker > 0.2; J1's B rules):
  ref      J1's B: cross +-2, v3_clean jump, finish.  Must reproduce J1 (cv5 87.19% / 16.553).
  C, D     the P2 policy runs to its last landing (at most 8 images), then the finish starts there.  Every image the
           policy took is known to the finish: a neighbour already imaged is compared at no cost.  Images counted as
           env.py (start = 1, any move = 1, a position already imaged is free, one return to the final position).
  *_R3     J4's walk limit: the finish never checks or accepts a position more than 3 steps (largest knob) from the
           landing it was handed.
Budgets 10/12/15/20/25 are TRUE reruns of the finish with max_steps = budget (no policy uses more than 8 images first).
Inputs: J1's dumps (cv5: night2/out/p1/dump = finish/dump; lso, r2o: night2/out/p3/j1/dump/<split>, copied from Jess),
J1's direction models (night2/out/p1/cache, night2/out/p3/j1/cache), P2 episodes night2/out/p2/p2_<split>_<pol>.npz.
r2o: vol_14-40 only (J1's convention: the raster rows repeat cv5).
Saved: night2/out/p3/{cv5,lso,r2o}.npz in J1's layout, keys <ctrl>|<budget>|<vol> (budget 50: J1's 12 columns, column 5-7
= the landing handed to the finish, column 8 = images when the finish starts), plus <ctrl>|mf|<vol> = no image before
the finish was a synthetic margin frame (evaluation bookkeeping only).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "v3_clean")); sys.path.insert(0, str(ROOT / "finish"))
import j1_baseline as J1                                       # noqa: E402
import p2_stages as S                                          # noqa: E402

OUT = HERE / "out" / "p3"
P2 = HERE / "out" / "p2"
BUDGETS = [50, 25, 20, 15, 12, 10]
CTRLS = ["ref", "ref_R3", "C", "C_R3", "D", "D_R3"]
ALL, RASTER, OUTWARD, DAY_OF, CHOOSING = J1.ALL, J1.RASTER, J1.OUTWARD, J1.DAY_OF, J1.CHOOSING


def dump_dir(sp):
    return HERE / "out" / "p1" / "dump" if sp == "cv5" else OUT / "j1" / "dump" / sp


_MC = {}


def load_dir(tr):
    import joblib
    k = J1.key(tr)
    if k not in _MC:
        for d in (HERE / "out" / "p1" / "cache", OUT / "j1" / "cache"):
            f = d / f"dir_all_{k}.joblib"
            if f.exists():
                _MC[k] = joblib.load(f); break
        else:
            raise FileNotFoundError(k)
    return _MC[k]


# ------------------------------------------------------------------------------------------------ simulate
def simulate(t, P, models, init, R=None, pthr=0.2, max_steps=50, info=None):
    """j3_stop.simulate with the 'ref' rule (= J1's B = fc02_skip order "model", tau 0), started from init =
    (b, seen, n, hint, here) as fc02_skip's init argument, plus J4's walk limit R from the handed landing."""
    from fc02_skip import DIRS, ND, LV, keep
    lv, F = t.F[:, LV], t.F
    b, seen, n, hint, here = list(init[0]), [set(q) for q in init[1]], np.array(init[2]), [np.array(h, float) for h in init[3]], list(init[4])
    n_ep = len(b)
    land = [None if q is None else np.array(q) for q in b]
    ok = np.zeros(n_ep, int)
    rej = [set() for _ in range(n_ep)]
    held = [{q} for q in b]
    first = np.ones(n_ep, bool)
    nopt = np.full(n_ep, -1)
    act = []
    for i in range(n_ep):
        if b[i] is None:
            continue
        if b[i] not in seen[i]:
            n[i] += 1; seen[i].add(b[i]); here[i] = b[i]
        if t.in_area([b[i]])[0]:
            act.append(i)
            if b[i] == (0, 0, 0):
                nopt[i] = n[i]
        else:
            b[i] = None
    n8 = n.copy()
    row = lambda p: t.rows([p])[0]
    inbox = (lambda i, p: True) if R is None else (lambda i, p: np.abs(np.array(p) - land[i]).max() <= R)

    def test(i, d, p):
        rb, rp = row(b[i]), row(p)
        if lv[rp] > lv[rb] and P[rb, d] > pthr:
            rej[i].add(b[i]); hint[i] = hint[i] - DIRS[d]; b[i] = p; held[i].add(p)
            if p == (0, 0, 0) and nopt[i] < 0:
                nopt[i] = n[i]
        else:
            rej[i].add(p)

    while act:
        X = np.full((len(act), 6, ND), np.nan, np.float32)
        cand = []
        for k, i in enumerate(act):
            fb = F[row(b[i]), :ND]
            c = []
            for d in range(6):
                p = tuple(np.array(b[i]) + DIRS[d])
                if p in seen[i] and t.in_area([p])[0]:
                    X[k, d] = F[row(p), :ND] - fb
                if p not in rej[i] and inbox(i, p):
                    c.append((d, p))
            cand.append(c)
        need = [k for k, i in enumerate(act) if cand[k] and not first[i] and not any(p in seen[i] for _, p in cand[k])]
        Q = np.zeros((len(act), 6))
        if need:
            xx = X[need].reshape(len(need), 6 * ND)
            for d in range(6):
                Q[need, d] = models[d].predict_proba(xx[:, keep(d)])[:, 1]
        nxt = []
        for k, i in enumerate(act):
            c = cand[k]
            if not c or max_steps - n[i] <= 1:
                continue
            free = [(d, p) for d, p in c if p in seen[i]]
            if free:
                test(i, *free[0]); nxt.append(i); continue
            if first[i]:
                h = hint[i]
                d, p = max(c, key=lambda q: abs(h[q[0] // 2]) + (10 if (h[q[0] // 2] >= 0) == (q[0] % 2 == 0) else 0))
                first[i] = False
            else:
                d, p = max(c, key=lambda q: Q[k, q[0]])
            n[i] += 1; seen[i].add(p); here[i] = p
            if not t.in_area([p])[0]:
                b[i] = None; continue
            test(i, d, p); nxt.append(i)
        act = nxt
    for i in range(n_ep):
        if b[i] is None:
            continue
        if here[i] != b[i]:
            n[i] += 1
        ok[i] = int(b[i] == (0, 0, 0))
    if info is not None:
        info.update(b=list(b), seen=seen, held=held, nopt=nopt, n8=n8)
    return ok, n


def init_cross(t, s, u):
    """Exactly fc02_skip.simulate's default start (start + six probes, landing s - rint(u), here = landing)."""
    import ctrl as C
    b = [tuple(int(x) for x in s[i] - np.rint(u[i]).astype(int)) for i in range(len(s))]
    seen = [{tuple(s[i])} | {tuple(s[i] + p) for p in C.CROSS} for i in range(len(s))]
    hint = [(-u[i]) - (np.array(b[i]) - s[i]) for i in range(len(s))]
    mf = np.array([all(t.recorded[t.rows([q])[0]] for q in seen[i] | {b[i]} if t.in_area([q])[0]) for i in range(len(s))])
    return (b, seen, np.full(len(s), 7), hint, list(b)), mf


def init_policy(t, V, pol):
    """The policy's last landing (all its images: at most 8), every position it imaged, images used, hint = rounding
    remainder of the stage estimate that produced the landing, the microscope's position = last image taken."""
    imgs, taken, landing, U = V["imgs"], V["taken"], V["landing"], V["U"]
    acts = S.POLICIES[pol]["acts"]
    col_stage, c = {}, 1 + len(S.POLICIES[pol]["init"])
    for k, a in enumerate(acts):
        if a == "jump":
            col_stage[c] = k; c += 1
        else:
            c += 2
    n_ep, m = imgs.shape[:2]
    b, seen, cnt, hint, here, mf = [], [], np.zeros(n_ep, int), [], [], np.ones(n_ep, bool)
    for i in range(n_ep):
        sn, cn, cur, cur_c, lf, last = set(), 0, None, None, False, None
        for j in range(m):
            if not taken[i, j]:
                continue
            p = tuple(int(x) for x in imgs[i, j])
            if p not in sn:
                if cn + 1 > S.MAXIMG:
                    break
                cn += 1; sn.add(p); last = p
                if not t.in_area([p])[0]:
                    lf = True; break
                if not t.recorded[t.rows([p])[0]]:
                    mf[i] = False
            if landing[i, j]:
                cur, cur_c = p, j
        if cur is None and not lf:                   # the first estimate rounded to "stay": the start is the landing
            cur, cur_c = tuple(int(x) for x in imgs[i, 0]), None
        if lf:
            b.append(None); hint.append(np.zeros(3))
        else:
            u = U[i, col_stage[cur_c] if cur_c is not None else 0]
            b.append(cur); hint.append(np.rint(u) - u)
        seen.append(sn); cnt[i] = cn; here.append(last)
    return (b, seen, cnt, hint, here), mf


def copy_init(init):
    return (list(init[0]), [set(q) for q in init[1]], np.array(init[2]), [np.array(h) for h in init[3]], list(init[4]))


# ------------------------------------------------------------------------------------------------ units
def units(split):
    if split == "cv5":
        return [(f"f{i}", sorted(f["train"]), v) for i, f in enumerate(__import__("env").FOLDS) for v in sorted(f["val"])]
    if split == "lso":
        return [(d, tr, v) for d, tr, va in S.splits("lso") for v in va]
    return [("r2o", RASTER, v) for v in OUTWARD]


def unit_file(split, v):
    return OUT / "parts" / split / f"{v}.npz"


def run_unit(arg):
    split, tr, v = arg
    import env
    f = unit_file(split, v)
    if f.exists():
        return v, 0.0
    t0 = time.time()
    t = env.table(v)
    z = np.load(dump_dir(split) / f"{v}.npz")
    s, u, P = z["s"], z["u"], z["P"]
    assert np.array_equal(s, t.starts())
    if "train_key" in z.files:
        assert str(z["train_key"]) == J1.key(tr)
    models = load_dir(tr)
    inits = {}
    inits["ref"] = init_cross(t, s, u)
    for pol in ("C", "D"):
        zz = np.load(P2 / f"p2_{split}_{pol}.npz")
        V = {w: zz[f"{v}|{w}"] for w in ("imgs", "taken", "landing", "U")}
        assert np.array_equal(zz[f"{v}|s"], s)
        inits[pol] = init_policy(t, V, pol)
    res = {}
    for c in CTRLS:
        base = c.split("_")[0]
        init, mf = inits[base]
        R = 3 if c.endswith("_R3") else None
        land = np.array([(99, 99, 99) if q is None else q for q in init[0]], int)
        res[f"{c}|mf"] = mf
        info = {}
        ok, n = simulate(t, P, models, copy_init(init), R=R, max_steps=50, info=info)
        res[f"{c}|50"] = J1.episode_array(ok, n, info, land)
        for B in BUDGETS[1:]:
            # true rerun: an episode that used at most B images at budget 50 never met the budget check, so its rerun is
            # identical; only the others are rerun with max_steps = B (checked against J1's budget arrays for ref).
            okb, nb = ok.copy(), n.copy()
            idx = np.where(n > B)[0]
            if len(idx):
                sub = (tuple([init[0][i] for i in idx]), [init[1][i] for i in idx], init[2][idx], [init[3][i] for i in idx], [init[4][i] for i in idx])
                o2, n2 = simulate(t, P, models, copy_init(sub), R=R, max_steps=B)
                okb[idx], nb[idx] = o2, n2
            res[f"{c}|{B}"] = np.column_stack([okb, nb]).astype(np.int16)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, **res)
    return v, time.time() - t0


def run(split, workers):
    from multiprocessing import Pool
    U = units(split)
    t0 = time.time()
    nep = {v: len(__import__("env").table(v).starts()) for _, _, v in U}
    tot = sum(nep.values()); done = 0
    print(f"[p3 {split}] {len(U)} volumes, {tot} episodes, {len(CTRLS)} controllers x {len(BUDGETS)} budgets, {workers} processes", flush=True)
    U = sorted(U, key=lambda x: -nep[x[2]])
    with Pool(workers) as pool:
        for v, dt in pool.imap_unordered(run_unit, [(split, tr, v) for _, tr, v in U]):
            done += nep[v]; el = time.time() - t0
            z = np.load(unit_file(split, v))
            msg = "  ".join(f"{c} {100 * z[f'{c}|50'][:, 0].mean():5.1f}%/{z[f'{c}|50'][:, 1].mean():5.2f}" for c in CTRLS)
            print(f"[p3 {split}] {v} ({dt:.0f}s): {msg}; {el:.0f}s elapsed, ~{el / done * (tot - done):.0f}s left", flush=True)
    d = {}
    for _, _, v in units(split):
        z = np.load(unit_file(split, v))
        for k in z.files:
            c, B = k.split("|")
            d[f"{c}|{B}|{v}"] = z[k]
    np.savez_compressed(OUT / f"{split}.npz", **d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.split:
        run(a.split, a.workers)
    if a.report:
        import p3_report
        p3_report.main()
