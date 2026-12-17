"""J1: v3_clean (A) and the reorder finish (B) under three splits: cv5, lso (days held out), r2o (raster -> outward).

    python night2/j1_baseline.py                       all parts (5 cv5 folds, 7 lso days, 1 r2o), up to 7 at a time
    python night2/j1_baseline.py --part cv5:0          one part (worker); parts: cv5:0..4, lso:<day>, r2o:0
    python night2/j1_baseline.py --report              section.md and tables from the saved arrays (seconds)

Controllers (both use v3_clean's probes, jump and order-blind ranker, move if sharper AND ranker > 0.2):
    A   v3_clean's check order (jump rounding remainder)           = fc02_skip.simulate(order="v3")
    B   direction model orders the checks, no early stop            = fc02_skip.simulate(order="model", tau=0)
Every part trains on its own training volumes only.  Caches are keyed by the md5 of the sorted training volumes:
    models_<key>.joblib   jump + ranker (v3_clean/ctrl.fit_models)  dir_all_<key>.joblib   direction models (fc02)
cv5 models are read (never written) from v3_clean/cache and finish/cache when present; everything new goes to
night2/out/j1/cache.  Dumps (s, u, P as fc01 writes them) go to night2/out/j1/dump/<split>/<vol>.npz.
Budgets 10, 12, 15, 20, 25 are TRUE reruns (simulate with max_steps = budget), not truncation.
r2o: trained on vol_01..13, scored on vol_14..40; vol_01..13 in the r2o rows are the cv5 results.
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "v3_clean")); sys.path.insert(0, str(ROOT / "finish"))
OUT = HERE / "out" / "j1"
CACHE = OUT / "cache"
REF_MODELS = ROOT / "v3_clean" / "cache"          # read only
REF_DIR = ROOT / "finish" / "cache"               # read only
REF_DUMP = ROOT / "finish" / "dump"               # read only (equality check for cv5)
BUDGETS = [50, 25, 20, 15, 12, 10]
DAYS = {"03-29": range(1, 8), "04-03": range(8, 14), "08-24": range(14, 16), "08-27": range(16, 18),
        "10-08": range(18, 25), "10-29": range(25, 32), "10-31": range(32, 41)}
DAY_OF = {f"vol_{i:02d}": d for d, r in DAYS.items() for i in r}
CHOOSING = ("03-29", "08-24", "10-08", "10-31")
ALL = [f"vol_{i:02d}" for i in range(1, 41)]
RASTER = ALL[:13]
OUTWARD = ALL[13:]
CTRLS = ("A", "B")
LABEL = {"A": "A v3_clean", "B": "B reorder"}


def key(vols):
    import hashlib
    return hashlib.md5(",".join(sorted(vols)).encode()).hexdigest()[:10]


def parts():
    import env
    P = [(f"cv5:{f}", sorted(env.FOLDS[f]["train"]), sorted(env.FOLDS[f]["val"])) for f in range(5)]
    P += [(f"lso:{d}", sorted(v for v in ALL if DAY_OF[v] != d), sorted(v for v in ALL if DAY_OF[v] == d)) for d in DAYS]
    P += [("r2o:0", RASTER, OUTWARD)]
    for name, tr, va in P:
        assert not set(tr) & set(va), name
    return P


# ------------------------------------------------------------------------------------------------ models (keyed)
def get_models(tr, say):
    import joblib
    import ctrl as C
    k = key(tr)
    for d in (REF_MODELS, CACHE):
        f = d / f"models_{k}.joblib"
        if f.exists():
            m = joblib.load(f)
            assert m["train_vols"] == sorted(tr), f
            say(f"jump + ranker loaded from {f.parent.parent.name}/{f.parent.name}/{f.name}")
            return m
    C.CACHE = CACHE                                  # fit_models writes only here
    CACHE.mkdir(parents=True, exist_ok=True)
    m = C.fit_models(tr, verbose=True)
    assert m["train_vols"] == sorted(tr)
    say("jump + ranker trained")
    return m


def get_dir(tr, prog):
    import joblib
    import fc02_skip as S
    f = REF_DIR / f"dir_all_{key(tr)}.joblib"
    if f.exists():
        prog(f"direction models loaded from finish/cache/{f.name}")
        return joblib.load(f)
    S.CACHE = CACHE                                  # fit_dir_models writes only here
    CACHE.mkdir(parents=True, exist_ok=True)
    return S.fit_dir_models(tr, "all", time.time(), prog)


# ------------------------------------------------------------------------------------------------ simulate (tracked)
def simulate(t, s, u, P, models, tau, pthr=0.2, max_steps=50, order="model", info=None):
    """fc02_skip.simulate copied (only the branches J1 uses), plus: nopt = image count at which the current best first
    became the optimum (-1 if never).  Results are checked against fc02_skip.simulate in the cv5 smoke test."""
    import ctrl as C
    from fc02_skip import DIRS, ND, LV, keep
    lv, F = t.F[:, LV], t.F
    n_ep = len(s)
    b = [tuple(s[i] - np.rint(u[i]).astype(int)) for i in range(n_ep)]
    seen = [{tuple(s[i])} | {tuple(s[i] + p) for p in C.CROSS} for i in range(n_ep)]
    n = np.full(n_ep, 7); ok = np.zeros(n_ep, int); here = list(b)
    hint = [(-u[i]) - (np.array(b[i]) - s[i]) for i in range(n_ep)]
    rej = [set() for _ in range(n_ep)]
    held = [{q} for q in b]
    first = np.ones(n_ep, bool)
    nopt = np.full(n_ep, -1)
    act = []
    for i in range(n_ep):
        if b[i] not in seen[i]:
            n[i] += 1; seen[i].add(b[i]); here[i] = b[i]
        if t.in_area([b[i]])[0]:
            act.append(i)
            if b[i] == (0, 0, 0):
                nopt[i] = n[i]
    n8 = n.copy()                                    # images when the finish begins (start, probes, landing)
    row = lambda p: t.rows([p])[0]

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
                if p not in rej[i]:
                    c.append((d, p))
            cand.append(c)
        need = [k for k, i in enumerate(act) if cand[k] and not first[i] and not any(p in seen[i] for _, p in cand[k])]
        Q = np.zeros((len(act), 6))
        if need and models is not None:
            xx = X[need].reshape(len(need), 6 * ND)
            for d in range(6):
                Q[need, d] = models[d].predict_proba(xx[:, keep(d)])[:, 1]
        nxt = []
        for k, i in enumerate(act):
            c = cand[k]
            if not c or max_steps - n[i] <= 1:
                continue
            if order == "v3":
                h = hint[i]
                pref = [2 * ax + (0 if h[ax] >= 0 else 1) for ax in np.argsort(-np.abs(h))]
                cd = dict(c)
                d = next(q for q in pref + [q ^ 1 for q in pref] if q in cd)
                p = cd[d]
                if p not in seen[i]:
                    n[i] += 1; seen[i].add(p); here[i] = p
                    if not t.in_area([p])[0]:
                        b[i] = None; continue
                test(i, d, p); nxt.append(i); continue
            free = [(d, p) for d, p in c if p in seen[i]]
            if free:
                test(i, *free[0]); nxt.append(i); continue
            if first[i]:
                h = hint[i]
                d, p = max(c, key=lambda q: abs(h[q[0] // 2]) + (10 if (h[q[0] // 2] >= 0) == (q[0] % 2 == 0) else 0))
                first[i] = False
            else:
                d, p = max(c, key=lambda q: Q[k, q[0]])
                if Q[k, d] < tau:
                    continue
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


def episode_array(ok, n, info, land):
    """Columns: 0 success, 1 images, 2-4 final offset (99 = left the area), 5-7 landing offset, 8 images when the finish
    begins, 9 image count when the current best first became the optimum (-1 never), 10 optimum imaged, 11 optimum held."""
    fin = np.array([(99, 99, 99) if q is None else q for q in info["b"]], int)
    saw = np.array([(0, 0, 0) in q for q in info["seen"]]); hel = np.array([(0, 0, 0) in q for q in info["held"]])
    return np.column_stack([ok, n, fin, land, info["n8"], info["nopt"], saw, hel]).astype(np.int16)


# ------------------------------------------------------------------------------------------------ worker
def worker(pname, check=False):
    import env
    from fc01_patterns import build
    t0 = time.time()
    split, tag = pname.split(":")
    name, tr, va = next(p for p in parts() if p[0] == pname)
    total = 2 + 6 + len(va) * len(CTRLS) * len(BUDGETS)
    done = [0]

    def prog(msg):
        done[0] += 1
        el = time.time() - t0
        print(f"[{pname}] step {done[0]}/{total}: {msg}; {el:.0f}s elapsed, ~{el / done[0] * (total - done[0]):.0f}s left", flush=True)

    print(f"[{pname}] train {len(tr)} volumes (key {key(tr)}), score {len(va)}: {','.join(v[-2:] for v in va)}", flush=True)
    models = get_models(tr, prog)
    ddir = OUT / "dump" / split
    ddir.mkdir(parents=True, exist_ok=True)
    U = {}
    for vid in va:
        s, u, P = build(vid, models)
        np.savez(ddir / f"{vid}.npz", s=s, u=u, P=P, train_key=key(tr))
        U[vid] = (s, u, P)
        if split == "cv5" and (REF_DUMP / f"{vid}.npz").exists():
            z = np.load(REF_DUMP / f"{vid}.npz")
            assert np.array_equal(z["s"], s) and np.allclose(z["u"], u) and np.allclose(z["P"], P, equal_nan=True), vid
    prog(f"dumps written ({'equal to finish/dump' if split == 'cv5' and REF_DUMP.exists() else 'new'})")
    dirm = get_dir(tr, prog)
    done[0] = 8
    res = {}
    for vid in va:
        t = env.table(vid)
        s, u, P = U[vid]
        land = s - np.rint(u).astype(int)
        for c in CTRLS:
            for B in BUDGETS:
                info = {}
                ok, n = simulate(t, s, u, P, dirm if c == "B" else None, 0.0, max_steps=B, order="model" if c == "B" else "v3", info=info)
                if B == 50:
                    res[f"{c}_{vid}"] = episode_array(ok, n, info, land)
                    if check:                                  # smoke test: the copy must equal fc02_skip.simulate
                        from fc02_skip import simulate as sim0
                        ok0, n0 = sim0(t, s, u, P, dirm if c == "B" else None, 0.0, order="model" if c == "B" else "v3")
                        assert np.array_equal(ok0, ok) and np.array_equal(n0, n), (vid, c)
                else:
                    res[f"{c}_b{B}_{vid}"] = np.column_stack([ok, n]).astype(np.int16)
                prog(f"{vid} {c} budget {B:2d}: {100 * ok.mean():5.1f}% / {n.mean():5.2f}")
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "parts" / f"{pname.replace(':', '_')}.npz", **res)
    print(f"[{pname}] done in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ driver
def run_all(only=None, conc=7, threads=2):
    P = [p[0] for p in parts()]
    if only:
        P = [p for p in P if p.split(":")[0] in only]
    todo = [p for p in P if not (OUT / "parts" / f"{p.replace(':', '_')}.npz").exists()]
    print(f"{len(todo)} parts to run ({len(P) - len(todo)} already saved), {conc} at a time, {threads} threads each. "
          f"Estimate: cv5 ~3 min (cached models), lso ~20-25 min (trains), r2o ~10 min.", flush=True)
    t0 = time.time()
    envv = dict(os.environ, OMP_NUM_THREADS=str(threads))
    queue, running, failed, finished = list(todo), [], [], [0]
    lock = threading.Lock()

    def pump(p, nm):
        for line in p.stdout:
            print(line.rstrip(), flush=True)
        rc = p.wait()
        with lock:
            finished[0] += 1
            if rc:
                failed.append(nm)
            el = time.time() - t0
            print(f"=== part {nm} finished (rc {rc}); {finished[0]}/{len(todo)} parts done, {el / 60:.1f} min elapsed", flush=True)

    while queue or running:
        running = [(p, th) for p, th in running if th.is_alive()]
        while queue and len(running) < conc:
            nm = queue.pop(0)
            p = subprocess.Popen([sys.executable, "-u", __file__, "--part", nm], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=envv)
            th = threading.Thread(target=pump, args=(p, nm)); th.start()
            running.append((p, th))
        time.sleep(2)
    if failed:
        raise SystemExit(f"failed parts: {failed}")
    print(f"all parts done in {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------------------------------------ report
def load():
    """R[split][ctrl] = {vol: (n_ep, 12) array}; Bd[split][ctrl][budget] = {vol: (n_ep, 2)}.  r2o raster vols = cv5."""
    R, Bd = {}, {}
    for f in sorted((OUT / "parts").glob("*.npz")):
        split = f.stem.split("_")[0]
        z = np.load(f)
        for k in z.files:
            p = k.split("_")
            c, vid = p[0], "_".join(p[-2:])
            if len(p) == 3:
                R.setdefault(split, {}).setdefault(c, {})[vid] = z[k]
            else:
                Bd.setdefault(split, {}).setdefault(c, {}).setdefault(int(p[1][1:]), {})[vid] = z[k]
    if "r2o" in R and "cv5" in R:
        for c in CTRLS:
            for v in RASTER:
                R["r2o"][c][v] = R["cv5"][c][v]
                for B in Bd["r2o"][c]:
                    Bd["r2o"][c][B][v] = Bd["cv5"][c][B][v]
    return R, Bd


def save_split_npz(R, Bd):
    for sp in R:
        d = {}
        for c in R[sp]:
            for v, a in R[sp][c].items():
                d[f"{c}|50|{v}"] = a
            for B in Bd[sp][c]:
                for v, a in Bd[sp][c][B].items():
                    d[f"{c}|{B}|{v}"] = a
        np.savez_compressed(OUT / f"{sp}.npz", **d)


def boot(Va, Vb, vols, nb=2000):
    """Paired bootstrap over volumes (as night/nlib.boot_diff): a - b in points and images, 95% interval."""
    na = np.array([len(Va[v]) for v in vols], float)
    de = np.array([Va[v][:, 0].sum() - Vb[v][:, 0].sum() for v in vols], float)
    di = np.array([Va[v][:, 1].astype(float).sum() - Vb[v][:, 1].astype(float).sum() for v in vols])
    idx = np.random.default_rng(0).integers(0, len(vols), (nb, len(vols)))
    be, bi = de[idx].sum(1) / na[idx].sum(1), di[idx].sum(1) / na[idx].sum(1)
    return (100 * de.sum() / na.sum(), *(100 * np.percentile(be, [2.5, 97.5])), di.sum() / na.sum(), *np.percentile(bi, [2.5, 97.5]))


def stats(V, BV, vols):
    A = np.vstack([V[v] for v in vols])
    fin = np.abs(A[:, 2:5]).max(1)
    o = dict(n=len(A), exact=100 * A[:, 0].mean(), img=A[:, 1].mean(), p90=np.percentile(A[:, 1], 90),
             w1=100 * (fin <= 1).mean(), w2=100 * (fin <= 2).mean())
    for B in (10, 12, 15, 20, 25):
        o[f"b{B}"] = 100 * np.concatenate([BV[B][v][:, 0] for v in vols]).mean()
    return o


def report():
    R, Bd = load()
    save_split_npz(R, Bd)
    sps = [s for s in ("cv5", "lso", "r2o") if s in R and all(len(R[s][c]) == 40 for c in CTRLS)]
    choosing = [v for v in ALL if DAY_OF[v] in CHOOSING]
    L = []
    L.append("# J1: baseline table under three splits")
    L.append("")
    L.append("All 40 volumes, every start (25,346 episodes), 50-image budget, table replay. A = `v3_clean`; B = reorder finish "
             "(direction model orders the neighbour checks, no early stop). Budget columns are true reruns at that budget. "
             "Within 1/2 = largest offset on any knob. r2o: vol_01-13 use cv5 models (raster columns repeat cv5); vol_14-40 use models trained on vol_01-13 only.")
    L.append("")
    L.append("| split | ctrl | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | raster 01-13 | outward 14-40 | choosing days |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for sp in sps:
        for c in CTRLS:
            o = stats(R[sp][c], Bd[sp][c], ALL)
            g = {nm: stats(R[sp][c], Bd[sp][c], vs) for nm, vs in (("r", RASTER), ("o", OUTWARD), ("c", choosing))}
            L.append(f"| {sp} | {LABEL[c]} | {o['exact']:.1f}% | {o['img']:.2f} / {o['p90']:.0f} | {o['w1']:.1f}% | {o['w2']:.1f}% | "
                     + " | ".join(f"{o[f'b{B}']:.1f}%" for B in (10, 12, 15, 20, 25))
                     + " | " + " | ".join(f"{g[k]['exact']:.1f}% / {g[k]['img']:.2f}" for k in "roc") + " |")
    L.append("")
    L.append("B minus A, paired on identical episodes, 95% interval from resampling volumes (2000 draws):")
    L.append("")
    L.append("| split | exact (points) | images |")
    L.append("|---|---|---|")
    for sp in sps:
        d = boot(R[sp]["B"], R[sp]["A"], ALL)
        L.append(f"| {sp} | {d[0]:+.2f} ({d[1]:+.2f} to {d[2]:+.2f}) | {d[3]:+.2f} ({d[4]:+.2f} to {d[5]:+.2f}) |")
    # ---------------- image breakdown for B
    L.append("")
    L.append("## Where B's images go (landing distance = sum of steps over the three knobs)")
    L.append("")
    L.append("| split | landing | share | success | mean images | finish images | images after best = optimum |")
    L.append("|---|---|---|---|---|---|---|")
    for sp in [s for s in ("cv5", "lso") if s in sps]:
        A = np.vstack([R[sp]["B"][v] for v in ALL])
        l1 = np.abs(A[:, 5:8]).sum(1)
        for k in range(4):
            m = (l1 == k) if k < 3 else (l1 >= 3)
            aft = A[m, 1] - A[m, 9]
            h = A[m, 9] >= 0
            L.append(f"| {sp} | {k}{'+' if k == 3 else ''} | {100 * m.mean():.1f}% | {100 * A[m, 0].mean():.1f}% | {A[m, 1].mean():.2f} | "
                     f"{(A[m, 1] - A[m, 8]).mean():.2f} | {aft[h].mean():.2f} (in {100 * h.mean():.0f}% that held it) |")
        h = A[:, 9] >= 0
        L.append(f"| {sp} | all | 100% | {100 * A[:, 0].mean():.1f}% | {A[:, 1].mean():.2f} | {(A[:, 1] - A[:, 8]).mean():.2f} | "
                 f"{(A[h, 1] - A[h, 9]).mean():.2f} (in {100 * h.mean():.0f}%); {(A[h, 1] - A[h, 9]).sum() / len(A):.2f} per episode |")
    L.append("")
    L.append("| split | median images | 90th pct | share over 25 images | share over 35 |")
    L.append("|---|---|---|---|---|")
    for sp in [s for s in ("cv5", "lso") if s in sps]:
        n = np.concatenate([R[sp]["B"][v][:, 1] for v in ALL])
        L.append(f"| {sp} | {np.median(n):.0f} | {np.percentile(n, 90):.0f} | {100 * (n > 25).mean():.1f}% | {100 * (n > 35).mean():.1f}% |")
    # ---------------- outcomes for B under lso
    if "lso" in sps:
        L.append("")
        L.append("## Outcomes, B under lso (share of all episodes in the row)")
        L.append("")
        L.append("| volumes | exact | within 1 | within 2 | misses | held, then left | imaged, not taken | never imaged | left area |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for nm, vs in (("all 40", ALL), ("raster 01-13", RASTER), ("outward 14-40", OUTWARD), ("choosing days", choosing)):
            A = np.vstack([R["lso"]["B"][v] for v in vs])
            d = np.abs(A[:, 2:5]).max(1); miss = d > 0; saw, held = A[:, 10] == 1, A[:, 11] == 1
            L.append(f"| {nm} | {100 * (d == 0).mean():.1f}% | {100 * (d <= 1).mean():.1f}% | {100 * (d <= 2).mean():.1f}% | {100 * miss.mean():.1f}% | "
                     f"{100 * (miss & held).mean():.1f}% | {100 * (miss & saw & ~held).mean():.1f}% | {100 * (miss & ~saw).mean():.1f}% | {100 * (d == 99).mean():.1f}% |")
        L.append("")
        L.append("## Per volume under lso, choosing days (exact / images)")
        L.append("")
        L.append("| vol | day | A | B | | vol | day | A | B |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        cells = [f"{v[-2:]} | {DAY_OF[v]} | {100 * R['lso']['A'][v][:, 0].mean():.1f}% / {R['lso']['A'][v][:, 1].mean():.1f} | "
                 f"{100 * R['lso']['B'][v][:, 0].mean():.1f}% / {R['lso']['B'][v][:, 1].mean():.1f}" for v in choosing]
        h = (len(cells) + 1) // 2
        for i in range(h):
            L.append(f"| {cells[i]} | | {cells[i + h] if i + h < len(cells) else ' | | | '} |")
    txt = "\n".join(L)
    (OUT / "tables.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    # reference checks (printed, not in the section)
    print("\nREFERENCE CHECKS")
    if "cv5" in sps:
        for c, ref in (("A", "85.2% / 17.85"), ("B", "87.2% / 16.55")):
            o = stats(R["cv5"][c], Bd["cv5"][c], ALL)
            print(f"  cv5 {c}: {o['exact']:.2f}% / {o['img']:.3f}  (reference {ref})  n={o['n']}")
    if "lso" in sps:
        o = stats(R["lso"]["A"], Bd["lso"]["A"], ALL)
        print(f"  lso A: {o['exact']:.2f}% / {o['img']:.3f}  (night j22 'new' lso: 83.0% / 18.74)")
        f = ROOT / "night" / "out" / "j22_final" / "R.npz"
        if f.exists():
            z = np.load(f)
            dv = [(v, 100 * (R["lso"]["A"][v][:, 0].mean() - (z[f"cross2|b|lso|50__{v}"][:, 0] == 0).mean())) for v in ALL if DAY_OF[v] in CHOOSING]
            same = sum(np.array_equal(R["lso"]["A"][v][:, 0] == 1, z[f"cross2|b|lso|50__{v}"][:, 0] == 0) for v in ALL)
            print(f"  lso A vs night j22, per volume: {same}/40 volumes identical episode by episode; largest gaps (choosing days) "
                  + ", ".join(f"{v[-2:]} {d:+.1f}" for v, d in sorted(dv, key=lambda x: -abs(x[1]))[:5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part")
    ap.add_argument("--check", action="store_true", help="with --part: also compare against fc02_skip.simulate")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--only", nargs="*", help="splits to run, e.g. cv5 lso")
    ap.add_argument("--conc", type=int, default=7)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.report:
        return report()
    if a.part:
        return worker(a.part, check=a.check)
    run_all(a.only, a.conc, a.threads)
    report()


if __name__ == "__main__":
    main()
