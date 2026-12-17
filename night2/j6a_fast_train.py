"""J6a step 5a: rebuild P2's policy-C stage models for the five cv5 folds as saved model files (P2 kept only predictions).

    python night2/j6a_fast_train.py                 20 tasks (5 folds x 4 stages), parallel processes, 1 thread each
    python night2/j6a_fast_train.py --fold 0 --stage 0      one task

For fold f and stage k: the policy-C trajectories of the training volumes are rebuilt from P2's cached inner (out-of-fold)
predictions (p2v1_cv5_{A_k0,A_k1,C_k2,C_k3}_f<f>_g<g>), exactly as night2/p2_stages.run moved them; the stage-k outer
model (3 regressors, same settings, random_state 0) is fitted on all training trajectories at stage k; its predictions on
the held-out volumes are compared with P2's cached outer predictions (..._go_...).  P2's Traj.active is changed in place
when a group is moved on, so an outer task pickled after some inner results of the same stage trained without those groups'
stays/left-area episodes (and early stopping's validation split then differs).  --moved tries such variants (from the
timing in night2/out/p2/p2_cv5.log); the first exact match is saved.  Saved: <out>/stage_f<f>_k<k>.joblib.
"""
import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import p2_stages as S                                          # noqa: E402

P2C = Path(os.environ.get("J6_P2CACHE", HERE / "out" / "j6" / "inputs" / "p2cache"))
OUT = HERE / "out" / "j6" / "fast_models"
ACTS = S.POLICIES["C"]["acts"]


def tagpol(k):
    return "A" if k < 2 else "C"


def cached(k, name, g):
    z = np.load(P2C / f"p2v1_cv5_{tagpol(k)}_k{k}_{name}_g{g}_it200.npz")
    return {v: z[v] for v in z.files}


def task(fold, k, variants=((),)):
    import env
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    t0 = time.time()
    name, tr, va = S.splits("cv5")[fold]
    groups = {g: [v for j, v in enumerate(tr) if j % 4 == g] for g in range(4)}
    groups["o"] = va
    T = {(g, v): S.Traj(env.table(v), env.table(v).starts(), "C") for g, vs in groups.items() for v in vs}
    for kk in range(k):                                           # move every trajectory on with P2's own predictions
        for g, vs in groups.items():
            u = cached(kk, name, g)
            for v in vs:
                T[(g, v)].advance(u[v], ACTS[kk])
    r = T[(0, groups[0][0])].r
    want = cached(k, name, "o")
    res, mods = {}, {}
    for variant in variants:                                       # variant = groups already moved on at stage k (race)
        X, Y = [], []
        for g in range(4):
            vd = dict(variant)
            uk = cached(k, name, g) if g in vd else None
            for jv, v in enumerate(groups[g]):
                tj = T[(g, v)]
                act = tj.active.copy()
                if uk is not None and jv < vd[g]:                                # P2 (A's jump for k < 2, C's jump after) moved this group:
                    a = act                                       # its stays and left-area episodes were already inactive
                    st = np.zeros(len(act), bool)
                    st[a] = (np.rint(uk[v][a]).astype(int) == 0).all(1)
                    pos = tj.imgs[:, tj.r] - np.where(a[:, None], np.rint(np.nan_to_num(uk[v])).astype(int), 0)
                    out = a & ~st & ~tj.t.in_area(pos)
                    act = a & ~st & ~out
                X.append(S.stage_X(tj.t, tj.imgs[act], r)); Y.append(tj.imgs[act, r].astype(np.float32))
        X, Y = np.vstack(X), np.vstack(Y)
        ms = [HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                            random_state=0).fit(X, Y[:, ax]) for ax in range(3)]
        dmax, nbad, ntot = 0.0, 0, 0
        for v in va:
            tj = T[("o", v)]
            act = tj.active
            if not act.any():
                continue
            up = np.stack([m.predict(S.stage_X(tj.t, tj.imgs[act], r)) for m in ms], 1)
            w = want[v][act]
            dmax = max(dmax, float(np.abs(up - w).max()))
            nbad += int((np.rint(up) != np.rint(w)).any(1).sum()); ntot += int(act.sum())
        vn = "plain" if not variant else "moved" + ",".join(f"{g}:{c}" for g, c in variant)
        res[vn] = (dmax, nbad, ntot, len(Y)); mods[vn] = ms
        print(f"[f{fold} k{k}] variant {vn}: {len(Y)} training rows; held-out max |pred - P2| = {dmax:.2e}, "
              f"rounded differs in {nbad}/{ntot}; {time.time() - t0:.0f}s", flush=True)
        if dmax == 0.0:
            break
    best = min(res, key=lambda q: res[q][0])
    OUT.mkdir(parents=True, exist_ok=True)
    fo = OUT / f"stage_f{fold}_k{k}.joblib"
    if fo.exists():
        old = joblib.load(fo)
        if old["check"][old["variant"]][0] <= res[best][0]:
            print(f"[f{fold} k{k}] kept the saved model (variant {old['variant']}, max diff {old['check'][old['variant']][0]:.2e})", flush=True)
            return fold, k, best, res[best], time.time() - t0
    joblib.dump({"models": mods[best], "fold": fold, "stage": k, "r": r, "train_vols": tr,
                 "variant": best, "check": res}, OUT / f"stage_f{fold}_k{k}.joblib")
    return fold, k, best, res[best], time.time() - t0


def run_all(workers):
    import subprocess
    import threading
    t0 = time.time()
    jobs = [(f, k) for k in (3, 2, 1, 0) for f in range(5)]          # big stages first
    print(f"{len(jobs)} tasks on {workers} processes, 1 thread each. Estimate ~{len(jobs) * 1.5 / workers * 2:.0f}-"
          f"{len(jobs) * 3 / workers * 2:.0f} min (one or two variants per task)", flush=True)
    envv = dict(os.environ, OMP_NUM_THREADS="1")
    pend, run, done = list(jobs), [], 0
    lock = threading.Lock()

    def pump(p, tag):
        for line in p.stdout:
            print(f"{line.rstrip()}   ({time.time() - t0:.0f}s total)", flush=True)
    ths = []
    while pend or run:
        while pend and len(run) < workers:
            f, k = pend.pop(0)
            p = subprocess.Popen([sys.executable, "-u", __file__, "--fold", str(f), "--stage", str(k)], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, env=envv)
            th = threading.Thread(target=pump, args=(p, (f, k))); th.start(); ths.append(th)
            run.append(p)
        time.sleep(2)
        for p in [q for q in run if q.poll() is not None]:
            run.remove(p); done += 1
            if p.returncode:
                print(f"TASK FAILED (exit {p.returncode})", flush=True)
            el = time.time() - t0
            print(f"--- {done}/{len(jobs)} tasks done, {el:.0f}s elapsed, ~{el / done * (len(jobs) - done) :.0f}s left (rough)", flush=True)
    [t.join() for t in ths]
    print(f"all done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--stage", type=int)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--moved", nargs="*", default=[], help="variants to try, e.g. 0,1:3 0 = group 0 and the first 3 volumes of group 1 moved on; then group 0")
    a = ap.parse_args()
    if a.fold is not None:
        # a variant: comma list of groups moved on, each "g" (all its volumes) or "g:c" (its first c volumes, P2's loop order)
        vs = [tuple((int(x.split(":")[0]), int(x.split(":")[1]) if ":" in x else 99) for x in m.split(",")) for m in a.moved] or [()]
        print(task(a.fold, a.stage, vs), flush=True)
    else:
        run_all(a.workers)
