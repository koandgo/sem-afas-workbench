"""Finish model: inner tuning on training volumes and final fit.
    python v2_stage1/train_fin.py final [fold]      fit on all training volumes (OOF landings), cache
    python v2_stage1/train_fin.py inner K [fold]    fit on inner half A, roll out on inner half B (training volumes only)"""
import sys, time, joblib
import numpy as np
import train_m1 as T
from s1lib import *
import finish as Fz

P = lambda *a: print(*a, flush=True)


def fin_path(vols): return T.CACHE / f"fin_{T.TAG}_{vols_key(vols)}.joblib"


def oof_by_vol(vols):
    z = np.load(T.oof_path(vols))
    assert list(z["vols"]) == sorted(vols), "OOF cache does not match training volumes"
    return {v: z["oof"][z["G"] == i] for i, v in enumerate(z["vols"])}


def train_final(vols):
    X, Y = Fz.gen(sorted(vols), oof_by_vol(vols), T.PROBES)
    fin = Fz.fit_finish(X, Y, log=P)
    fin["vols"] = sorted(vols)
    joblib.dump(fin, fin_path(vols))
    return fin


def rollout(ctrl, vols, max_starts, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for v in vols:
        t = env.table(v); st = t.starts()
        if max_starts < len(st): st = st[np.sort(rng.choice(len(st), max_starts, replace=False))]
        for s in st:
            ep = env.TableEp(t, s)
            try: ctrl(ep)
            except env.Done: pass
            ep.stop(); rows.append((v, ep.outcome, ep.steps, ep._abs, tuple(s)))
    return env._summ(rows)


def inner(vols, k, max_starts=30):
    fm = joblib.load(T.CACHE / f"m1fold{k}_{T.TAG}_{vols_key(vols)}.joblib")
    A, B = fm["train_vols"], fm["test_vols"]
    assert set(A) | set(B) == set(vols)
    ob = oof_by_vol(vols)
    X, Y = Fz.gen(A, ob, T.PROBES)
    fin = Fz.fit_finish(X, Y, log=P)
    joblib.dump(fin, T.CACHE / f"fin_inner{k}_{T.TAG}_{vols_key(vols)}.joblib")
    tune(vols, k, max_starts)


def tune(vols, k, max_starts=30, grid=None):
    fm = joblib.load(T.CACHE / f"m1fold{k}_{T.TAG}_{vols_key(vols)}.joblib")
    fin = joblib.load(T.CACHE / f"fin_inner{k}_{T.TAG}_{vols_key(vols)}.joblib")
    grid = grid or [(0.6, 5), (0.8, 5), (0.9, 6)]
    for thr, kmax in grid:
        t0 = time.time()
        s = rollout(Fz.make_ctrl(fm["models"], fin, T.PROBES, thr=thr, kmax=kmax), fm["test_vols"], max_starts)
        P(f"INNER{k} thr {thr} kmax {kmax}: exact {100*s['exact_success']:.1f}  w1 {100*s['within1']:.1f}  steps {s['mean_steps']:.2f}  wrong {100*s['wrong_stop']:.1f} left {100*s['left_area']:.1f}  n={s['n_episodes']}  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "final":
        train_final(env.FOLDS[int(sys.argv[2]) if len(sys.argv) > 2 else 0]["train"])
    else:
        vols = env.FOLDS[int(sys.argv[3]) if len(sys.argv) > 3 else 0]["train"]
        (inner if mode == "inner" else tune)(vols, int(sys.argv[2]))
