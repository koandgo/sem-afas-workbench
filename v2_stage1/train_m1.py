"""Train + cache stage 1 (cross step 2, 'norm' compact features, HGB regressors).
    python v2_stage1/train_m1.py final|oof [fold]"""
import sys, time, joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from s1lib import *

CACHE = Path(__file__).resolve().parent / "cache"
TAG = "hyb_cross2_v1"
PROBES = GEOM["cross2"]


def m1_path(vols): return CACHE / f"m1_{TAG}_{vols_key(vols)}.joblib"
def oof_path(vols): return CACHE / f"oof_{TAG}_{vols_key(vols)}.npz"


def train_final(vols):
    t0 = time.time()
    Xa, Ya, G = build(sorted(vols), PROBES, "hyb")
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    ms = []
    for a in range(3):
        ms.append(H(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(Xa, Ya[:, a]))
        print(f"final axis {a} fitted  {time.time()-t0:.0f}s", flush=True)
    joblib.dump({"models": ms, "vols": sorted(vols), "tag": TAG}, m1_path(vols))


def train_oof(vols, nfold=2, it=120):
    """Out-of-fold fractional predictions for every start of every training volume (order = sorted vols, t.starts())."""
    t0 = time.time()
    vs = sorted(vols)
    Xa, Ya, G = build(vs, PROBES, "hyb")
    oof = np.zeros_like(Ya)
    for k, (tr, te) in enumerate(GroupKFold(nfold).split(Xa, groups=G)):
        m = fit_reg(Xa[tr], Ya[tr], it=it, lr=0.15)
        oof[te] = pred(m, Xa[te])
        joblib.dump({"models": m, "train_vols": sorted({vs[g] for g in G[tr]}), "test_vols": sorted({vs[g] for g in G[te]})}, CACHE / f"m1fold{k}_{TAG}_{vols_key(vols)}.joblib")
        print(f"oof fold {k} done {time.time()-t0:.0f}s   exact/w1/w2 %.1f %.1f %.1f" % score(Ya[te] - np.rint(oof[te])), flush=True)
    print("OOF all: exact/w1/w2 %.1f %.1f %.1f" % score(Ya - np.rint(oof)), flush=True)
    np.savez(oof_path(vols), oof=oof, G=G, vols=np.array(vs))


if __name__ == "__main__":
    vols = env.FOLDS[int(sys.argv[2]) if len(sys.argv) > 2 else 0]["train"]
    (train_final if sys.argv[1] == "final" else train_oof)(vols)
