"""Stage-1 idea comparison on TRAINING volumes only (fold-0 train list, inner GroupKFold by volume).
    python v2_stage1/s1_exp.py <config names...>"""
import sys, time
import numpy as np
from sklearn.model_selection import GroupKFold
from s1lib import *

TR = env.FOLDS[0]["train"]
NSPLIT = 1

def run(name, geom="cross2", mode="base", cols=FULL, kind="reg", **kw):
    t0 = time.time()
    Xa, Ya, G = build(TR, GEOM[geom], mode, cols)
    lands = []
    for k, (tr, te) in enumerate(GroupKFold(4).split(Xa, groups=G)):
        if k >= NSPLIT: break
        if kind == "reg":
            p = pred(fit_reg(Xa[tr], Ya[tr], **kw), Xa[te])
        elif kind == "seeds":
            p = np.mean([pred(fit_reg(Xa[tr], Ya[tr], seed=s, **kw), Xa[te]) for s in range(3)], 0)
        elif kind == "wt":          # weight hard cases: residual-based reweighting from a quick first pass
            m0 = fit_reg(Xa[tr], Ya[tr], it=100)
            r = np.abs(Ya[tr] - pred(m0, Xa[tr])).max(1)
            p = pred(fit_reg(Xa[tr], Ya[tr], w=1 + 2 * np.clip(r, 0, 2), **kw), Xa[te])
        elif kind == "clf":
            p = np.zeros((len(te), 3))
            for a in range(3):
                c = HistGradientBoostingClassifier(max_iter=kw.get("it", 120), learning_rate=0.1, max_leaf_nodes=15, l2_regularization=1.0).fit(Xa[tr], Ya[tr][:, a].astype(int))
                pr = c.predict_proba(Xa[te])
                p[:, a] = c.classes_[pr.argmax(1)]
        elif kind == "et":
            from sklearn.ensemble import ExtraTreesRegressor
            et = ExtraTreesRegressor(200, max_features=0.3, min_samples_leaf=2, n_jobs=2, random_state=0).fit(Xa[tr], Ya[tr])
            p = 0.5 * et.predict(Xa[te]) + 0.5 * pred(fit_reg(Xa[tr], Ya[tr], **kw), Xa[te])
        lands.append(Ya[te] - np.rint(p))
        print(f"   .. {name} split {k} done {time.time()-t0:.0f}s  exact/w1/w2 = %.1f %.1f %.1f" % score(lands[-1]), flush=True)
    L = np.vstack(lands)
    ax = "  per-axis exact " + " ".join(f"{100*(L[:,a]==0).mean():.1f}" for a in range(3))
    print(f"RESULT {name:34s} imgs {len(GEOM[geom])+2}  nfeat {Xa.shape[1]:5d}  exact %5.1f  w1 %5.1f  w2 %5.1f" % score(L) + ax + f"  [{time.time()-t0:.0f}s]", flush=True)

CFG = {
    "z2s1_base":       dict(geom="z2s1"),
    "cross2z1_base":   dict(geom="cross2+z1"),
    "hyb":             dict(mode="hyb"),
    "base":            dict(),
    "pairs":           dict(mode="pairs"),
    "pairs_compact":   dict(mode="pairs", cols=COMPACT),
    "norm":            dict(mode="norm"),
    "norm_compact":    dict(mode="norm", cols=COMPACT),
    "norm_big":        dict(mode="norm", it=600, lr=0.05, leaves=31),
    "normc_big":       dict(mode="norm", cols=COMPACT, it=600, lr=0.05, leaves=31),
    "normc_seeds":     dict(mode="norm", cols=COMPACT, kind="seeds", it=300, lr=0.08),
    "normc_wt":        dict(mode="norm", cols=COMPACT, kind="wt"),
    "normc_clf":       dict(mode="norm", cols=COMPACT, kind="clf"),
    "normc_et":        dict(mode="norm", cols=COMPACT, kind="et"),
    "g_z2s1":          dict(mode="norm", cols=COMPACT, geom="z2s1"),
    "g_z1s2":          dict(mode="norm", cols=COMPACT, geom="z1s2"),
    "g_cross1":        dict(mode="norm", cols=COMPACT, geom="cross1"),
    "g_skew":          dict(mode="norm", cols=COMPACT, geom="skew"),
    "g_zx_zy":         dict(mode="norm", cols=COMPACT, geom="zx_zy"),
    "g_cross2+zdiag":  dict(mode="norm", cols=COMPACT, geom="cross2+zdiag"),
    "g_cross2+z1":     dict(mode="norm", cols=COMPACT, geom="cross2+z1"),
}
for n in sys.argv[1:]:
    run(n, **CFG[n])
