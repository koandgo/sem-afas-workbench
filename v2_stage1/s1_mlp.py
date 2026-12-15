"""Stage-1 comparisons with the fast MLP (inner split of TRAINING volumes: GroupKFold(4), folds 0 and 1)."""
import sys, time
import numpy as np
from sklearn.model_selection import GroupKFold
from s1lib import *
from mlp import MLP, Ens

TR = env.FOLDS[0]["train"]
def run(name, geom="cross2", mode="norm", cols=FULL, n=1, nsplit=2, **kw):
    t0 = time.time()
    Xa, Ya, G = build(TR, GEOM[geom], mode, cols)
    Lr, Lc, Lb = [], [], []
    for k, (tr, te) in enumerate(GroupKFold(4).split(Xa, groups=G)):
        if k >= nsplit: break
        r, p = Ens(n, **kw).fit(Xa[tr], Ya[tr]).predict(Xa[te])
        cls = p.argmax(-1) - 5
        ev = (p * np.arange(-5, 6)).sum(-1)
        Lr.append(Ya[te] - np.rint(r)); Lc.append(Ya[te] - cls); Lb.append(Ya[te] - np.rint(0.5 * r + 0.5 * ev))
    f = lambda L: "%5.1f %5.1f %5.1f" % score(np.vstack(L))
    print(f"RESULT {name:26s} imgs {len(GEOM[geom])+2} nfeat {Xa.shape[1]:5d} | reg-round {f(Lr)} | argmax-class {f(Lc)} | blend {f(Lb)}  [{time.time()-t0:.0f}s]", flush=True)

CFG = {
    "base_full": dict(mode="base"), "pairs_full": dict(mode="pairs"), "norm_full": dict(mode="norm"),
    "base_compact": dict(mode="base", cols=COMPACT), "norm_compact": dict(mode="norm", cols=COMPACT),
    "norm_full_e80": dict(epochs=80), "norm_full_h768": dict(h=768), "norm_full_ens3": dict(n=3),
    "norm_full_drop3": dict(drop=0.3, noise=0.1),
}
for g in GEOM: CFG["g_" + g] = dict(geom=g)
for n in sys.argv[1:]:
    run(n, **CFG[n])
