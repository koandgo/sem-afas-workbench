"""Stage-1 landing quality of the cached final model on the fold-0 held-out volumes (all starts)."""
import joblib
import train_m1 as T
from s1lib import *
tr, te = env.FOLDS[0]["train"], env.FOLDS[0]["val"]
m = joblib.load(T.m1_path(tr))
assert m["vols"] == sorted(tr)
Xa, Ya, G = build(te, T.PROBES, "hyb")
L = Ya - np.rint(pred(m["models"], Xa))
print("fold0 held-out, all starts n=%d: exact %.1f  within-1 %.1f  within-2 %.1f" % ((len(L),) + score(L)), flush=True)
for i, v in enumerate(te):
    print("  ", v, "%.1f %.1f %.1f" % score(L[G == i]), flush=True)
