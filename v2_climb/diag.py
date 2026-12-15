"""Triplet-model quality out-of-fold on held-out TRAINING volumes (inner fold 2)."""
import ctrl as C
from common import *
tr = list(env.FOLDS[0]["train"])
a, b = inner_folds(tr)[2]
m2 = C.m2_model(a)
print("vol  | exact-offset accuracy of round(pred) by Chebyshev distance of centre 0,1,2,3 | pred at optimum | lnv rank of optimum among 7 | #strict lnv local maxima within Cheb2")
tot = {d: [] for d in range(4)}
for v in b:
    t = env.table(v)
    c = t.off[np.abs(t.off).max(1) <= 3]
    X = C.x_tri(t.F[t.rows(c)], t.F[t.rows(c + EZ)], t.F[t.rows(c - EZ)], np.tile(t.context(), (len(c), 1)))
    o = pred3(m2, X); ok = (np.rint(o) == c).all(1); ch = np.abs(c).max(1)
    for d in range(4): tot[d] += list(ok[ch == d])
    i0 = np.where(ch == 0)[0][0]
    S = t.F[:, LNV]
    rank = 1 + sum(S[t.rows([d])[0]] > S[t.rows([[0, 0, 0]])[0]] for d in C.N6)
    c2 = t.off[np.abs(t.off).max(1) <= 2]
    lm = [tuple(p) for p in c2 if all(S[t.rows([p + d])[0]] < S[t.rows([p])[0]] for d in C.N6)]
    axerr = [100 * (np.rint(o[ch <= 2, k]) == c[ch <= 2, k]).mean() for k in range(3)]
    print(v[-2:], " ".join(f"{100 * ok[ch == d].mean():5.1f}" for d in range(4)), "|", np.round(o[i0], 2), "|", rank, "|", lm, "| per-axis acc Cheb<=2:", np.round(axerr), flush=True)
print("all", " ".join(f"{100 * np.mean(tot[d]):5.1f}" for d in range(4)))
