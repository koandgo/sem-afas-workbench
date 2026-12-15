"""Which scalar 'quality score' is the best local objective? TRAINING volumes only, learned scores out-of-fold by volume."""
from common import *
import itertools
tr = list(env.FOLDS[0]["train"])
N6 = [EZ, -EZ, EX, -EX, EY, -EY]
N26 = [np.array(d) for d in itertools.product((-1, 0, 1), repeat=3) if any(d)]
t0 = time.time()
learned = {}
for k, (a, b) in enumerate(inner_folds(tr)):
    X = np.vstack([np.hstack([env.table(v).F, np.tile(env.table(v).context(), (len(env.table(v).F), 1))]) for v in a])
    off = np.vstack([env.table(v).off for v in a]).astype(float)
    near = np.abs(off).max(1) <= 4
    m_l2 = hgb(150).fit(X[near], -np.sqrt((off[near] ** 2).sum(1)))
    m_l1 = hgb(150).fit(X[near], -np.abs(off[near]).sum(1))
    for v in b:
        t = env.table(v)
        Xv = np.hstack([t.F, np.tile(t.context(), (len(t.F), 1))])
        learned[v] = (m_l2.predict(Xv), m_l1.predict(Xv))
    print(f"inner fold {k} learned scores done {time.time() - t0:.0f}s", flush=True)
pickle.dump(learned, open(CACHE / f"learned_score_oof_{key(tr)}.pkl", "wb"))

def zs(x):
    return (x - x.mean()) / x.std()

def scores(v):
    t = env.table(v)
    l2, l1 = learned[v]
    lnv, kc = t.F[:, LNV].astype(float), t.F[:, KC].astype(float)
    return {"lnv": lnv, "kc": kc, "lnv+kc": lnv + 2 * kc, "learned_L2": l2, "learned_L1": l1,
            "learned_L2+lnv": l2 + 3 * lnv, "learned_L1+lnv": l1 + 3 * lnv}

def climb(t, S, start):
    p = np.array(start); n = 0
    while True:
        nb = [p + d for d in N6]
        nb = [q for q in nb if t.in_area([q])[0]]
        n += len(nb)
        vals = [S[t.rows([q])[0]] for q in nb]
        j = int(np.argmax(vals))
        if vals[j] <= S[t.rows([p])[0]]:
            return tuple(p), n
        p = nb[j]

res = {}
for v in tr:
    t = env.table(v)
    o = t.rows([[0, 0, 0]])[0]
    c2 = [np.array(d) for d in itertools.product(range(-2, 3), repeat=3)]
    c1 = [d for d in c2 if np.abs(d).max() == 1]
    for name, S in scores(v).items():
        b6 = all(S[t.rows([d])[0]] < S[o] for d in N6)
        b26 = all(S[t.rows([d])[0]] < S[o] for d in N26)
        ok2 = np.mean([climb(t, S, d)[0] == (0, 0, 0) for d in c2])
        ok1 = np.mean([climb(t, S, d)[0] == (0, 0, 0) for d in c1])
        res.setdefault(name, []).append((b6, b26, ok1, ok2))
print(f"{'score':16s} opt strict best of 6 | of 26 | greedy climb ok from Cheb=1 | from Cheb<=2 | worst-vol Cheb<=2   ({len(tr)} training vols)")
for name, r in res.items():
    r = np.array(r, float)
    print(f"{name:16s} {r[:,0].sum():.0f}/{len(r)}   {r[:,1].sum():.0f}/{len(r)}   {100*r[:,2].mean():.1f}%   {100*r[:,3].mean():.1f}%   {100*r[:,3].min():.0f}%", flush=True)
print("per-volume Cheb<=2 climb success, lnv:", " ".join(f"{v[-2:]}:{100*x[3]:.0f}" for v, x in zip(tr, res["lnv"])))
print("per-volume Cheb<=2 climb success, learned_L2:", " ".join(f"{v[-2:]}:{100*x[3]:.0f}" for v, x in zip(tr, res["learned_L2"])))
