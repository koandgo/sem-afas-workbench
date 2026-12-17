"""Bayesian finish instead of checking all six neighbours, replayed on the saved molab searches.

After the handover (same as before: 30% sure or 12 images) a Gaussian process is fitted to the log sharpness of every image so far.  Its smoothness in focus and in the stigmators is not
fixed: a small general grid is averaged by how well each explains the data.  Then: image the setting most likely to beat the sharpest so far; stop when none has more than `gap` chance.
near=1 looks at the six one-step neighbours, 2 at all 26 around, 3 at everything within two steps.  Nothing learned from any sample."""
import sys; sys.path.insert(0, "local"); import json, math, itertools, numpy as np; from concurrent.futures import ProcessPoolExecutor
from probe_jump_finish import DEV, D, LIMIT, sharp, per, replay
GRID = [(a, b) for a in (1.2, 2., 3.3) for b in (1.2, 2., 3.3)]; CUBE = {1: [q for q in itertools.product((-1, 0, 1), repeat=3) if sum(map(abs, q)) == 1], 2: [q for q in itertools.product((-1, 0, 1), repeat=3) if any(q)], 3: [q for q in itertools.product(range(-2, 3), repeat=3) if any(q)]}


def beat(X, y, C, best, noise=.03):
    """chance that each setting in C is sharper than `best`; trend (constant + curvature per knob) with wide priors plus a smooth GP"""
    X, C = np.asarray(X, float), np.asarray(C, float); m, s = y.mean(), y.std() + .05; t = (y - m) / s; o = X[np.argmax(y)]; B = lambda Z: np.c_[np.ones(len(Z)), (Z - o) / 2, ((Z - o) / 2) ** 2]; w, mu, va = [], [], []
    for lz, ls in GRID:
        L = np.array([lz, ls, ls]); k = lambda P, Q: np.exp(-.5 * (((P[:, None] - Q[None]) / L) ** 2).sum(-1)) + B(P) @ B(Q).T; K = k(X, X) + (noise / s) ** 2 * np.eye(len(X)) + 1e-6 * np.eye(len(X)); c = np.linalg.cholesky(K); a = np.linalg.solve(c, t); V = np.linalg.solve(c, k(X, C)); n = len(X); q = (a @ a + 1) / (n + 1)
        w.append(-np.log(np.diag(c)).sum() - .5 * (n + 1) * math.log(q)); mu.append(V.T @ a); va.append(q * np.maximum(np.diag(k(C, C)) - (V ** 2).sum(0), 1e-9))
    w = np.exp(np.array(w) - max(w)); w /= w.sum(); z = (np.array(mu) - (best - m) / s) / np.sqrt(np.array(va)); P = .5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2))); return w @ P


def finish(q, S, gap, near, sure=.3, by=12):
    v, st = q["vol"], np.array(q["start"]); seen, bad, last, n = {}, set(), None, 0; add = lambda a, d: tuple(int(x) for x in np.add(a, d))
    for e in q["trail"]:
        n += 1; x = tuple(e[:3])
        if e[3]: seen[x] = S[v][add(st, x)]; last = x
        else: bad.add(x)
        if len(e) > 4:
            top, p = tuple(e[4][:3]), e[4][3]
            if (top in seen and p >= sure and n + (top != last) <= LIMIT) or n >= by: break
    n0 = n
    while True:
        b = max(seen, key=seen.get); C = [c for c in (add(b, d) for d in CUBE[near]) if c not in seen and c not in bad]
        if not C or n + 2 > LIMIT: break
        pr = beat(list(seen), np.array(list(seen.values())), C, seen[b]); i = int(np.argmax(pr))
        if pr[i] < gap: break
        n += 1; y = S[v].get(add(st, C[i]))
        if y is None: bad.add(C[i])
        else: seen[C[i]] = y; last = C[i]
    return add(st, b) == (0, 0, 0), n + (b != last), max(map(abs, add(st, b))), n - n0


def job(a):
    s, vols, cfg, rep = a; S = sharp(s); return [(q["vol"], *finish(q, S, *cfg)) for q in map(json.loads, open(f"{D}/{s}_{rep}.jsonl")) if q["vol"] in vols]


if __name__ == "__main__":
    f = lambda m: f"{m[:,0].mean():5.1f} ± {m[:,0].std(ddof=1):4.1f}% in {m[:,1].mean():4.1f} ± {m[:,1].std(ddof=1):3.1f}"; cfgs = [(g, k) for k in (1, 2, 3) for g in (.05, .1, .2, .3)]
    for s in ("corrected", "raw"): S = sharp(s); print(s, "all six neighbours:", f(per([(q["vol"], *replay(q, S, .3, 12)) for q in map(json.loads, open(f"{D}/{s}_a.jsonl")) if q["vol"] in DEV], DEV)))
    with ProcessPoolExecutor(4) as p:
        J = [(s, DEV, c, "a") for s in ("corrected", "raw") for c in cfgs]
        for j, r in zip(J, p.map(job, J)): print(f"  {j[0]:9s} near {j[2][1]} stop below {j[2][0]:.0%}: design {f(per([x[:4] for x in r], DEV))}; extra images {np.mean([x[4] for x in r]):.1f}", flush=True)
