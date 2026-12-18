"""The benchmark's RL agent and BEACON on the MoS2 STEM series under fair rules, on the 125 non-edge starts, 25 images.

RL agent: the benchmark's deployable model (afas_rl_v2 bundle, trained on SEM-FASTGym), unedited, via the team playground's
loader. Its features need 388 x 388 8-bit frames: the centre 388 window (as for v4) of each 512 x 512 frame, scaled to 0-255 by
one linear map shared by all 343 frames (0.5 and 99.5 percentiles of all pixels; relative brightness kept). Fair rules as in playground rl_agent.play_recorded: a move
off the recorded grid is refused, costs one image, and that move is masked at that setting. It answers where it stops.
BEACON: baselines.methods.beacon logic (GP, Matern 3/2, UCB c=2) with the settings the benchmark chose on 3 of 5 folds
(r=3, 15 iterations, 5 random starts, noise 0.001) on normalised variance (var / mean^2) of the full frame. A refused
(off-grid) request costs one image, adds nothing to the GP and is crossed off the box; repeat requests are free; the answer is the GP-mean peak over
the box (the start image also seeds the GP), and returning to it costs one image unless it was the last one taken (an off-grid answer fails). 10 seeds per start.
    python -I local/mos2_rl_beacon.py   -> outputs/mos2/rl_beacon.json"""
import io, json, sys, zipfile, warnings
from itertools import product
import numpy as np
sys.path.insert(0, "../sem-afas-workbench/playground")
import rl_agent
SRC = "data_mos2/2026-12-16_MoS2_hackathon_focusstigseries"
Z = np.load("outputs/mos2/scores.npz"); OFF = [tuple(int(a) for a in o) for o in Z["off"]]
A = {o: np.load(io.BytesIO(zipfile.ZipFile(f"{SRC}/{n}").read("data.npy")), allow_pickle=False).astype(np.float64) for o, n in zip(OFF, Z["files"])}
ALLPX = np.concatenate([a.ravel()[::97] for a in A.values()]); lo, hi = np.percentile(ALLPX, [0.5, 99.5])   # one map for all frames
U8 = {o: np.clip((a[62:450, 62:450] - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8) for o, a in A.items()}
NV = {o: float(a.var() / a.mean() ** 2) for o, a in A.items()}
INNER = [o for o in OFF if max(map(abs, o)) <= 2]; assert len(INNER) == 125
LIMIT, AX = 25, {"Z": 0, "X": 1, "Y": 2}
agent, policy = rl_agent.load(); FEAT = {o: policy.features(U8[o]) for o in OFF}

def rl(start):
    b = agent.ObservationBuilder(policy.meta); pos, used, masked, action = start, 1, {}, None
    obs = b.build(FEAT[pos], last_action=None)
    while True:
        lg = policy.session.run(None, {policy.input_name: obs.reshape(1, -1).astype(np.float32)})[0][0].astype(float)
        for a in masked.get(pos, ()): lg[a] = -np.inf
        action = int(np.argmax(lg))
        if action == policy.stop_action: return dict(final=pos, images=used, stopped=True)
        if used >= LIMIT: return dict(final=pos, images=used, stopped=False)
        axis, n = policy.moves[action]; t = tuple(p + (n if i == AX[axis] else 0) for i, p in enumerate(pos)); used += 1
        if t not in A: masked.setdefault(pos, set()).add(action); continue
        pos = t; obs = b.build(FEAT[pos], last_action=action)

def beacon(start, seed, r=3, iters=15, init=5, ucb=2.0, noise=0.001):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern
    rng = np.random.default_rng(seed); cand = np.asarray(start) + np.array(list(product(range(-r, r + 1), repeat=3))); sc = (cand - np.asarray(start)) / r
    seen, order, ban = {start: NV[start]}, [start], np.zeros(len(cand), bool)
    key = {tuple(int(a) for a in c): i for i, c in enumerate(cand)}
    def image(p):
        p = tuple(int(a) for a in p)
        if p in seen: return seen[p]
        order.append(p); seen[p] = NV.get(p)
        if seen[p] is None and p in key: ban[key[p]] = True   # refused: crossed off, as RL masks a refused move and v4 a refused neighbour
        return seen[p]
    nv = [v for v in (image(np.asarray(start) - r), NV[start], image(np.asarray(start) + r)) if v is not None]
    nmin, nr = min(nv), (max(nv) - min(nv)) or 1.0
    X, y = [np.zeros(3)], [(NV[start] - nmin) / nr]   # the start image is already taken: it seeds the GP (off-grid draws can leave it empty)
    def add(i):
        v = image(cand[i])
        if v is not None: X.append(sc[i]); y.append((v - nmin) / nr)
    for _ in range(init): add(int(rng.choice(np.flatnonzero(~ban))))
    k = ConstantKernel(1.0, (1e-2, 2.0)) * Matern(length_scale=np.ones(3), length_scale_bounds=(1e-2, 1.0), nu=1.5); gp = None
    for it in range(iters + 1):
        ya = np.asarray(y); tr = it % 10 == 0 and it < iters
        gp = GaussianProcessRegressor(k if tr or gp is None else gp.kernel_, alpha=noise / nr, optimizer="fmin_l_bfgs_b" if tr else None,
                                      n_restarts_optimizer=4 if tr else 0, random_state=int(rng.integers(2 ** 31)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); gp.fit(np.asarray(X), ya - ya.mean())
        if it == iters: break
        mu, sd = gp.predict(sc, return_std=True); acq = mu + ucb * sd; acq[ban] = -np.inf; add(int(np.argmax(acq)))
    mu = gp.predict(sc); mu[ban] = -np.inf; ans = tuple(int(a) for a in cand[int(np.argmax(mu))])
    n = len(order) + (ans != order[-1])
    return dict(final=ans, images=min(n, LIMIT), stopped=ans in A and n <= LIMIT)

if __name__ == "__main__":
    R = dict(rl=[dict(start=s, **rl(s)) for s in INNER])
    print("RL done", flush=True)
    R["beacon"] = [dict(start=s, seed=k, **beacon(s, k)) for s in INNER for k in range(10)]
    for k, L in R.items():
        ex = np.mean([r["stopped"] and r["final"] == (0, 0, 0) for r in L]); pm = np.mean([r["stopped"] and sum(map(abs, r["final"])) <= 1 for r in L])
        print(f"{k:7s} exact {100*ex:5.1f}%  ±1 {100*pm:5.1f}%  images {np.mean([r['images'] for r in L]):.1f} ± {np.std([r['images'] for r in L]):.1f}")
    json.dump(R, open("outputs/mos2/rl_beacon.json", "w"))
