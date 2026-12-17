"""Free stopping rule: stop once the search's answer has stayed the same (and been imaged) for k images."""
import sys; sys.path[:0]=[".","scripts"]
from concurrent.futures import ProcessPoolExecutor
import numpy as np, run_baselines as R
from baselines import bench, agentic_bo, episode
P = dict(measure="tenengrad", noise=.1, ucb=2.0)
class Spy:
    """Stands in for `images`: records the search's current answer each time it asks whether to stop."""
    def __init__(self, n): self.n, self.log = n, []
    def __le__(self, have):
        f = sys._getframe(1).f_locals
        a = tuple(int(v) for v in f["cand"][int(np.argmax(f["mu"]))])
        self.log.append((have, a, a in set(f["X"])))
        return have >= self.n
def one(g):
    t = R.table(g); c = tuple(s // 2 for s in episode.grid_shape(t)); S = episode.all_starts(t); out = []
    for i in np.random.default_rng(1).choice(len(S), 12, replace=False):
        spy = Spy(48); ep = episode.Episode(t, S[i], 50)
        try: agentic_bo.agentic_bo(ep, {**P, "images": spy}, np.random.default_rng(R.seed_for("guided_bo", g, S[i]))); left = None
        except episode.LeftArea: left = ep.steps + 1
        out.append((c, spy.log, left))
    return out
def play(run, cap, k):
    c, log, left = run; same, last = 0, None
    for n, a, seen in log:
        same = same + 1 if a == last else 1; last = a
        if n >= cap or (k and seen and same >= k and n >= 6): return a == c, n
    return False, left or cap
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool: runs = [(g, r) for g, rs in enumerate(pool.map(one, bench.active().grids())) for r in rs]
    print(len(runs), "searches")
    for cap in (24, 48):
        for k in (0, 3, 4, 5, 6, 8, 10):
            x = np.array([play(r, cap, k) for _, r in runs], float)
            print(f"cap {cap} stop after {k or 'never'} unchanged: exact {100*x[:,0].mean():.1f}%  images mean {x[:,1].mean():.1f} median {np.median(x[:,1]):.0f}")
