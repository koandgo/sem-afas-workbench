"""Count the distinct Claude questions a benchmark run would need, without calling Claude."""
import sys, zlib
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [".", "scripts"]
import numpy as np
import run_baselines as R
from baselines import bench, agentic_bo, episode

P = dict(measure="tenengrad", noise=.1, ucb=2.0, images=24)

def one(a):
    g, n = a
    t = R.table(g); c = np.array(episode.grid_shape(t)) // 2; out = {}
    starts = episode.all_starts(t)
    if n: starts = [starts[i] for i in np.random.default_rng(R.seed_for("claude", g)).choice(len(starts), n, replace=False)]
    for mode in ("grader", "both"):
        pairs, adv, asked = set(), set(), 0
        class G:  # stand-in: right about 90% of the time, same answer for the same pair
            def compare(self, a, b):
                nonlocal asked
                asked += 1; pairs.add((a, b))
                d = [abs(np.subtract(q, c)).sum() for q in (a, b)]
                ok = zlib.crc32(repr((g, *sorted((a, b)))).encode()) % 10 > 0
                return .9 if (d[0] < d[1]) == ok else .1
        class A:
            k = None
            def belief(self, v):
                if len(v) in (4, 8, 14) or self.k is None:
                    adv.add((v[0], *v[-4:]))
                    r = np.random.default_rng(zlib.crc32(repr((g, v[0], *v[-4:])).encode()))
                    self.k = c + r.normal(0, 1.8, 3), np.full(3, 2.0)
                return self.k
        hit = 0
        for s in starts:
            a = A() if mode == "both" else None
            f = lambda ep, p, rng: agentic_bo.agentic_bo(ep, p, rng, G(), a)
            hit += episode.run_episode(f, P, g, t, s, 25, np.random.default_rng(R.seed_for("guided_bo", g, s))).outcome == "success"
        out[mode] = (len(starts), asked, len(pairs), len({tuple(sorted(p)) for p in pairs}), len(adv), hit)
    return out

if __name__ == "__main__":
    for n in (5, 12, 48):
        with ProcessPoolExecutor(2) as pool:
            rs = list(pool.map(one, [(g, n) for g in bench.active().grids()]))
        for m in ("grader", "both"):
            print(n, m, "searches/asked/ordered pairs/unordered/advice/success", np.sum([r[m] for r in rs], 0), flush=True)
