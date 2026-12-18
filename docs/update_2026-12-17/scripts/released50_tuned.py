"""Table 1 (released rules, 2,000 standard starts, brightness left in) with BO-Focus's stop and step tuned on SEM-FASTGym itself
(stop 0.02, step 0.75: the pick of local/tune_on_fastgym.py) instead of on DeepFocus (0.05, 0.5). In-sample: shows how much
tuning on the benchmark's own data would add. Scoring as local/pm1_tables.py.
    python -I local/released50_tuned.py  -> outputs/released50/ours_raw_tuned_fastgym.json, tuned_fastgym.txt"""
import json, sys
sys.path.insert(0, "local")
import numpy as np
import released50 as R50
from concurrent.futures import ProcessPoolExecutor
GAP, GPS = 0.02, 0.75

def one(a):
    import combined as C; C.GAP, C.GPS = GAP, GPS; return R50.one(a)

if __name__ == "__main__":
    S = R50.starts50()
    with ProcessPoolExecutor(6) as p: R = list(p.map(one, [("raw", v, st) for v, st, _ in S], chunksize=8))
    rows = R50.recount([dict(sample=v, start=list(st), stratum=k, **r) for (v, st, k), r in zip(S, R)], "raw")
    json.dump(rows, open("outputs/released50/ours_raw_tuned_fastgym.json", "w"))
    Sh, _ = R50.H.sharp_sim("raw"); che = lambda f: max(abs(int(a)) for a in f); out = []
    for name, f in (("DeepFocus-tuned (0.05/0.5)", "outputs/released50/ours_raw.json"), ("FASTGym-tuned (0.02/0.75)", "outputs/released50/ours_raw_tuned_fastgym.json")):
        m = []
        for v in range(1, 41):
            ex, pm, im = [], [], []
            for r in json.load(open(f)):
                if r["sample"] != v: continue
                st = r["start"]; im.append(r["images"]); ex.append(r["right"])
                if r["outcome"] == "left_area": pm.append(False); continue
                b = max(r["trail"], key=lambda x: Sh[v][tuple(p + q for p, q in zip(st, x))]); pm.append(che([p + q for p, q in zip(st, b)]) <= 1)
            m.append([100 * np.mean(ex), 100 * np.mean(pm), np.mean(im)])
        m = np.array(m); out.append(m)
        print(f"{name}: exact {m[:,0].mean():.1f} ± {m[:,0].std(ddof=1):.1f} | ±1 {m[:,1].mean():.1f} ± {m[:,1].std(ddof=1):.1f} | images {m[:,2].mean():.1f} ± {m[:,2].std(ddof=1):.1f}", flush=True)
    d = out[1] - out[0]; rng = np.random.default_rng(0); B = rng.integers(0, 40, (20000, 40))
    for j, n in enumerate(("exact", "±1", "images")):
        bs = d[B, j].mean(1); print(f"  change {n}: {d[:, j].mean():+.2f} (95% {np.percentile(bs, 2.5):+.2f} to {np.percentile(bs, 97.5):+.2f})")
