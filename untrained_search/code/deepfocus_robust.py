"""Step 5 of the overnight plan: how much does the Bayesian search's score move with its two hand-set numbers?  DeepFocus TRAINING sets only (defocus_series, defocus_series_v2),
so nothing here touches the test sets or FASTGym.  Stop threshold 5/10/20%, step size x0.5/x1/x2 (the GP's idea of one step), both brightness versions.
    python local/deepfocus_robust.py   -> outputs/combined/robust_train.json"""
import json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from concurrent.futures import ProcessPoolExecutor

U = np.array([2500., 625., 625.]); LIMIT = 25; TRAIN = ("defocus_series", "defocus_series_v2")


def field(a):
    t, sig, gap, scale = a; from probe_jump_bayes import beat
    z = np.load("outputs/deepfocus_jump/spectra.npz"); m = z["series"] == t; at = z["at"][m].astype(float); k = z["kind"][m]; x = z["x"][m][:, 0]
    y = (x[:, 98] - (2 * x[:, 97] if sig == "corrected" else 0)).astype(float); u = np.flatnonzero(k < 2); P = (at[u, :3] + np.c_[at[u, 3], np.zeros((len(u), 2))]) / U / scale; Y = y[u]
    foc = int(np.flatnonzero(k[u] == 1)[0]); key = [tuple(q) for q in at[u, :3]]; out = []
    for q in sorted({key[i] for i in range(len(u)) if i != foc}):
        seen = [[i for i in range(len(u)) if key[i] == q and at[u[i], 3] == p and i != foc][0] for p in (0, 5000, -5000)]; last = seen[-1]
        while len(seen) + 2 <= LIMIT:
            b = seen[int(np.argmax(Y[seen]))]; C = [i for i in range(len(u)) if i not in seen]
            pr = beat(P[seen] - P[seen[0]], Y[seen], P[C] - P[seen[0]], Y[b]); i = int(np.argmax(pr))
            if pr[i] < gap: break
            last = C[i]; seen.append(last)
        b = seen[int(np.argmax(Y[seen]))]; out.append((b == foc, len(seen) + (b != last)))
    return t, np.mean(out, 0).tolist()


if __name__ == "__main__":
    T = sorted(t for t in set(np.load("outputs/deepfocus_jump/spectra.npz")["series"]) if t.split("/")[0] in TRAIN); res = {}
    cfg = [(sig, gap, sc) for sig in ("raw", "corrected") for gap in (.05, .1, .2) for sc in (.5, 1., 2.)]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2"))) as p:
        for sig, gap, sc in cfg:
            r = dict(p.map(field, [(t, sig, gap, sc) for t in T])); m = np.array([r[t] for t in T]) * (100, 1); res[f"{sig} stop {gap} step x{sc}"] = m.tolist()
            print(f"{sig:9s} stop below {gap:.0%}, step x{sc}: {m[:,0].mean():.1f} ± {m[:,0].std(ddof=1):.1f}% in {m[:,1].mean():.1f} ± {m[:,1].std(ddof=1):.1f} images ({len(T)} training fields)", flush=True)
    json.dump(dict(fields=T, scores=res), open("outputs/combined/robust_train.json", "w"))
