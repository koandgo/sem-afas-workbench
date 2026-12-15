"""Calibrate the stop threshold on TRAINING volumes only.
Stage-1 fold model 0 never saw the calibration volumes; stage 2 is retrained without them; then full rollouts
(never stopping before the cap) are logged on the calibration volumes and replayed for each threshold."""
import sys, json, time
import numpy as np
import ctrl as C
from ctrl import env, s1, s2

train = sorted(env.FOLDS[0]["train"])
d1 = s1.get(train)
cal = [v for v in train if d1["fold_of_vol"][v] == 0]
rest = [v for v in train if v not in cal]
print("calibration volumes", cal, flush=True)
m2 = s2.get(rest, {v: d1["oof"][v] for v in rest}, "calib")
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 80
rng = np.random.default_rng(1)
logs = []
t0 = time.time()
for vi, v in enumerate(cal):
    t = env.table(v); st = t.starts()
    st = st[np.sort(rng.choice(len(st), min(NS, len(st)), replace=False))]
    for s in st:
        log = []
        ep = env.TableEp(t, s)
        try:
            C.policy(d1["folds"][0], m2, 2.0, cap=24, log=log)(ep)
        except env.Done:
            pass
        logs.append((v, s, log, ep.outcome))
    print(f"rollouts {vi + 1}/{len(cal)} volumes {time.time() - t0:.0f}s", flush=True)
import pickle
(s1.CACHE / "calib_logs.pkl").write_bytes(pickle.dumps(logs))


def replay(thr, cap=C.CAP):
    ok, steps = [], []
    for v, s, log, out in logs:
        res = None
        for (n, pos, step, p) in log:
            if (not any(step) and p >= thr) or n >= cap:
                res = (tuple(np.array(s) + pos) == (0, 0, 0), n); break
        if res is None: res = (False, log[-1][0] if log else 8)
        ok.append(res[0]); steps.append(res[1])
    return 100 * np.mean(ok), np.mean(steps)


best = None
for thr in [0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99]:
    e, n = replay(thr)
    sc = e - 0.7 * n
    print(f"thr {thr:.2f}  exact {e:.1f}%  steps {n:.2f}  score {sc:.2f}", flush=True)
    if best is None or sc > best[0]: best = (sc, thr)
print("chosen thr", best[1])
(s1.CACHE / f"thr_{s1.key(train)}.json").write_text(json.dumps({"thr": best[1]}))
