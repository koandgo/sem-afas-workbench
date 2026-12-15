"""Stop-rule / score trade-off on TRAINING volumes only (inner 4-fold by volume: every model is out-of-fold)."""
import ctrl as C
from common import *
tr = list(env.FOLDS[0]["train"])
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 50
CONFIGS = eval(sys.argv[2]) if len(sys.argv) > 2 else [dict(stop="full6"), dict(conf=0.2), dict(conf=0.3), dict(conf=0.4), dict(conf=0.5)]
rows = {i: [] for i in range(len(CONFIGS))}
t0 = time.time()
INNER = [int(x) for x in os.environ.get("INNER", "0,2").split(",")]
for k, (a, b) in enumerate(inner_folds(tr)):
    if k not in INNER:
        continue
    B = C.Bundle(a, need_score=any(c.get("score", "lnv") != "lnv" for c in CONFIGS))
    rng = np.random.default_rng(k)
    for v in b:
        t = env.table(v)
        st = t.starts(); st = st[np.sort(rng.choice(len(st), min(NS, len(st)), replace=False))]
        for i, cfg in enumerate(CONFIGS):
            P = {**C.DEFAULT, **cfg}
            for s in st:
                ep = env.TableEp(t, s)
                try:
                    C.run(ep, B, P)
                except env.Done:
                    pass
                ep.stop()
                rows[i].append((v, ep.outcome, ep.steps, ep._abs))
    print(f"inner fold {k} done {time.time() - t0:.0f}s", flush=True)
print(f"TRAINING volumes, out-of-fold, {len(rows[0])} episodes per config")
for i, cfg in enumerate(CONFIGS):
    r = rows[i]; n = len(r)
    ex = np.mean([x[1] == "success" for x in r]); st = np.mean([x[2] for x in r])
    ws = np.mean([x[1] == "wrong_stop" for x in r]); la = np.mean([x[1] == "left_area" for x in r])
    byv = {}
    for x in r: byv.setdefault(x[0], []).append(x[1] == "success")
    worst = sorted((np.mean(q), v[-2:]) for v, q in byv.items())[:4]
    print(f"{str(cfg):60s} exact {100*ex:5.1f}%  steps {st:5.2f}  wrong {100*ws:4.1f}%  left {100*la:4.1f}%  worst vols {[(w, f'{100*e:.0f}') for e, w in worst]}", flush=True)
