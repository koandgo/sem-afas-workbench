"""Stop at 50% against stop at 80% on the fresh starts (outputs/fresh_stop_test), with the RL agent from the same starts. No run is repeated."""
import collections
import csv
import json
import sys

import numpy as np

last = int(sys.argv[1]) if len(sys.argv) > 1 else 3
dac = {}
for r in csv.DictReader(open("outputs/fresh_starts_5.csv", encoding="utf-8")):
    if int(r["order"]) <= last:
        dac[r["volume_id"], *(int(r[k]) for k in ("focus_dac", "stig_x_dac", "stig_y_dac"))] = (r["volume_id"], int(r["order"]))
rl = collections.defaultdict(list)
for _, v, at, end, n, _ in json.load(open("outputs/claude_agents/real_use_rl.json"))["block"]:
    k = dac.get((v, *(int(x) for x in at)))
    if k:
        rl[k].append((end == "ok", n))
assert len(rl) == len(dac), (len(rl), len(dac))
rng = np.random.default_rng(0)


def stop(d, t):
    n = next((i for i, (c, z) in enumerate(zip(d["certainty"], d["imaged"]), 1) if z and c >= t and i >= 5), len(d["asked"]))
    a = d["favourite"][n - 1]
    return a == d["best"], n + (d["asked"][n - 1] != a)


def per(rows):
    g = collections.defaultdict(list)
    for v, r in rows:
        g[v].append(r)
    return np.array([np.mean(g[v], 0) for v in sorted(g)]) * (100, 1)


def line(name, x):
    print(f"  {name:34s} {x[:, 0].mean():.1f} ± {x[:, 0].std(ddof=1):.1f}% in {x[:, 1].mean():.1f} ± {x[:, 1].std(ddof=1):.1f} images")


for signal in ("raw", "corrected"):
    q = [d for d in map(json.loads, open(f"outputs/fresh_stop_test/known_{signal}.jsonl")) if d["order"] <= last]
    x = {t: per([(d["sample"], stop(d, t)) for d in q]) for t in (.5, .8)}
    print(f"Known, {signal}: {len(q)} fresh starts on {len(x[.5])} samples")
    for t in (.8, .5):
        line(f"stop at {t:.0%}", x[t])
    d = x[.5] - x[.8]
    b = np.percentile(d[rng.integers(len(d), size=(10000, len(d)))].mean(1), [2.5, 97.5], axis=0)
    early = [(stop(e, .5), stop(e, .8)) for e in q]
    print(f"  50% minus 80%: {d[:, 0].mean():+.1f} points ({b[0][0]:+.1f} to {b[1][0]:+.1f}), images {d[:, 1].mean():+.1f} ({b[0][1]:+.1f} to {b[1][1]:+.1f})")
    print(f"  stopped sooner in {sum(a[1] < c[1] for a, c in early)} of {len(q)}; right at 80% but wrong at 50%: {sum(c[0] and not a[0] for a, c in early)}; wrong at 80% but right at 50%: {sum(a[0] and not c[0] for a, c in early)}")
names = sorted({k[0] for k in rl})
line("RL as published, recorded only", per([(k[0], np.mean(v, 0)) for k, v in rl.items()]))
