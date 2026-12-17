"""Every method under the fair rules, scored only on starts that don't sit on an edge of the recorded grid (user's rule, 2026-12-16).

Reads saved searches only, nothing is run again. An edge start has at least one knob at its first or last recorded position.
Writes outputs/claude_agents/inner_starts.json (per-sample averages, mean and SD) and outputs/fixed_starts_inner.csv.
"""
import collections
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np

OUT = Path("outputs/claude_agents")
R = list(csv.DictReader(open("outputs/fixed_starts_100.csv", encoding="utf-8")))
EDGE = {(r["volume_id"], int(r["order"])): r["on_edge"].strip().lower() in ("1", "true", "yes") for r in R}
DAC = {(r["volume_id"], *(round(float(r[k]), 3) for k in ("focus_dac", "stig_x_dac", "stig_y_dac"))): (r["volume_id"], int(r["order"])) for r in R}
inner = [r for r in R if not EDGE[r["volume_id"], int(r["order"])]]
with open("outputs/fixed_starts_inner.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(R[0]))
    w.writeheader()
    w.writerows(inner)
print(len(inner), "starts kept,", sum(r["is_best"].strip().lower() in ("1", "true", "yes") for r in inner), "of them already at the best setting")


def search(key, stop):
    got = {}
    for line in open(f"outputs/two_settings/{key}.jsonl", encoding="utf-8"):
        d = json.loads(line)
        n = next((i for i, (c, im) in enumerate(zip(d["certainty"], d["imaged"]), 1) if im and c >= stop), len(d["asked"]))
        a = d["favourite"][n - 1]
        got[d["sample"], d["order"]] = [(a == d["best"], n + (d["asked"][n - 1] != a))]
    return got


def published(mode):
    got = collections.defaultdict(list)
    for _, v, at, end, n, _ in json.loads((OUT / "real_use_rl.json").read_text(encoding="utf-8"))[mode]:
        k = DAC.get((v, *(round(float(x), 3) for x in at)))
        if k:
            got[k].append((end == "ok", n))
    return got


def retrained(name, credit=False):
    got, z = collections.defaultdict(list), zipfile.ZipFile(name)
    for x in z.namelist():
        if "rl_b25" in x and x.endswith("eval_val_final.csv"):
            for y in csv.DictReader(io.StringIO(z.read(x).decode())):
                k = DAC.get((y["grid_id"], *(round(float(y[c]), 3) for c in ("start_z", "start_x", "start_y"))))
                if k:
                    got[k].append((y["outcome"] == "success" or credit and float(y["final_distance"]) == 0, float(y["steps"])))
    return got


def per(got, keep):
    g = collections.defaultdict(list)
    for k, v in got.items():
        if keep(k):
            g[k[0]] += v
    assert len(g) == 40
    return {v: (np.mean(g[v], 0) * (100, 1)).tolist() for v in sorted(g)}


ARMS = {f"{s} {b} stop{int(100 * t)}": search(f"{s}_{b}", t) for s in ("known", "new") for b in ("raw", "corrected") for t in (.5, .8, .9)}
ARMS |= {"rl published": published("open"), "rl refused": published("block"),
         "rl recorded raw": retrained("rl_real_block.zip"), "rl recorded corrected": retrained("rl_real_bright.zip"),
         "rl recorded raw, credited": retrained("rl_real_block.zip", True), "rl recorded corrected, credited": retrained("rl_real_bright.zip", True)}
out, versus, rng = {}, {}, np.random.default_rng(0)
for name, got in ARMS.items():
    assert len(got) == 4000, (name, len(got))
    row = {}
    for label, keep in (("all", lambda k: True), ("inner", lambda k: not EDGE[k]), ("edge", lambda k: EDGE[k])):
        p = per(got, keep)
        x = np.array(list(p.values()))
        row[label] = dict(starts=sum(map(keep, got)), per=p, mean=x.mean(0).tolist(), sd=x.std(0, ddof=1).tolist())
    out[name] = row
    print(f"{name:24s}" + " | ".join(f"{k} {r['mean'][0]:.1f} ± {r['sd'][0]:.1f} in {r['mean'][1]:.1f} ± {r['sd'][1]:.1f}" for k, r in row.items()))
for a in ("known raw", "known corrected", "new raw", "new corrected"):
    for b in ("rl recorded " + a.split()[1], "rl refused", "rl published"):
        d = np.array([out[a + " stop50"]["inner"]["per"][v][0] - out[b]["inner"]["per"][v][0] for v in out[b]["inner"]["per"]])
        q = np.percentile(d[rng.integers(40, size=(20000, 40))].mean(1), [2.5, 97.5])
        versus[f"{a} minus {b}"] = dict(gain=float(d.mean()), sd=float(d.std(ddof=1)), range=q.tolist(), better=int((d > 0).sum()), worse=int((d < 0).sum()))
        print(f"inner: {a} minus {b}: {d.mean():+.1f} ± {d.std(ddof=1):.1f} ({q[0]:+.0f} to {q[1]:+.0f}), better on {(d > 0).sum()}, worse on {(d < 0).sum()}")
(OUT / "inner_starts.json").write_text(json.dumps(dict(arms=out, versus=versus)), encoding="utf-8")
