"""Two fair-rules rows for the summary's Table 2, on exactly the 1,794 non-edge starts BO-Focus and v4 use (outputs/h2h).

1. Random search, 25-image limit: the start image, then 23 distinct settings drawn at random from the sample's RECORDED grid
   (generous: a fair method isn't told where the grid is), keep the sharpest by the same score BO-Focus uses (lmin2, brightness
   left in), and go back to it (one image, unless it was the last one taken). 20 random draws per start.
2. The RL agent on the same starts, both versions: as published but with off-grid requests refused, and retrained on recorded
   images only (raw inputs, 3 seeds), from outputs/claude_agents/inner_starts.json.
Mean ± SD between the 30 test samples; paired bootstrap of BO-Focus (brightness left in) minus each row.
    .venv/Scripts/python.exe local/fair_random_rl.py   -> outputs/h2h/fair_random_rl.txt
"""
import json, sys
sys.path.insert(0, "local")
import numpy as np
import h2h_sim as H

DEV = {2, 6, 10, 15, 19, 22, 26, 30, 34, 38}
TEST = [v for v in range(1, 41) if v not in DEV]
rows = json.load(open("outputs/h2h/ours_fastgym_raw.json"))
assert len(rows) == 1794 == len({(r["sample"], tuple(r["start"])) for r in rows})
S, R = H.sharp_sim("raw")
rng = np.random.default_rng(0)
LIMIT, DRAWS = 25, 20

rand = {}
for r in rows:
    v, st = r["sample"], tuple(r["start"])
    others = [o for o in R[v] if o != st]
    ok = n = 0
    for _ in range(DRAWS):
        pick = [others[i] for i in rng.choice(len(others), size=LIMIT - 2, replace=False)]
        seq = [st] + pick
        b = max(seq, key=lambda o: S[v][o])
        ok += b == (0, 0, 0); n += len(seq) + (b != seq[-1])
    rand.setdefault(v, []).append((ok / DRAWS, n / DRAWS))


def per(src):
    return np.array([[100 * np.mean([a for a, _ in src[v]]), np.mean([b for _, b in src[v]])] for v in TEST])


ours = {}
for r in rows:
    ours.setdefault(r["sample"], []).append((int(r["bayes"]["right"]), r["bayes"]["images"]))
A = json.load(open("outputs/claude_agents/inner_starts.json"))["arms"]
rl = {k: np.array([A[k]["inner"]["per"][f"vol_{v:02d}"][:2] for v in TEST]) for k in ("rl refused", "rl recorded raw")}
for k in rl:
    assert A[k]["inner"]["starts"] == 1794, k
O = per(ours)
fmt = lambda m: f"{m[:, 0].mean():5.1f} ± {m[:, 0].std(ddof=1):4.1f}% in {m[:, 1].mean():4.1f} ± {m[:, 1].std(ddof=1):3.1f} images"
out = ["Fair rules, 30 test samples, the same 1,794 non-edge starts, 25-image limit. Mean ± SD between samples.",
       f"  BO-Focus (brightness left in)                                {fmt(O)}",
       f"  random search, 24 recorded settings, keeps the sharpest      {fmt(per(rand))}",
       f"  RL agent as published, off-grid requests refused             {fmt(rl['rl refused'])}",
       f"  RL agent retrained on recorded images (raw inputs, 3 seeds)  {fmt(rl['rl recorded raw'])}"]
for name, m in (("random", per(rand)), ("RL published, refused", rl["rl refused"]), ("RL retrained", rl["rl recorded raw"])):
    d = O - m; c = np.percentile(d[np.random.default_rng(0).integers(len(d), size=(20000, len(d)))].mean(1), [2.5, 97.5], axis=0)
    out.append(f"  BO-Focus minus {name}: {d[:, 0].mean():+.1f} points ({c[0][0]:+.1f} to {c[1][0]:+.1f}), {d[:, 1].mean():+.2f} images "
               f"({c[0][1]:+.2f} to {c[1][1]:+.2f}); better on {int((d[:, 0] > 0).sum())}, worse on {int((d[:, 0] < 0).sum())}")
print("\n".join(out))
open("outputs/h2h/fair_random_rl.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
