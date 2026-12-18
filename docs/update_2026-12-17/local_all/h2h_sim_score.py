"""Score the simulated-frames comparison run (h2h_sim.py) against the recorded-only head-to-head and v4.
    .venv/Scripts/python.exe local/h2h_sim_score.py   -> outputs/h2h/sim_results.txt and sim_results.json"""
import csv, json
import numpy as np

DEV = {2, 6, 10, 15, 19, 22, 26, 30, 34, 38}
DAYS = ["03-29", "04-03", "08-24", "08-27", "10-08", "10-29", "10-31"]
lines = []
def say(x=""):
    print(x, flush=True); lines.append(x)


def boot(d, n=20000):
    rng = np.random.default_rng(0)
    return np.percentile(d[rng.integers(len(d), size=(n, len(d)))].mean(1), [2.5, 97.5], axis=0)


def fmt(m):
    return f"{m[:, 0].mean():5.1f} ± {m[:, 0].std(ddof=1):4.1f}% in {m[:, 1].mean():4.1f} ± {m[:, 1].std(ddof=1):3.1f} images"


def load(path):
    return {(r["sample"], tuple(r["start"])): r["bayes"] for r in json.load(open(path))}


sim = {s: load(f"outputs/h2h/ours_fastgym_{s}_sim.json") for s in ("raw", "corrected")}
rec = {s: load(f"outputs/h2h/ours_fastgym_{s}.json") for s in ("raw", "corrected")}
assert all(set(sim[s]) == set(rec[s]) for s in sim)
v4 = {}
for day in DAYS:
    for v, R in json.load(open(f"outputs/v4_fair/fastgym_{day}.json")).items():
        for r in R:
            v4[int(v[-2:]), tuple(r["start"])] = dict(right=r["right"], images=r["images"])
pub = {}
for r in csv.DictReader(open("outputs/v4_inner/v4_inner_episodes.csv", encoding="utf-8")):
    if r["limit"] == "25":
        v = int(r["volume_id"][-2:]); pub.setdefault(v, []).append((int(r["outcome"] == "success" or r["at_best"] == "1"), int(r["images"])))


def per_sample(src, vs, f=lambda b: (100 * int(b["right"]), b["images"])):
    return np.array([np.mean([f(b) for k, b in src.items() if k[0] == v], 0) for v in vs])


out = {}
say("Our calibrated Bayesian search WITH the benchmark's simulated off-grid frames (local/h2h_sim.py), as a comparison metric.")
say("Same search, settings, starts (1,794 non-edge) and 25-image limit as the head-to-head; a request up to 2 steps past the")
say("recorded grid gets the benchmark's simulated frame instead of a refusal (past that it is still refused). The simulated")
say("frames are blurred by a beam model centred on the expert's setting, so they point toward the answer: not a fair-rules result.")
say("Mean ± SD between samples; ranges: paired bootstrap over samples (20,000 draws, seed 0).")
for name, keep in (("30 test samples", lambda v: v not in DEV), ("all 40 samples", lambda v: True)):
    vs = sorted({k[0] for k in v4 if keep(k[0])})
    say(f"\nFASTGYM, {name}")
    rows = {}
    for s, lab in (("raw", "brightness left in"), ("corrected", "brightness divided out")):
        rows[f"ours with simulated frames, {lab}"] = per_sample(sim[s], vs)
        rows[f"ours recorded only, {lab}"] = per_sample(rec[s], vs)
    rows["v4 as published (simulated frames, official folds = same-day training)"] = np.array([[100 * np.mean([a for a, _ in pub[v]]), np.mean([b for _, b in pub[v]])] for v in vs])
    rows["v4 under the shared rules (recorded only, days held out)"] = per_sample(v4, vs)
    for k, m in rows.items():
        say(f"  {k:74s} {fmt(m)}")
    P = rows["v4 as published (simulated frames, official folds = same-day training)"]
    for s, lab in (("raw", "left in"), ("corrected", "divided out")):
        S, R = rows[f"ours with simulated frames, brightness {lab}"], rows[f"ours recorded only, brightness {lab}"]
        for ref, rl in ((R, "ours recorded only"), (P, "v4 as published")):
            d = S - ref; c = boot(d)
            say(f"  simulated ({lab}) minus {rl:20s} {d[:, 0].mean():+5.1f} points ({c[0, 0]:+.1f} to {c[1, 0]:+.1f}), "
                f"{d[:, 1].mean():+.2f} images ({c[0, 1]:+.2f} to {c[1, 1]:+.2f}); better on {(d[:, 0] > 0).sum()}, worse on {(d[:, 0] < 0).sum()}")
        u = per_sample(sim[s], vs, lambda b: (b["simulated"], 100 * (b["simulated"] > 0), 100 * b["chose_simulated"], b["refused"]))
        say(f"  use of simulated frames ({lab}): {u[:, 0].mean():.2f} ± {u[:, 0].std(ddof=1):.2f} per run, in {u[:, 1].mean():.1f}% of runs; "
            f"chose a simulated frame as the answer in {u[:, 2].mean():.1f}%; still refused past the margin {u[:, 3].mean():.2f} per run")
    out[name] = {k: m.tolist() for k, m in rows.items()}
open("outputs/h2h/sim_results.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
json.dump(out, open("outputs/h2h/sim_results.json", "w"))
