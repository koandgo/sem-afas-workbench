"""Head-to-head score: our Bayesian search (calibrated) against their v4 under the shared rules (outputs/h2h/RULES.md).
    .venv/Scripts/python.exe local/h2h_score.py   -> outputs/h2h/results.txt and results.json"""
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


# ---------------------------------------------------------------- FASTGym: per start, keyed by (sample, start offsets)
v4 = {}
for day in DAYS:
    for v, R in json.load(open(f"outputs/v4_fair/fastgym_{day}.json")).items():
        for r in R:
            v4[int(v[-2:]), tuple(r["start"])] = (r["right"], r["images"], r["jumped"], r["refused"])
ours = {sig: {(r["sample"], tuple(r["start"])): (int(r["bayes"]["right"]), r["bayes"]["images"])
              for r in json.load(open(f"outputs/h2h/ours_fastgym_{sig}.json"))} for sig in ("raw", "corrected")}
assert set(v4) == set(ours["raw"]) == set(ours["corrected"]), "the two methods must have the same starts"
half = {v: int(np.load(f"local/v4_run/tables/vol_{v:02d}.npz")["half"][0]) for v in range(1, 41)}
old = {}
for r in csv.DictReader(open("outputs/v4_inner/v4_inner_episodes.csv", encoding="utf-8")):
    if r["limit"] == "25":
        v = int(r["volume_id"][-2:]); old.setdefault(v, []).append((int(r["outcome"] == "success" or r["at_best"] == "1"), int(r["images"])))
rl = json.load(open("outputs/probe_jump/finish_scores.json"))["RL agent, recorded images only"]


def per_sample(src, keep):
    vs = sorted({k[0] for k in src if keep(k)})
    return vs, np.array([[100 * np.mean([src[k][0] for k in src if k[0] == v and keep(k)]),
                          np.mean([src[k][1] for k in src if k[0] == v and keep(k)])] for v in vs])


out = {}
say("Head-to-head under the shared rules (outputs/h2h/RULES.md): recorded images only, refusals cost an image and say nothing,")
say("training only on other recording days, 25 images, same starts. Mean ± SD between samples; ranges: paired bootstrap over samples.")
for name, keep_s in (("30 test samples (our settings were not chosen on these)", lambda v: v not in DEV), ("all 40 samples", lambda v: True)):
    say(f"\nFASTGYM, {name}, 1,794 non-edge starts in all")
    keep = lambda k: keep_s(k[0])
    vs, V = per_sample(v4, keep)
    rows = {"v4 (their entry, retrained without simulated frames, days held out)": V}
    for sig, lab in (("raw", "ours, brightness left in"), ("corrected", "ours, brightness divided out")):
        rows[f"{lab} (calibrated Bayesian search, untrained)"] = per_sample(ours[sig], keep)[1]
    rows["for reference: v4 as published (simulated frames, same-day training)"] = np.array([[100 * np.mean([a for a, _ in old[v]]), np.mean([b for _, b in old[v]])] for v in vs])
    rows["for reference: RL agent, recorded images only"] = np.array([rl[v - 1][:2] for v in vs])
    for k, m in rows.items():
        say(f"  {k:78s} {fmt(m)}")
    for sig, lab in (("raw", "left in"), ("corrected", "divided out")):
        d = per_sample(ours[sig], keep)[1] - V; c = boot(d)
        say(f"  ours ({lab}) minus v4: {d[:, 0].mean():+5.1f} points ({c[0][0]:+.1f} to {c[1][0]:+.1f}), {d[:, 1].mean():+.2f} images "
            f"({c[0][1]:+.2f} to {c[1][1]:+.2f}); better on {int((d[:, 0] > 0).sum())}, worse on {int((d[:, 0] < 0).sum())} samples")
    jk = [k for k in v4 if keep(k)]
    say(f"  v4 jumped in {100 * np.mean([v4[k][2] for k in jk]):.0f}% of runs (a refused probe means no jump); refused images per run: "
        f"v4 {np.mean([v4[k][3] for k in jk]):.2f}")
    # starts where all six of v4's probes were recorded: no refusal can shape the start of either run
    sub = lambda k, keep=keep: keep(k) and v4[k][2] == 1
    vs2, V2 = per_sample(v4, sub)
    say(f"  only the {sum(1 for k in v4 if sub(k))} starts where v4's six probes were all recorded (it could jump), {len(vs2)} samples:")
    say(f"    v4 {fmt(V2)}")
    for sig, lab in (("raw", "left in"), ("corrected", "divided out")):
        O2 = per_sample(ours[sig], sub)[1]; d = O2 - V2; c = boot(d)
        say(f"    ours ({lab}) {fmt(O2)}; minus v4 {d[:, 0].mean():+.1f} points ({c[0][0]:+.1f} to {c[1][0]:+.1f}), {d[:, 1].mean():+.2f} images")
    out[name] = {k: m.tolist() for k, m in rows.items()}

# ---------------------------------------------------------------- MoS2: one series, so ranges resample starts
say("\nMOS2 STEM SERIES (one specimen, one session; v4 trained on all 40 FASTGym samples; ranges resample starts, so too narrow)")
M = json.load(open("outputs/v4_fair/mos2.json")); C = json.load(open("outputs/mos2/combined_calibrated.json"))
for sub, lab in (("inner", "125 non-edge starts"), ("all", "all 343 starts")):
    keep = (lambda s: max(map(abs, s)) <= 2) if sub == "inner" else (lambda s: True)
    mv = {tuple(r["start"]): (r["right"], r["images"]) for r in M[sub]}
    say(f"  {lab}:")
    say(f"    v4                           {100 * np.mean([a for a, _ in mv.values()]):5.1f}% in {np.mean([b for _, b in mv.values()]):4.1f} images; "
        f"jumped {100 * np.mean([r['jumped'] for r in M[sub]]):.0f}%, refused {np.mean([r['refused'] for r in M[sub]]):.2f} per run")
    for sig, l2 in (("raw", "left in"), ("corrected", "divided out")):
        mo = {tuple(r["start"]): (int(r["bayes"]["right"]), r["bayes"]["images"]) for r in C[sig] if keep(r["start"])}
        assert set(mo) == set(mv)
        ks = sorted(mv); d = np.array([[100 * (mo[k][0] - mv[k][0]), mo[k][1] - mv[k][1]] for k in ks]); c = boot(d)
        say(f"    ours, brightness {l2:12s} {100 * np.mean([mo[k][0] for k in ks]):5.1f}% in {np.mean([mo[k][1] for k in ks]):4.1f} images; "
            f"minus v4 {d[:, 0].mean():+.1f} points ({c[0][0]:+.1f} to {c[1][0]:+.1f}), {d[:, 1].mean():+.2f} images")
    out["mos2_" + sub] = dict(v4=[np.mean([a for a, _ in mv.values()]), np.mean([b for _, b in mv.values()])])
open("outputs/h2h/results.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
json.dump(out, open("outputs/h2h/results.json", "w"))
