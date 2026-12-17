"""Score outputs/combined/*.json: mean ± SD between samples (FASTGym) or fields of view (DeepFocus), with likely ranges (bootstrap over samples) for each difference.
FASTGym also shows the 30 samples not used to design the earlier search, and RL as published on recorded images (outputs/probe_jump/finish_scores.json)."""
import json, numpy as np
ARMS = [("bayes", "Bayesian search only"), ("jump", "combined, jump to the middle of the formula's guesses"), ("jump_top", "combined, jump to the formula's most likely setting"), ("bayes6", "control: same 6 images, no jump")]
DEV = [2, 6, 10, 15, 19, 22, 26, 30, 34, 38]; rng = np.random.default_rng(0)
f = lambda m: f"{m[:,0].mean():5.1f} ± {m[:,0].std(ddof=1):4.1f}% in {m[:,1].mean():4.1f} ± {m[:,1].std(ddof=1):3.1f} images"


def recount(rows, sig):
    """Count images the way the earlier search and the RL comparison did: going back is charged only if the last RECORDED image isn't the sharpest
    (combined.py also charges it after a refused last image; flagged in the Claude review).  Checks the recount agrees with the saved right/wrong."""
    import sys; sys.path.insert(0, "local"); from probe_jump_finish import sharp
    S = sharp(sig); n = 0
    for r in rows:
        v, st = r["sample"], r["start"]
        for a, _ in ARMS:
            t = r[a]["trail"]; rec = [x for x in t if tuple(p + q for p, q in zip(st, x)) in S[v]]; key = lambda x: S[v][tuple(p + q for p, q in zip(st, x))]
            b = max(rec, key=key); assert (tuple(p + q for p, q in zip(st, b)) == (0, 0, 0)) == r[a]["right"]
            new = len(t) + (b != rec[-1]); n += new != r[a]["images"]; r[a]["images"] = new
    print(f"  recounted: {n} of {len(rows) * len(ARMS)} searches change by one image")
    return rows


def table(rows, keys):
    return {a: np.array([[100 * np.mean([r[a]["right"] for r in rows if r["sample"] == k]), np.mean([r[a]["images"] for r in rows if r["sample"] == k]), 100 * np.mean([r[a]["far"] <= 1 for r in rows if r["sample"] == k])] for k in keys]) for a, _ in ARMS}


def diff(a, b, lab):
    d = (a - b)[:, :2]; c = np.percentile(d[rng.integers(len(d), size=(20000, len(d)))].mean(1), [2.5, 97.5], axis=0)
    return f"    {lab}: {d[:,0].mean():+5.1f} points ({c[0][0]:+.1f} to {c[1][0]:+.1f}), {d[:,1].mean():+.2f} images ({c[0][1]:+.2f} to {c[1][1]:+.2f}); better on {(d[:,0] > 0).sum()}, worse on {(d[:,0] < 0).sum()}"


out = {}
for data in ("fastgym", "deepfocus"):
    for sig, nm in (("raw", "brightness left in"), ("corrected", "brightness divided out")):
        rows = json.load(open(f"outputs/combined/{data}_{sig}.json")); rows = recount(rows, sig) if data == "fastgym" else rows; keys = sorted({r["sample"] for r in rows}, key=lambda k: (str(type(k)), k)); T = table(rows, keys); out[f"{data} {sig}"] = {a: T[a].tolist() for a in T}
        print(f"\n{data.upper()}, {nm}: {len(rows)} starts on {len(keys)} {'samples' if data == 'fastgym' else 'fields of view'}")
        groups = [("all", slice(None))]
        if data == "fastgym":
            test = np.array([k not in DEV for k in keys]); groups.append(("30 test samples", test)); rl = np.array(json.load(open("outputs/probe_jump/finish_scores.json"))["RL agent, recorded images only"])[:, :2]
        for g, ix in groups:
            print(f"  {g}:")
            for a, lab in ARMS: print(f"    {lab:55s} {f(T[a][ix])}; within one step {T[a][ix][:,2].mean():.1f}%")
            if data == "fastgym": print(f"    {'RL agent, recorded images only':55s} {f(rl[ix])}")
            print(diff(T["jump"][ix], T["bayes"][ix], "jump (middle) minus Bayesian only"))
            print(diff(T["jump_top"][ix], T["bayes"][ix], "jump (most likely) minus Bayesian only"))
            print(diff(T["jump_top"][ix], T["bayes6"][ix], "jump (most likely) minus same 6 images, no jump"))
            if data == "fastgym":
                for a in ("bayes", "jump_top"): print(diff(T[a][ix][:, :2], rl[ix], f"{a} minus RL"))
        for a in ("jump", "jump_top"): print(f"  {a}: jumped in {100*np.mean([r[a]['jumped'] for r in rows]):.0f}% of searches, landed on the answer in {100*np.mean([r[a]['jump_hit'] for r in rows]):.1f}%; limit of 25 reached in {100*np.mean([r[a]['images'] >= 25 for r in rows]):.1f}%")
json.dump(out, open("outputs/combined/scores.json", "w"))
