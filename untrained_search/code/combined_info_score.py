"""Score step 4 (information-seeking images 4-6) against Bayesian only, on the design/training sets first, then the test sets.
FASTGym images recounted as in combined_score.py.  Set FILE_TAG (e.g. _win) to score the DeepFocus window runs."""
import json, os, sys
sys.path.insert(0, "local"); import numpy as np
from combined_score import recount, diff, f
DEV = [2, 6, 10, 15, 19, 22, 26, 30, 34, 38]; TRAIN = ("defocus_series", "defocus_series_v2"); tag = os.environ.get("FILE_TAG", ""); out = {}
ARMS = [("bayes", "Bayesian search only"), ("jump_top", "Bayesian 4-6, jump (most likely)"), ("jump", "Bayesian 4-6, jump (middle)"), ("info6", "information-seeking 4-6, no jump"), ("info_jump", "information-seeking 4-6, jump")]
import combined_score as CS; CS.ARMS = ARMS
for data in (("fastgym", "deepfocus") if not tag else ("deepfocus",)):
    for sig, nm in (("raw", "brightness left in"), ("corrected", "brightness divided out")):
        a = json.load(open(f"outputs/combined/{data}{tag}_{sig}.json")); b = {(r["sample"], tuple(r["start"])): r for r in json.load(open(f"outputs/combined/info_{data}{tag}_{sig}.json"))}
        rows = [dict(r, **{k: b[(r["sample"], tuple(r["start"]))][k] for k in ("info6", "info_jump")}) for r in a]
        if data == "fastgym": rows = recount(rows, sig)
        keys = sorted({r["sample"] for r in rows}, key=lambda k: (str(type(k)), k)); T = {k_: np.array([[100 * np.mean([r[k_]["right"] for r in rows if r["sample"] == k]), np.mean([r[k_]["images"] for r in rows if r["sample"] == k])] for k in keys]) for k_, _ in ARMS}
        out[f"{data}{tag} {sig}"] = {k: v.tolist() for k, v in T.items()}; out[f"{data}{tag} keys"] = [str(k) for k in keys]
        sets = [("design samples", np.array([k in DEV for k in keys])), ("30 test samples", np.array([k not in DEV for k in keys]))] if data == "fastgym" else [("training sets", np.array([k.split("/")[0] in TRAIN for k in keys])), ("test sets (neural_tissue, tin_on_carbon)", np.array([k.split("/")[0] not in TRAIN for k in keys]))]
        print(f"\n{data.upper()}{tag}, {nm}: {len(rows)} starts")
        for g, ix in sets:
            print(f"  {g} ({ix.sum()}):")
            for k_, lab in ARMS: print(f"    {lab:38s} {f(T[k_][ix])}")
            for k_ in ("info6", "info_jump"): print(diff(T[k_][ix], T["bayes"][ix], f"{k_} minus Bayesian only"))
            print(diff(T["info_jump"][ix], T["info6"][ix], "info_jump minus info6 (the jump itself)"))
        for k_ in ("info_jump",): print(f"  {k_}: jumped in {100*np.mean([r[k_]['jumped'] for r in rows]):.0f}%, landed on the answer in {100*np.mean([r[k_]['jump_hit'] for r in rows]):.1f}%")
json.dump(out, open(f"outputs/combined/info_scores{tag}.json", "w"))
