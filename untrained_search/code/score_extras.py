"""The extra scoring run inline during the overnight work (17 Dec 2026), saved as one script so every table in the report can be rerun.
    python local/score_extras.py misses            -> outputs/combined/misses.txt
    python local/score_extras.py win_by_series     -> outputs/combined/win_by_series.txt
    python local/score_extras.py calibration       -> outputs/combined/calibration.txt
    python local/score_extras.py middle_jump       -> outputs/combined/middle_jump.txt
    python local/score_extras.py calibration_train -> outputs/combined/calibration_train.txt
    python local/score_extras.py fastgym_vs_rl     -> the "Against RL" lines appended to outputs/combined/fastgym_robust.txt
Every bootstrap draws 20,000 resamples of samples or fields with seed 0, as when the files were made."""
import json, sys
sys.path.insert(0, "local")
import numpy as np

TRAIN = ("defocus_series", "defocus_series_v2"); TEST = ("neural_tissue", "tin_on_carbon"); DEV = {2, 6, 10, 15, 19, 22, 26, 30, 34, 38}


def misses():
    """Why the Bayesian-only search misses on FASTGym: stopped early, chose a sharper-scoring image, or ended on one."""
    from probe_jump_finish import sharp
    for sig, nm in (("raw", "left in"), ("corrected", "divided out")):
        S = sharp(sig); R = json.load(open(f"outputs/combined/fastgym_{sig}.json")); kinds = {"right": 0, "ended sharper than the answer": 0, "answer imaged but a sharper one chosen": 0, "stopped before reaching the answer": 0}; per = {}
        for r in R:
            v, st = r["sample"], r["start"]; t = r["bayes"]["trail"]; ab = lambda x: tuple(a + b for a, b in zip(st, x)); rec = [x for x in t if ab(x) in S[v]]; b = max(rec, key=lambda x: S[v][ab(x)])
            if ab(b) == (0, 0, 0): k = "right"
            elif (0, 0, 0) in [ab(x) for x in rec]: k = "answer imaged but a sharper one chosen"
            elif S[v][ab(b)] > S[v][(0, 0, 0)]: k = "ended sharper than the answer"
            else: k = "stopped before reaching the answer"
            kinds[k] += 1; per.setdefault(v, []).append(k)
        n = len(R); miss = n - kinds["right"]; print(f"\nFASTGym, brightness {nm}: {miss} misses of {n} searches")
        for k, c in kinds.items():
            if k != "right": print(f"  {k:42s} {c:4d}  ({100*c/max(miss,1):.0f}% of misses)")
        sharper = {v: sum(S[v][o] > S[v][(0, 0, 0)] for o in S[v]) for v in S}; print("  samples where some recorded setting is sharper than the answer:", {v: c for v, c in sharper.items() if c})
        print("  samples under 60% right:", {v: round(100 * np.mean([k == "right" for k in ks])) for v, ks in sorted(per.items()) if np.mean([k == "right" for k in ks]) < .6})


def win_by_series():
    """DeepFocus windows grouped by original field of view (bootstrap over fields, not windows). Needs outputs/combined/info_scores_win.json."""
    d = json.load(open("outputs/combined/info_scores_win.json")); keys = d["deepfocus_win keys"]; ser = np.array([k.split("#")[0] for k in keys]); S = sorted(set(ser)); rng = np.random.default_rng(0)
    print("Windows grouped by original field of view (bootstrap over the 47 fields, not the 380 windows)")
    for sig, nm in (("raw", "left in"), ("corrected", "divided out")):
        T = {a: np.array(v) for a, v in d[f"deepfocus_win {sig}"].items()}; G = {a: np.array([T[a][ser == s].mean(0) for s in S]) for a in T}
        for g, ix in (("training sets", np.array([s.split("/")[0] in TRAIN for s in S])), ("test sets", np.array([s.split("/")[0] not in TRAIN for s in S]))):
            print(f"\n{nm}, {g} ({ix.sum()} fields of view):")
            for a in ("bayes", "jump_top", "info6", "info_jump"): m = G[a][ix]; print(f"  {a:9s} {m[:,0].mean():5.1f} ± {m[:,0].std(ddof=1):4.1f}% in {m[:,1].mean():4.1f} ± {m[:,1].std(ddof=1):3.1f} images")
            for a in ("jump_top", "info_jump"):
                x = (G[a] - G["bayes"])[ix]; c = np.percentile(x[rng.integers(len(x), size=(20000, len(x)))].mean(1), [2.5, 97.5], axis=0); print(f"  {a} minus Bayesian only: {x[:,0].mean():+.1f} points ({c[0][0]:+.1f} to {c[1][0]:+.1f}), {x[:,1].mean():+.2f} images ({c[0][1]:+.2f} to {c[1][1]:+.2f})")


def _load_test(tag, sig):
    a = json.load(open(f"outputs/combined/deepfocus{tag}_{sig}.json")); b = {(r["sample"], tuple(r["start"])): r for r in json.load(open(f"outputs/combined/info_deepfocus{tag}_{sig}.json"))}
    rows = [dict(r, **{k: b[(r["sample"], tuple(r["start"]))][k] for k in ("info6", "info_jump")}) for r in a if r["sample"].split("/")[0] in TEST]
    ser = sorted({r["sample"].split("#")[0] for r in rows}); fields = sorted({r["sample"] for r in rows}); per = {a_: {} for a_ in ("bayes", "jump_top", "info_jump")}
    for a_ in per:
        F = {f: np.mean([[r[a_]["right"] * 100, r[a_]["images"]] for r in rows if r["sample"] == f], 0) for f in fields}
        for s in ser: per[a_][s] = np.mean([F[f] for f in fields if f.split("#")[0] == s], 0)
    return ser, per


def calibration():
    """DeepFocus test fields: calibrated (half step, stop 5%, chosen on the training fields) against the planned settings."""
    rng = np.random.default_rng(0)
    print("DeepFocus TEST fields only; step size and stop set beforehand on the training fields (half step, stop below 5%) vs the planned settings (step as set, stop below 10%).")
    print("Mean ± SD over the 7 original fields of view; windows averaged within each field first. Ranges: bootstrap over the 7 fields (few, so rough).")
    for tag, lab in (("", "original 7 fields"), ("_win", "windows of those 7 fields")):
        for sig, nm in (("raw", "left in"), ("corrected", "divided out")):
            s0, p0 = _load_test(tag, sig); s1, p1 = _load_test(tag + "_cal", sig); assert s0 == s1
            print(f"\n{lab}, brightness {nm}:")
            for a_, al in (("bayes", "Bayesian only"), ("jump_top", "Bayesian 4-6 + jump"), ("info_jump", "info-seeking 4-6 + jump")):
                A = np.array([p0[a_][s] for s in s0]); B = np.array([p1[a_][s] for s in s0]); d = B - A; c = np.percentile(d[rng.integers(len(d), size=(20000, len(d)))].mean(1), [2.5, 97.5], axis=0)
                print(f"  {al:26s} planned {A[:,0].mean():5.1f} ± {A[:,0].std(ddof=1):4.1f}% in {A[:,1].mean():4.1f} | calibrated {B[:,0].mean():5.1f} ± {B[:,0].std(ddof=1):4.1f}% in {B[:,1].mean():4.1f} | change {d[:,0].mean():+.1f} ({c[0][0]:+.1f} to {c[1][0]:+.1f}) points, {d[:,1].mean():+.2f} images")
            B0 = np.array([p1["bayes"][s] for s in s0])
            for a_ in ("jump_top", "info_jump"): d = np.array([p1[a_][s] for s in s0]) - B0; c = np.percentile(d[rng.integers(len(d), size=(20000, len(d)))].mean(1), [2.5, 97.5], axis=0); print(f"  calibrated: {a_} minus Bayesian only {d[:,0].mean():+.1f} ({c[0][0]:+.1f} to {c[1][0]:+.1f}) points, {d[:,1].mean():+.2f} images")


def middle_jump():
    """Middle-of-the-guesses jump vs most-likely jump vs Bayesian only on DeepFocus, by original field of view."""
    rng = np.random.default_rng(0)
    def grp(tag, sig):
        a = json.load(open(f"outputs/combined/deepfocus{tag}_{sig}.json")); fields = sorted({r["sample"] for r in a}); out = {}
        for k in ("bayes", "jump", "jump_top"):
            F = {f: np.mean([[100 * r[k]["right"], r[k]["images"]] for r in a if r["sample"] == f], 0) for f in fields}; S = sorted({f.split("#")[0] for f in fields})
            out[k] = {s: np.mean([F[f] for f in fields if f.split("#")[0] == s], 0) for s in S}
        return out
    def ci(d): return np.percentile(d[rng.integers(len(d), size=(20000, len(d)))].mean(1), [2.5, 97.5], axis=0)
    print("Middle jump vs most-likely jump vs Bayesian only, DeepFocus, by original field of view (mean ± SD over fields; ranges bootstrap over the fields in that group).")
    for tag, lab in (("", "original fields"), ("_win", "windows"), ("_cal", "original fields, calibrated"), ("_win_cal", "windows, calibrated")):
        for sig, nm in (("raw", "left in"), ("corrected", "divided out")):
            o = grp(tag, sig); S = sorted(o["bayes"])
            for g, ix in (("training", [s for s in S if s.split("/")[0] in TRAIN]), ("test", [s for s in S if s.split("/")[0] not in TRAIN])):
                if not ix: continue
                A = {k: np.array([o[k][s] for s in ix]) for k in o}; line = f"{lab:28s} {nm:11s} {g:8s} ({len(ix):2d}): "
                line += " | ".join(f"{k} {A[k][:,0].mean():5.1f} ± {A[k][:,0].std(ddof=1):4.1f}% in {A[k][:,1].mean():4.1f}" for k in ("bayes", "jump", "jump_top"))
                d = A["jump"] - A["bayes"]; c = ci(d); line += f" || middle minus Bayesian {d[:,0].mean():+.1f} ({c[0][0]:+.1f} to {c[1][0]:+.1f}), {d[:,1].mean():+.2f} images"
                d = A["jump"] - A["jump_top"]; c = ci(d); line += f"; middle minus most likely {d[:,0].mean():+.1f} ({c[0][0]:+.1f} to {c[1][0]:+.1f})"
                print(line)


def calibration_train():
    """DeepFocus training fields: calibrated vs planned settings, and the jump against Bayesian only under calibration."""
    rng = np.random.default_rng(0); ARMS = ("bayes", "jump", "jump_top", "info_jump")
    def load(tag, sig):
        a = json.load(open(f"outputs/combined/deepfocus{tag}_{sig}.json")); b = {(r["sample"], tuple(r["start"])): r for r in json.load(open(f"outputs/combined/info_deepfocus{tag}_{sig}.json"))}
        rows = [dict(r, **{k: b[(r["sample"], tuple(r["start"]))][k] for k in ("info6", "info_jump")}) for r in a if r["sample"].split("/")[0] in TRAIN]
        fields = sorted({r["sample"] for r in rows}); S = sorted({f.split("#")[0] for f in fields}); out = {}
        for k in ARMS:
            F = {f: np.mean([[100 * r[k]["right"], r[k]["images"]] for r in rows if r["sample"] == f], 0) for f in fields}
            out[k] = np.array([np.mean([F[f] for f in fields if f.split("#")[0] == s], 0) for s in S])
        return S, out
    def ci(d): return np.percentile(d[rng.integers(len(d), size=(20000, len(d)))].mean(1), [2.5, 97.5], axis=0)
    lab = {"bayes": "Bayesian only", "jump": "Bayesian, then jump (middle)", "jump_top": "Bayesian, then jump (most likely)", "info_jump": "Information-seeking, then jump"}
    print("DeepFocus TRAINING fields only (40 fields of view; windows averaged within their field first). Planned settings (step as set, stop 10%) vs calibrated (half step, stop 5%). Ranges: bootstrap over the 40 fields.")
    for tag, name in (("", "original fields"), ("_win", "windows")):
        for sig, nm in (("raw", "left in"), ("corrected", "divided out")):
            s0, P = load(tag, sig); s1, C = load(tag + "_caltrain", sig); assert s0 == s1
            print(f"\n{name}, brightness {nm}:")
            for k in ARMS: print(f"  {lab[k]:34s} planned {P[k][:,0].mean():5.1f} ± {P[k][:,0].std(ddof=1):4.1f}% in {P[k][:,1].mean():4.1f} | calibrated {C[k][:,0].mean():5.1f} ± {C[k][:,0].std(ddof=1):4.1f}% in {C[k][:,1].mean():4.1f}")
            for k in ARMS[1:]:
                d = C[k] - C["bayes"]; c = ci(d); print(f"  calibrated: {lab[k]} minus Bayesian only {d[:,0].mean():+.1f} ({c[0][0]:+.1f} to {c[1][0]:+.1f}) points, {d[:,1].mean():+.2f} images ({c[0][1]:+.2f} to {c[1][1]:+.2f})")
            d = C["bayes"] - P["bayes"]; c = ci(d); print(f"  calibration itself, Bayesian only: {d[:,0].mean():+.1f} ({c[0][0]:+.1f} to {c[1][0]:+.1f}) points, {d[:,1].mean():+.2f} images")


def fastgym_vs_rl():
    """The stop-rule settings picked on the design samples (fastgym_robust.py) against the RL agent, recorded images only, on the 30 test samples."""
    d = json.load(open("outputs/combined/fastgym_robust.json")); f = json.load(open("outputs/probe_jump/finish_scores.json"))
    test = [v for v in range(1, 41) if v not in DEV]; RL = np.array([f["RL agent, recorded images only"][v - 1][:2] for v in test]); rng = np.random.default_rng(0)
    print("\nAgainst RL (recorded images only) on the 30 test samples:")
    for sig, k in (("raw", "0.05,1"), ("corrected", "0.05,0.5"), ("raw", "0.1,1"), ("corrected", "0.1,1")):
        A = np.array(d[sig]["test"][k]); x = A - RL; c = np.percentile(x[rng.integers(30, size=(20000, 30))].mean(1), [2.5, 97.5], axis=0)
        print(f"  {sig:9s} stop {k}: {A[:,0].mean():.1f}% in {A[:,1].mean():.1f} minus RL {RL[:,0].mean():.1f}% in {RL[:,1].mean():.1f}: {x[:,0].mean():+.1f} points ({c[0][0]:+.1f} to {c[1][0]:+.1f}), {x[:,1].mean():+.2f} images")


if __name__ == "__main__":
    {"misses": misses, "win_by_series": win_by_series, "calibration": calibration, "middle_jump": middle_jump, "calibration_train": calibration_train, "fastgym_vs_rl": fastgym_vs_rl}[sys.argv[1]]()
