"""Tune BO-Focus's two hand-set values on the 40 SEM-FASTGym samples instead of DeepFocus, then test on DeepFocus.

Grid: stop threshold GP_GAP in {0.02, 0.05, 0.1, 0.2} x step scale GP_SCALE in {0.5, 0.75, 1.0} (0.05/0.5 is the
DeepFocus-tuned choice in use, 0.1/1.0 the hand-set "planned" one). Each is scored on the first 10 non-edge starts of every
FASTGym sample under fair rules (recorded images only, 25 images, return charged), brightness left in; the pick is the
highest exact success (mean over the 40 samples), ties broken by fewer images. The pick, the DeepFocus-tuned and the
planned settings are then run on every DeepFocus start (47 fields), reported for all fields and for the 40 training / 7 test
fields separately.   python -I local/tune_on_fastgym.py  -> outputs/combined/tune_on_fastgym.{json,txt}"""
import json, os, sys, time
sys.path.insert(0, "local")
import numpy as np
from concurrent.futures import ProcessPoolExecutor

def one(a):
    import combined as C
    kind, sig, start = a; return C.Play(kind, sig, start).finish()

def run(kind, gap, scale, per=0, only=""):
    os.environ["GP_GAP"], os.environ["GP_SCALE"], os.environ["DF_ONLY"] = str(gap), str(scale), only
    import combined as C
    S = C.starts(kind, "raw", per)
    with ProcessPoolExecutor(6) as p: R = list(p.map(one, [(kind, "raw", x) for x in S], chunksize=8))
    key = (lambda x: x[0]) if kind == "fastgym" else (lambda x: x[0].split("/")[0] + "/" + x[0].split("/")[1] if "/" in x[0] else x[0])
    by = {}
    for x, r in zip(S, R): by.setdefault(x[0], []).append((r["right"], r["images"]))
    m = np.array([[100 * np.mean([a for a, _ in v]), np.mean([b for _, b in v])] for v in by.values()])
    return m, list(by)

if __name__ == "__main__":
    t0 = time.time(); lines = []; say = lambda s: (print(s, flush=True), lines.append(s))
    fmt = lambda m: f"{m[:, 0].mean():5.1f} ± {m[:, 0].std(ddof=1):4.1f}% in {m[:, 1].mean():4.1f} ± {m[:, 1].std(ddof=1):3.1f} images"
    say("Tuning on SEM-FASTGym (40 samples, 10 non-edge starts each, fair rules, brightness left in)")
    res = {}
    for gap in (0.02, 0.05, 0.1, 0.2):
        for sc in (0.5, 0.75, 1.0):
            m, _ = run("fastgym", gap, sc, per=10); res[(gap, sc)] = m
            say(f"  stop {gap:<4} step {sc:<4}  {fmt(m)}   [{time.time() - t0:.0f}s]")
    pick = max(res, key=lambda k: (round(res[k][:, 0].mean(), 1), -res[k][:, 1].mean()))
    say(f"picked on FASTGym: stop {pick[0]}, step {pick[1]}\n")
    import deepfocus_jump as J
    fields = sorted({t.split("/")[0] for t, _, _ in J.rows()}); say(f"DeepFocus series groups: {fields}")
    out = {"fastgym": {f"{k[0]}/{k[1]}": res[k].tolist() for k in res}, "pick": pick, "deepfocus": {}}
    for name, (gap, sc) in (("tuned on FASTGym", pick), ("tuned on DeepFocus training fields (in use)", (0.05, 0.5)), ("planned (hand-set)", (0.1, 1.0))):
        m, keys = run("deepfocus", gap, sc)
        test = np.array([("neural_tissue" in k or "tin_on_carbon" in k) for k in keys])
        say(f"DeepFocus, {name} (stop {gap}, step {sc}):")
        say(f"  all {len(keys)} fields   {fmt(m)}")
        say(f"  40 training fields {fmt(m[~test])}" if (~test).sum() > 1 else "")
        say(f"  7 test fields      {fmt(m[test])}" if test.sum() > 1 else "")
        out["deepfocus"][name] = dict(gap=gap, step=sc, per_field=dict(zip(keys, m.tolist())))
    json.dump(out, open("outputs/combined/tune_on_fastgym.json", "w"), indent=1, default=float)
    open("outputs/combined/tune_on_fastgym.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
