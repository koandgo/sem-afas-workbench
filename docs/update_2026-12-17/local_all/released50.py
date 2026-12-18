"""Our calibrated Bayesian search under the benchmark's RELEASED rules, on the standard 50 starts per sample, so it can sit in
the same table as the benchmark's controllers (outputs/starts50/baseline_table.md).

Released rules, as in baselines/episode.py:
  - a request up to 2 steps past the recorded grid gets the benchmark's simulated frame (the open-world margin);
  - a request farther out ends the run at once as "left_area", which counts as a failure;
  - every request costs one image, the start included, and going back to the chosen setting costs one image;
  - 25-image limit; success means stopping exactly on the expert's setting.
Starts: outputs/fixed_starts_50.csv (2,000 starts: 50 per sample, edge starts included).
Search and settings unchanged from the head-to-head (stop below 5%, half step, untrained), brightness left in and divided out.

    .venv/Scripts/python.exe local/released50.py   -> outputs/released50/ours_{raw,corrected}.json, outputs/released50/results.txt
"""
import csv, json, os, sys, time
from pathlib import Path
sys.path.insert(0, "local")
import h2h_sim as H        # sets GP_GAP=0.05, GP_SCALE=0.5 before combined is imported; serves the 2-step simulated margin
import numpy as np
from concurrent.futures import ProcessPoolExecutor

OUT = Path("outputs/released50"); OUT.mkdir(parents=True, exist_ok=True)


def starts50():
    return [(int(r["volume_id"][-2:]), tuple(int(r[k]) for k in ("off_z", "off_x", "off_y")), r["stratum"])
            for r in csv.DictReader(open("outputs/fixed_starts_50.csv", encoding="utf-8"))]


def one(a):
    sig, v, st = a
    C = H.patch(); p = C.Play("fastgym", sig, (v, st)); r = p.finish()
    # released rule: the first request past the simulated margin ends the run as a failure (left_area)
    left = next((i for i, x in enumerate(r["trail"]) if tuple(x) in p.bad), None)
    if left is not None:
        return dict(right=False, images=left + 1, outcome="left_area", trail=r["trail"][:left + 1])
    return dict(right=r["right"], images=r["images"], outcome="success" if r["right"] else "wrong_stop", trail=r["trail"])


def recount(rows, sig):
    """Same rule as h2h_sim.recount, over every image served (recorded or simulated): going back costs one image unless the
    last image served is the chosen one. Left-area runs keep their count."""
    S, _ = H.sharp_sim(sig); n = 0
    for r in rows:
        if r["outcome"] == "left_area":
            continue
        v, st, t = r["sample"], r["start"], r["trail"]
        key = lambda x: S[v][tuple(p + q for p, q in zip(st, x))]
        rec = [x for x in t if tuple(p + q for p, q in zip(st, x)) in S[v]]
        b = max(rec, key=key); assert (tuple(p + q for p, q in zip(st, b)) == (0, 0, 0)) == r["right"]
        new = len(t) + (b != rec[-1]); n += new != r["images"]; r["images"] = new
    print(f"  recounted: {n} of {len(rows)} runs change by one image")
    return rows


def table(rows, keep=lambda r: True):
    vs = sorted({r["sample"] for r in rows if keep(r)})
    m = np.array([[100 * np.mean([r["right"] for r in rows if r["sample"] == v and keep(r)]),
                   np.mean([r["images"] for r in rows if r["sample"] == v and keep(r)])] for v in vs])
    return m


def fmt(m):
    return f"{m[:, 0].mean():5.1f} ± {m[:, 0].std(ddof=1):4.1f}% in {m[:, 1].mean():4.1f} ± {m[:, 1].std(ddof=1):3.1f} images"


if __name__ == "__main__" and "--paired" not in sys.argv:
    S = starts50(); t0 = time.time(); lines = []
    say = lambda x="": (print(x, flush=True), lines.append(x))
    say("Our calibrated Bayesian search under the benchmark's released rules (simulated 2-step margin, leaving it ends the run,")
    say("25 images, return charged), on the standard 50 starts per sample (outputs/fixed_starts_50.csv, edge starts included).")
    say("Mean ± SD between the 40 samples, as in outputs/starts50/baseline_table.md.\n")
    for sig, lab in (("raw", "brightness left in"), ("corrected", "brightness divided out")):
        with ProcessPoolExecutor(6) as p:
            R = list(p.map(one, [(sig, v, st) for v, st, _ in S], chunksize=8))
        rows = recount([dict(sample=v, start=list(st), stratum=k, **r) for (v, st, k), r in zip(S, R)], sig)
        json.dump(rows, open(OUT / f"ours_{sig}.json", "w"))
        say(f"Our Bayesian search, {lab}  [{time.time() - t0:.0f}s]")
        say(f"  all 40 samples      {fmt(table(rows))}")
        say(f"  samples 1-13        {fmt(table(rows, lambda r: r['sample'] <= 13))}")
        say(f"  samples 14-40       {fmt(table(rows, lambda r: r['sample'] >= 14))}")
        for k in ("edge", "border", "inner"):
            say(f"  {k:6s} starts only  {fmt(table(rows, lambda r, k=k: r['stratum'] == k))}")
        say(f"  left the area in {100 * np.mean([r['outcome'] == 'left_area' for r in rows]):.1f}% of runs; "
            f"hit the 25-image limit in {100 * np.mean([r['images'] >= 25 for r in rows]):.1f}%\n")
    (OUT / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def paired():
    """Paired bootstrap over the 40 samples against the rows of outputs/starts50/per_sample_scores.csv (25-image limit)."""
    ref = {}
    for r in csv.DictReader(open("outputs/starts50/per_sample_scores.csv", encoding="utf-8")):
        if r["limit"] == "25":
            ref.setdefault(r["method"], {})[int(r["sample"][-2:])] = (100 * float(r["success"]), float(r["images"]))
    out = []
    for sig, lab in (("raw", "left in"), ("corrected", "divided out")):
        rows = json.load(open(OUT / f"ours_{sig}.json")); O = table(rows)
        for name in ("RL agent as published, 3 seeds", "v3_clean (their main entry)", "beacon"):
            B = np.array([ref[name][v] for v in range(1, 41)]); d = O - B
            c = np.percentile(d[np.random.default_rng(0).integers(40, size=(20000, 40))].mean(1), [2.5, 97.5], axis=0)
            out.append(f"  ours ({lab}) minus {name}: {d[:, 0].mean():+5.1f} points ({c[0][0]:+.1f} to {c[1][0]:+.1f}), "
                       f"{d[:, 1].mean():+.2f} images ({c[0][1]:+.2f} to {c[1][1]:+.2f}); "
                       f"better on {int((d[:, 0] > 0).sum())}, worse on {int((d[:, 0] < 0).sum())} samples")
    return out


if __name__ == "__main__" and "--paired" in sys.argv:
    txt = ["Paired against the benchmark's saved runs on the same 50 starts (20,000 bootstrap draws over samples, seed 0):"] + paired()
    print("\n".join(txt))
    with open(OUT / "results.txt", "a", encoding="utf-8") as f:
        f.write("\n".join(txt) + "\n")
