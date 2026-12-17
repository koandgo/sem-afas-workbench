"""Their v4 entry next to our Bayesian search and the RL agent on the same non-edge starts (local/v4_inner.py output).

    .venv/Scripts/python.exe local/v4_inner_score.py  ->  outputs/v4_inner/compare.txt and compare.json

Mean +- SD between per-sample averages (ddof=1); paired differences with a bootstrap over the 30 test samples (20,000 draws,
seed 0).  Ours: the planned Bayesian-only search (stop below 10%, unit step), brightness left in (raw) and divided out
(corrected).  RL: recorded images only, 25 images.  v4 'strict' counts a run that hits the limit as a miss (their replay);
'lenient' counts it if it is sitting on the best setting.  'No synthetic image' keeps the starts where v4 never imaged a
synthetic off-grid frame (our rules would have refused those settings); ours is scored on exactly the same starts."""
import csv, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; O = ROOT / "outputs" / "v4_inner"
DEV = [2, 6, 10, 15, 19, 22, 26, 30, 34, 38]; TEST = [v for v in range(1, 41) if v not in DEV]
lines = []
def say(s=""): print(s); lines.append(s)

half = {v: tuple(int(h) for h in np.load(ROOT / "local" / "v4_run" / "tables" / f"vol_{v:02d}.npz")["half"]) for v in range(1, 41)}
start_of = {}   # (sample, order) -> offset from the best setting, as our result files store it
for r in csv.DictReader(open(ROOT / "outputs" / "fixed_starts_inner.csv", encoding="utf-8")):
    v = int(r["volume_id"][4:])
    start_of[(v, int(r["order"]))] = tuple(int(r[c]) - h for c, h in zip(("iz", "ix", "iy"), half[v]))
E = {}
for r in csv.DictReader(open(O / "v4_inner_episodes.csv", encoding="utf-8")):
    v = int(r["volume_id"][4:]); k = (v, start_of[(v, int(r["order"]))])
    E.setdefault(int(r["limit"]), {})[k] = (r["outcome"] == "success", int(r["at_best"]) == 1, int(r["images"]), int(r["synthetic_images"]) > 0)
ours = {}
for sig in ("raw", "corrected"):
    for x in json.load(open(ROOT / "outputs" / "combined" / f"fastgym_{sig}.json")):
        ours.setdefault(sig, {})[(x["sample"], tuple(x["start"]))] = (x["bayes"]["right"], x["bayes"]["images"])
assert set(ours["raw"]) == set(E[25]) == set(E[50]), "start sets differ"
rob = json.load(open(ROOT / "outputs" / "combined" / "fastgym_robust.json"))
fs = json.load(open(ROOT / "outputs" / "probe_jump" / "finish_scores.json"))["RL agent, recorded images only"]

def per_sample(get, keys):
    out = {}
    for k in keys:
        out.setdefault(k[0], []).append(get(k))
    return {v: np.mean(np.array(a, float), 0) for v, a in out.items()}
K = sorted(E[25])
M = {}
for L in (25, 50):
    M[f"v4, {L} images, strict"] = per_sample(lambda k: (100 * E[L][k][0], E[L][k][2]), K)
    M[f"v4, {L} images, lenient"] = per_sample(lambda k: (100 * E[L][k][1], E[L][k][2]), K)
for sig in ("raw", "corrected"):
    M[f"ours, {sig}"] = per_sample(lambda k: (100 * ours[sig][k][0], ours[sig][k][1]), K)
    chk = np.array([M[f"ours, {sig}"][v] for v in TEST]); ref = np.array(rob[sig]["test"]["0.1,1"])
    assert np.allclose(chk[:, 0], ref[:, 0]) and np.abs(chk[:, 1] - ref[:, 1]).max() < 0.2, sig   # images: the published table is a rerun, up to 0.15 apart on 3 samples
M["RL agent"] = {v: np.array(fs[v - 1][:2], float) for v in range(1, 41)}

rng = np.random.default_rng(0); B = rng.integers(30, size=(20000, 30))
def row(name, vols):
    A = np.array([M[name][v] for v in vols]); return A
say("Their v4 entry (official-fold models, walk limit 3) on our 1,794 non-edge starts; 30 test samples")
say(f"{'':30s}{'success %':>16s}{'images':>14s}")
for name in M:
    A = row(name, TEST); say(f"{name:30s}{A[:,0].mean():7.1f} ± {A[:,0].std(ddof=1):4.1f}{A[:,1].mean():8.1f} ± {A[:,1].std(ddof=1):3.1f}")
say()
say("Paired differences on the 30 test samples (95% bootstrap range over samples)")
for a, b in (("v4, 25 images, strict", "ours, corrected"), ("v4, 25 images, strict", "ours, raw"), ("v4, 25 images, strict", "RL agent"),
             ("v4, 25 images, lenient", "ours, corrected"), ("v4, 50 images, strict", "v4, 25 images, strict")):
    x = row(a, TEST) - row(b, TEST); c = np.percentile(x[B].mean(1), [2.5, 97.5], axis=0)
    say(f"  {a} minus {b}: {x[:,0].mean():+.1f} points ({c[0][0]:+.1f} to {c[1][0]:+.1f}), {x[:,1].mean():+.2f} images ({c[0][1]:+.2f} to {c[1][1]:+.2f})")
say()
syn = np.array([E[25][k][3] for k in K]); tk = [k for k in K if k[0] in TEST]
say(f"Runs that imaged a synthetic off-grid frame (25 images): {100*syn.mean():.1f}% of all starts, {100*np.mean([E[25][k][3] for k in tk]):.1f}% on test samples")
clean = [k for k in tk if not E[25][k][3]]; vols = sorted({k[0] for k in clean})
a = per_sample(lambda k: (100 * E[25][k][0], E[25][k][2]), clean)
for sig in ("corrected", "raw"):
    b = per_sample(lambda k: (100 * ours[sig][k][0], ours[sig][k][1]), clean)
    x = np.array([a[v] - b[v] for v in vols]); bb = np.random.default_rng(0).integers(len(vols), size=(20000, len(vols)))
    c = np.percentile(x[bb].mean(1), [2.5, 97.5], axis=0); A = np.array([a[v] for v in vols]); Bq = np.array([b[v] for v in vols])
    say(f"  No synthetic image ({len(clean)} starts, {len(vols)} test samples): v4 {A[:,0].mean():.1f} ± {A[:,0].std(ddof=1):.1f}% in {A[:,1].mean():.1f}, "
        f"ours {sig} {Bq[:,0].mean():.1f} ± {Bq[:,0].std(ddof=1):.1f}% in {Bq[:,1].mean():.1f}; difference {x[:,0].mean():+.1f} ({c[0][0]:+.1f} to {c[1][0]:+.1f})")
say()
say("Per test sample, success % at 25 images (v4 strict / ours corrected / ours raw / RL), where any is below 90:")
for v in TEST:
    r = [M[n][v][0] for n in ("v4, 25 images, strict", "ours, corrected", "ours, raw", "RL agent")]
    if min(r) < 90: say(f"  vol_{v:02d}: " + " / ".join(f"{q:5.1f}" for q in r))
(O / "compare.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
json.dump({n: {v: M[n][v].tolist() for v in range(1, 41) if v in M[n]} for n in M}, open(O / "compare.json", "w"))
