"""Standard test starts: 50 unique starts per sample, drawn by stratified random sampling without replacement.

Strata, by Chebyshev distance of the start from the centre of the recorded grid (the best setting; half = grid_size // 2):
    edge    = half        outermost shell: at least one knob at its first or last recorded position (same rule as `on_edge` in fixed_starts_100.csv)
    border  = half - 1    the shell just inside the edge
    inner   = <= half - 2 everything else, except the best setting itself (never a start)
Counts: 5 edge, 5 border, 40 inner. A 7 x 7 x 7 grid has only 26 inner points, so those samples get 5 edge, 19 border, 26 inner.
Sampling: uniform random without replacement inside each stratum, from a fixed seed per sample (numpy PCG64, SeedSequence([20261216, sample number])).
The 50 are then put in random order, so any prefix is also a random draw. Nothing about the images or scores is used.
Writes outputs/fixed_starts_50.csv (same first ten columns as fixed_starts_100.csv, plus stratum, offsets, distances, probes in the margin).
"""
import csv
import numpy as np

SEED, N = 20261216, 50
COUNTS = {"edge": 5, "border": 5}
vols = list(csv.DictReader(open("local/afas-package/bayes_search/tables/volumes.csv", encoding="utf-8")))
rows, summary = [], []
for v in vols:
    vid, g = v["volume_id"], int(v["grid_size"]); c = g // 2
    step = [float(v[k]) for k in ("step_dz_dac", "step_dsx_dac", "step_dsy_dac")]
    pts = np.array([(a, b, d) for a in range(g) for b in range(g) for d in range(g)])            # lexicographic, fixed order
    cheb = np.abs(pts - c).max(1)
    pool = {"edge": np.flatnonzero(cheb == c), "border": np.flatnonzero(cheb == c - 1), "inner": np.flatnonzero((cheb <= c - 2) & (cheb > 0))}
    k = dict(COUNTS); k["inner"] = N - k["edge"] - k["border"]
    if k["inner"] > len(pool["inner"]):                                                          # 7 x 7 x 7: not enough inner points
        k["inner"] = len(pool["inner"]); k["border"] = N - k["edge"] - k["inner"]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(vid[4:])]))
    pick = [(s, int(i)) for s in ("edge", "border", "inner") for i in rng.choice(pool[s], k[s], replace=False)]
    pick = [pick[i] for i in rng.permutation(len(pick))]
    assert len({i for _, i in pick}) == N
    for n, (s, i) in enumerate(pick, 1):
        iz, ix, iy = (int(t) for t in pts[i]); o = np.array([iz, ix, iy]) - c
        out = int(sum(abs(o[a] + sg * 2) > c for a in range(3) for sg in (1, -1)))
        rows.append(dict(volume_id=vid, order=n, iz=iz, ix=ix, iy=iy, focus_dac=int(o[0] * step[0]), stig_x_dac=int(o[1] * step[1]), stig_y_dac=int(o[2] * step[2]),
                         on_edge=int(s == "edge"), is_best=0, stratum=s, off_z=int(o[0]), off_x=int(o[1]), off_y=int(o[2]),
                         chebyshev=int(abs(o).max()), manhattan=int(abs(o).sum()), grid_size=g, probes_in_margin=out))
fields = list(rows[0])
with open("outputs/fixed_starts_50.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
R = rows
print(len(R), "starts,", len({(r["volume_id"], r["iz"], r["ix"], r["iy"]) for r in R}), "unique (sample, setting)")
for s in ("edge", "border", "inner"): print(f"{s:7s} {sum(r['stratum']==s for r in R):4d} ({100*sum(r['stratum']==s for r in R)/len(R):.1f}%)")
for g in (7, 9, 11):
    q = [r for r in R if r["grid_size"] == g]
    print(f"grid {g}: {len(q)//N} samples, " + ", ".join(f"{s} {sum(r['stratum']==s for r in q)//(len(q)//N)}" for s in ("edge", "border", "inner")))
print("Chebyshev distance from best:", dict(sorted({d: sum(r['chebyshev'] == d for r in R) for d in range(1, 6)}.items())))
print("share with at least one +-2 probe in the margin: %.1f%%" % (100 * np.mean([r["probes_in_margin"] > 0 for r in R])))
print("by stratum:", {s: round(100 * np.mean([r["probes_in_margin"] > 0 for r in R if r["stratum"] == s]), 1) for s in ("edge", "border", "inner")})
print("mean Manhattan distance: %.2f" % np.mean([r["manhattan"] for r in R]))
