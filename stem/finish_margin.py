"""MARGIN VERSION (edges offered). Positions outside the 7x7x7 grid exist as simulated images (stem/margin_sim.py,
feat_ext.npy: 11 values per knob, -450..450 nm, index 2..8 real) and are offered like any other neighbour.  Looking
further out than the two-step margin ends the run as a failure ("left the area"), as in the SEM benchmark.
Scored two ways: benchmark rule (only the final stop counts) and strict rule (any accepted move to a simulated
position is a failure).  Starts: the 343 real positions.  Everything else is as described below.

Finish-only test on the MoS2 STEM series: v4's neighbour-check finish (v4/ctrl.py, walk limit 3) run from every
one of the 343 grid positions, with no probes and no jump.  Models are SEM-trained only; nothing is fitted here.

    python -I stem/finish_test.py              (needs stem/feat_crop388.npy, written by stem/jump_test.py)

The grid is used as recorded: one "step" = one grid point (-250, -150, -50, 0, 50, 150, 250 nm), so the uneven
spacing is ignored.  The optimum is the centre (0, 0, 0).  The loop below is v4/ctrl.controller's finish, copied, with
three differences forced by the data:
  - it starts at the start position instead of a jump landing, with a zero hint (first check: +focus);
  - positions outside the 7x7x7 grid have no image, so they are not candidates (no image is spent on them);
  - nothing else: same move rule (sharper AND ranker P > 0.2), same direction-model ordering, same walk limit.
Models used: the all-40 model (night2/out/j2/final_model/v4_all40.joblib) and, where present, each of the five fold
models (v3_clean/cache/models_<key> + finish/cache/dir_all_<key>), one process per model.
"""
import itertools, sys, time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
import numpy as np
import joblib

FEAT = sys.argv[1] if len(sys.argv) > 1 else "feat_ext.npy"
ND, LV, PTHR, WALK, BUDGET = 134, 133, 0.2, 3, 50
DIFF = np.r_[0:134]
E = np.eye(3, dtype=int)
DIRS = np.array([sg * E[ax] for ax in range(3) for sg in (1, -1)])
NM = np.array([-450, -350, -250, -150, -50, 0, 50, 150, 250, 350, 450])
OPT = np.array([5, 5, 5])
real = lambda p: all(2 <= c <= 8 for c in p)


def keep(d):
    return np.r_[0:d * ND, (d + 1) * ND:6 * ND]


def rank_x(fa, fb, d):
    return np.hstack([fb[:, DIFF] - fa[:, DIFF], np.asarray(d, np.float32)]).astype(np.float32)


def episode(F, start, rank, dirs):
    """Returns (final grid index, images used, looks outside, accepted a move outside, left the area)."""
    b = tuple(int(c) for c in start)
    land = b
    feats = {b: F[b]}
    images = 1
    here = b
    hint = np.zeros(3)
    rejected, first = set(), True
    looks, went_out = 0, False
    while True:
        cand = [(d, tuple(int(c) for c in np.array(b) + DIRS[d])) for d in range(6)]
        cand = [(d, p) for d, p in cand if p not in rejected]
        cand = [(d, p) for d, p in cand if max(abs(p[k] - land[k]) for k in range(3)) <= WALK]
        if not cand or BUDGET - images <= 1:
            break
        free = [(d, p) for d, p in cand if p in feats]
        if free:
            d, p = free[0]
        elif first:
            d, p = max(cand, key=lambda q: abs(hint[q[0] // 2]) + (10 if (hint[q[0] // 2] >= 0) == (q[0] % 2 == 0) else 0))
            first = False
        else:
            fb = feats[b][:ND]
            x = np.full((6, ND), np.nan, np.float32)
            for k in range(6):
                q = tuple(int(c) for c in np.array(b) + DIRS[k])
                if q in feats:
                    x[k] = feats[q][:ND] - fb
            xx = x.reshape(1, 6 * ND)
            rate = {k: dirs[k].predict_proba(xx[:, keep(k)])[0, 1] for k, _ in cand}
            d, p = max(cand, key=lambda q: rate[q[0]])
        if p not in feats:
            images += 1
            if not all(0 <= c <= 10 for c in p):
                return p, images, looks, went_out, True          # beyond the two-step margin: the run ends as a failure
            feats[p] = F[p]; here = p
            looks += not real(p)
        fp, fb = feats[p], feats[b]
        pr = rank.predict_proba(rank_x(fb[None], fp[None], DIRS[d][None]))[0, 1]
        if fp[LV] > fb[LV] and pr > PTHR:
            rejected.add(b); hint = hint - DIRS[d]; b = p
            went_out |= not real(p)
        else:
            rejected.add(p)
    if here != b:
        images += 1
    return b, images, looks, went_out, False


def run_model(job):
    name, rank_file, dirs_file = job
    t0 = time.time()
    F = np.load(HERE / FEAT)
    m = joblib.load(rank_file)
    rank = m["rank"]
    dirs = m["dirs"] if dirs_file is None else joblib.load(dirs_file)
    if isinstance(dirs, dict):
        dirs = dirs.get("dirs", dirs)
    starts = list(itertools.product(range(2, 9), repeat=3))
    out = []
    for i, s in enumerate(starts):
        out.append((s,) + episode(F, s, rank, dirs))
        if (i + 1) % 49 == 0:
            el = time.time() - t0
            print(f"[{name}] {i + 1}/343 starts, {el:.0f}s elapsed, about {el / (i + 1) * (343 - i - 1):.0f}s left", flush=True)
    return name, out


def report(name, out):
    s = np.array([o[0] for o in out]); e = np.array([o[1] for o in out]); n = np.array([o[2] for o in out])
    looks = np.array([o[3] for o in out]); went = np.array([o[4] for o in out]); left = np.array([o[5] for o in out])
    e = np.clip(e, 0, 10)
    d0 = np.abs(s - OPT).max(1); d1 = np.where(left, 99, np.abs(e - OPT).max(1))
    print(f"\n=== {name}: finish only, edges offered, all 343 starts ===")
    print(f"   BENCHMARK RULE exact {np.mean(d1 == 0):.1%};  STRICT RULE (never accept an outside move) exact {np.mean((d1 == 0) & ~went):.1%}")
    print(f"   looked outside at least once {np.mean(looks > 0):.1%} of starts (mean {looks.mean():.2f} outside images per start);  "
          f"accepted an outside move {np.mean(went):.1%} ({int(went.sum())} starts);  left the area {np.mean(left):.1%};  final stop outside the grid {np.mean([not real(p) for p in e]):.1%}")
    print(f"   stops exactly on the optimum {np.mean(d1 == 0):.1%};  within one grid point {np.mean(d1 <= 1):.1%};  "
          f"mean images {n.mean():.1f} (max {n.max()});  ends further out than it started {np.mean(d1 > d0):.1%}")
    for k in range(4):
        m = d0 == k
        print(f"   starts {k} grid points out ({m.sum():3d}): exact {np.mean(d1[m] == 0):6.1%}   within one {np.mean(d1[m] <= 1):6.1%}   "
              f"images {n[m].mean():5.1f}   moved at all {np.mean((e[m] != s[m]).any(1)):6.1%}")
    for a, kn in enumerate(("focus", "stig x", "stig y")):
        print(f"   {kn:7s} mean |error| before {np.abs(NM[s[:, a]]).mean():5.0f} nm, after {np.abs(NM[e[:, a]]).mean():5.0f} nm;  "
              f"exactly right on this knob {np.mean(e[:, a] == 3):.1%}")
    stops, cnt = np.unique(e, axis=0, return_counts=True)
    top = np.argsort(-cnt)[:6]
    print("   most common stopping points (nm: focus, stig x, stig y -> starts): " +
          "; ".join(f"({NM[stops[i][0]]}, {NM[stops[i][1]]}, {NM[stops[i][2]]}) {cnt[i]}" for i in top))
    return np.mean(d1 == 0)


if __name__ == "__main__":
    t0 = time.time()
    F = np.load(HERE / FEAT)
    lv = F[..., LV]
    best = np.unravel_index(lv.argmax(), lv.shape)
    peaks = 0
    for p in itertools.product(range(F.shape[0]), repeat=3):
        nb = [tuple(np.array(p) + d) for d in DIRS]
        if all(lv[p] > lv[q] for q in nb if all(0 <= c <= F.shape[0] - 1 for c in q)):
            peaks += 1
    print(f"features: {FEAT}")
    print(f"sharpness (feature 133): highest at ({NM[best[0]]}, {NM[best[1]]}, {NM[best[2]]}) nm; "
          f"{peaks} positions are sharper than all their grid neighbours (1 = a single clean peak)", flush=True)

    jobs = []
    final = ROOT / "night2" / "out" / "j2" / "final_model" / "v4_all40.joblib"
    if final.exists():
        jobs.append(("all-40 model", final, None))
    for f in sorted((ROOT / "v3_clean" / "cache").glob("models_*.joblib")):
        d = ROOT / "finish" / "cache" / f.name.replace("models_", "dir_all_")
        if d.exists():
            jobs.append((f"fold model {f.stem[-10:]}", f, d))
    print(f"{len(jobs)} model(s), 343 starts each, one process per model; rough estimate 1 to 4 min in all", flush=True)
    with Pool(len(jobs)) as pool:
        res = dict(pool.imap_unordered(run_model, jobs))
    ex = [report(j[0], res[j[0]]) for j in jobs]
    print(f"\nexact success across models: {np.array2string(np.array(ex) * 100, precision=1)} %;  done in {time.time() - t0:.0f}s")
