"""J31: probe-jump's jump as the starting belief of koandgo's Bayesian search (replay, subset of starts).

    python -u j31_bayes_finish.py --check          # coordinate check + timing of one episode
    python -u j31_bayes_finish.py                  # 16 starts per volume (640), all arms

Needs the koandgo/bayes-search branch checked out next to this repo (../../bayes-search-ref/bayes_search).

Arms (each run without early stopping to 48 images; stops at 80/90/95% sure are read off the trace, as they do):
  plain|M   their search as published, sharpness measure M
  jump|M    start image + six cross2 probes (7 images), prior centred on our jump's estimate, then their search
M = lmin (not brightness-corrected) or lmin_over_mean2 (brightness divided out). Arm name = arm|M|prior|level.
Jump = out/s1/cv5__cross2__diffonly.npz (held out by the official 5 folds, as is their map library).
"""
import sys, time, csv, argparse
from pathlib import Path
from itertools import permutations, product
from multiprocessing import Pool
import numpy as np

HERE = Path(__file__).resolve().parent
BS = HERE.parent.parent / "bayes-search-ref" / "bayes_search"
sys.path[:0] = [str(HERE), str(BS)]
import search as S          # theirs
import nlib as L            # ours
from nlib import env

OUT = L.OUT / "j31_bayes_finish"
PROBES = [np.asarray(p, int) for p in L.PATTERNS["cross2"]]
PRIORS = {"tight": (1.0, 1.5), "wide": (2.0, 1.5)}     # (flat within this many steps of the jump, then exp(-tail) per step)
TAUS = (0.8, 0.9, 0.95)
_U = None


def jump(v):
    global _U
    if _U is None:
        _U = L.s1_load("cv5", "cross2", "diffonly")
    return _U[v]


def episode(job):
    """One search, never stopping early. Returns (job, trace rows [n, right, imaged, p1], end) ; end: 0 ran to 48, 2 left area."""
    v, i, arm, measure, prior, level = job
    half = S.grid(v) // 2
    start = tuple(int(a) + half for a in env.table(v).starts()[i])
    p = {**S.DEFAULTS, "measure": measure, "images": 48, "stop": 2.0}
    # Their level prior expects log scores near 0 (true for lmin, not for lmin_over_mean2, where the search then leaves the area).
    # "flat": no assumption about the level.  "centred": subtract the training samples' mean log score at their best setting.
    shift = 0.0
    if level == "flat":
        p["bias"] = 1e3
    elif level == "centred":
        shift = float(np.mean([np.log(S.scores(t, measure)[(S.grid(t) // 2 + S.MARGIN,) * 3] + 1e-12) for t in S.training_samples(v)]))
    ep, belief, seen, trace = S.Episode(v, start, 50, measure), S.Belief(S.training_samples(v), p), [], []
    best = tuple(half - a for a in start)                       # the optimum, as an offset from the start

    def look(x):
        x = tuple(int(a) for a in x)
        belief.see(x, ep.image(x) - shift); seen.append(x)

    try:
        look((0, 0, 0))
        u = jump(v)[i] if arm == "jump" else None
        if u is not None and not np.isnan(u).any():
            for d in PROBES:
                look(d)
            soft, tail = PRIORS[prior]
            est, ax = np.clip(-np.rint(u), -S.REACH, S.REACH), np.arange(-S.REACH, S.REACH + 1)
            f = [-tail * np.maximum(np.abs(ax - e) - soft, 0) for e in est]
            pr = (f[0][:, None, None] + f[1][None, :, None] + f[2][None, None, :]).astype(np.float32).ravel()
            belief.prior = np.tile(pr, len(belief.prior) // len(pr))
        while True:                                             # their search loop, verbatim apart from the trace
            pc = belief.posterior()
            order = np.argsort(pc, axis=None)[::-1][:60]
            likely = np.stack(np.unravel_index(order, pc.shape), 1) - S.REACH
            p1, answer, done = float(pc.reshape(-1)[order[0]]), tuple(int(a) for a in likely[0]), set(seen)
            trace.append((len(seen), int(answer == best), int(answer in done), p1))
            if len(seen) >= p["images"]:
                return job, np.array(trace), 0
            if p1 >= p["switch"] and answer not in done:
                look(answer); continue
            near = {tuple(int(a) for a in c + d) for c in likely[:12] for d in S.STEPS}
            near = np.array([c for c in sorted(near) if c not in done and np.abs(c).max() <= S.REACH])
            risk = belief.risk(near)
            near = near[risk <= max(p["risk"], risk.min())]
            look(near[int(np.argmax(belief.disagreement(near)))])
    except S.LeftArea:
        return job, np.array(trace).reshape(-1, 4), 2


def read_off(trace, end, tau, cap):
    """(success, images) had the search stopped at the first image where its favourite was imaged and >= tau sure."""
    last = cap - 1 if cap < 50 else 48                          # they answer after 24 (or 48) images at the latest
    for n, right, imaged, p1 in trace:
        if n > last:
            break
        if imaged and p1 >= tau:
            return bool(right), int(n)
        if n == last:
            return bool(right), int(n)
    return False, int(trace[-1][0]) + 1 if len(trace) else 1    # left the area before stopping


def check():
    """Do their grid indices and our offsets describe the same frames? Compare their lmin with our features, all axis orders/flips."""
    v = "vol_20"; tab = env.table(v); T = np.log(S.scores(v, "lmin") + 1e-12)
    ours = np.full(T.shape + (tab.F.shape[1],), np.nan, np.float32)
    ours[tuple((tab.off + tab.ext).T)] = tab.F
    flat = ours.reshape(-1, ours.shape[-1]); t = T.ravel()
    c = np.array([abs(np.corrcoef(t, flat[:, j])[0, 1]) if np.nanstd(flat[:, j]) > 0 else 0 for j in range(flat.shape[1])])
    j = int(np.nanargmax(c))
    print(f"[check] {v}: our feature {j} correlates {c[j]:.4f} with their lmin in the assumed alignment", flush=True)
    alt = []
    for perm in permutations(range(3)):
        for fl in product((1, -1), repeat=3):
            if perm == (0, 1, 2) and fl == (1, 1, 1):
                continue
            A = np.transpose(ours[..., j], perm)[::fl[0], ::fl[1], ::fl[2]]
            alt.append((abs(np.corrcoef(t, A.ravel())[0, 1]), perm, fl))
    print(f"[check] best other axis order/flip: {max(alt)[0]:.4f} {max(alt)[1:]}  (must be clearly lower)", flush=True)
    for arm, m in (("plain", "lmin_over_mean2"), ("jump", "lmin_over_mean2")):
        t0 = time.time(); _, tr, end = episode((v, 0, arm, m, "tight", "flat"))
        print(f"[check] one {arm} episode: {time.time() - t0:.1f} s, {len(tr)} images, end {end}, "
              f"stop80 -> {read_off(tr, end, .8, 50)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true"); ap.add_argument("--per", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--arms", nargs="+", default=["jump|lmin_over_mean2|tight|flat", "jump|lmin_over_mean2|tight|centred",
                                                  "jump|lmin_over_mean2|wide|flat", "plain|lmin_over_mean2|-|flat",
                                                  "jump|lmin|tight|as"])
    a = ap.parse_args()
    if a.check:
        return check()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    pick = {v: np.sort(rng.choice(len(env.table(v).starts()), a.per, replace=False)) for v in env.ALL_VOLS}
    jobs = [(v, int(i), *arm.split("|")) for arm in a.arms for v in env.ALL_VOLS for i in pick[v]]
    print(f"[j31] {len(jobs)} episodes ({len(a.arms)} arms x {40 * a.per} starts) on {a.workers} workers", flush=True)
    res, t0 = {}, time.time()
    with Pool(a.workers) as pool:
        for k, (job, tr, end) in enumerate(pool.imap_unordered(episode, jobs, chunksize=2), 1):
            res[job] = (tr, end)
            if k % 40 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"[j31] {k}/{len(jobs)} episodes, {el / 60:.1f} min elapsed, about {el / k * (len(jobs) - k) / 60:.1f} min left", flush=True)
    np.savez_compressed(OUT / "traces.npz", **{"|".join(map(str, j)): np.c_[tr, np.full(len(tr), e)] for j, (tr, e) in res.items()})

    # reference rows on the same starts: ours from j22_final, theirs (uncorrected lmin) from their per-start table
    R = np.load(L.OUT / "j22_final" / "R.npz")
    theirs = {(r["volume_id"], int(r["start_z"]), int(r["start_x"]), int(r["start_y"])): r
              for r in csv.DictReader(open(BS / "results" / "per_start.csv"))}
    num = np.array([int(v[4:]) for v in env.ALL_VOLS])
    G = {"all": num > 0, "1-13": num <= 13, "14-40": num >= 14, "no 14,16,17": ~np.isin(num, (14, 16, 17))}
    rows = []

    def add(name, cap, f):                                      # f(v, i) -> (success, images)
        t = np.array([np.mean([f(v, int(i)) for i in pick[v]], 0) for v in env.ALL_VOLS], float)
        rows.append((cap, name, t))

    def idx(v, i):
        return (v, *(int(x) + S.grid(v) // 2 for x in env.table(v).starts()[i]))
    for cap in (50, 25):
        add("probe-jump, no stencil", cap, lambda v, i: ((r := R[f"cross2|b|cv5|{cap}__{v}"][i])[0] == 0, r[1]))
        add("probe-jump + stencil", cap, lambda v, i: ((r := R[f"cross2|d|cv5|{cap}__{v}"][i])[0] == 0, r[1]))
        for s in ("80", "90"):
            add(f"their search, lmin, stop {s} (published)", cap,
                lambda v, i: (int((r := theirs[idx(v, i)])[f"search{s}_cap{cap}_ok"]), int(r[f"search{s}_cap{cap}_images"])))
        for arm in a.arms:
            for tau in TAUS:
                add(f"{arm}, stop {int(100 * tau)}", cap, lambda v, i: read_off(*res[(v, i, *arm.split('|'))], tau, cap))
    lines = []
    for cap in (50, 25):
        lines.append(f"\nLimit {cap} images. Exact success % / mean images, per sample ({a.per} starts each). Last column: per start.")
        lines.append(f"{'':48s}" + "".join(f"{g:>14s}" for g in G) + f"{'per start':>12s}")
        for c, name, t in rows:
            if c == cap:
                lines.append(f"{name:48s}" + "".join(f"{100 * t[m, 0].mean():8.1f}/{t[m, 1].mean():5.1f}" for m in G.values())
                             + f"{100 * t[:, 0].mean():12.1f}")
    lines.append("\nPer sample, limit 50, where any row is under 95%: " + " | ".join(n for c, n, _ in rows if c == 50))
    for k, v in enumerate(env.ALL_VOLS):
        x = [100 * t[k, 0] for c, _, t in rows if c == 50]
        if min(x) < 95:
            lines.append(v + "".join(f"{y:6.0f}" for y in x))
    text = "\n".join(lines)
    (OUT / "section.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
