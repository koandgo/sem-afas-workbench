"""Where is the optimum relative to the jump landing, and what do the first checks say about the others?

    python finish/fc01_patterns.py            (from the repo root; all 5 folds, every start; about 1-2 min with cached models)

Writes finish/dump/<vol>.npz for later scripts:  s (starts), u (jump prediction), P (ranker probability for every table
row x 6 directions), and replays the v3_clean finish from lookups to confirm it reproduces 85.2% / 17.9.
Direction index d = 2*axis + (0 for +1, 1 for -1), axis 0 = focus, 1 = stig x, 2 = stig y.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "v3_clean"))
import env
import ctrl as C

DUMP = HERE / "dump"
DIRS = np.array([sg * np.eye(3, dtype=int)[ax] for ax in range(3) for sg in (1, -1)])
LV = 133


def build(vid, models):
    """Jump prediction for every start, ranker probability for every (row, direction)."""
    t = env.table(vid)
    s = t.starts()
    f0 = t.F[t.rows(s)]
    X = np.hstack([t.F[t.rows(s + p)][:, C.DIFF] - f0[:, C.DIFF] for p in C.CROSS]).astype(np.float32)
    u = np.stack([m.predict(X) for m in models["jump"]], 1)
    P = np.full((len(t.off), 6), np.nan, np.float32)
    for d in range(6):
        rb = t.rows(t.off + DIRS[d])
        ok = rb >= 0
        P[ok, d] = models["rank"].predict_proba(C.rank_x(t.F[ok], t.F[rb[ok]], np.tile(DIRS[d], (int(ok.sum()), 1))))[:, 1]
    return s, u, P


def replay_v3(t, s, u, P, max_steps=50):
    """The v3_clean episode from lookups. Returns outcome (1 = success), images, landing (absolute), checks made."""
    lv = t.F[:, LV]
    out = np.zeros(len(s), int); steps = np.zeros(len(s), int); land = np.zeros((len(s), 3), int)
    for i in range(len(s)):
        st = s[i]
        seen = {tuple(st)} | {tuple(st + p) for p in C.CROSS}
        n = 7
        b = tuple(st - np.rint(u[i]).astype(int))
        land[i] = b
        if b not in seen:
            n += 1; seen.add(b)
        if not t.in_area([b])[0]:
            steps[i] = n; continue
        here = b
        hint = (-u[i]) - (np.array(b) - st)
        rejected = set()
        dead = False
        while True:
            order = np.argsort(-np.abs(hint))
            pref = [(ax, 1 if hint[ax] >= 0 else -1) for ax in order]
            todo = [(ax, sg, tuple(np.array(b) + sg * np.eye(3, dtype=int)[ax])) for ax, sg in pref + [(a, -g) for a, g in pref]]
            todo = [q for q in todo if q[2] not in rejected]
            if max_steps - n <= 1 or not todo:
                break
            ax, sg, p = todo[0]
            if p not in seen:
                n += 1; seen.add(p); here = p
                if not t.in_area([p])[0]:
                    dead = True; break
            rb, rp = t.rows([b])[0], t.rows([p])[0]
            if lv[rp] > lv[rb] and P[rb, 2 * ax + (0 if sg > 0 else 1)] > C.PTHR:
                rejected.add(b); hint = hint - (np.array(p) - np.array(b)); b = p
            else:
                rejected.add(p)
        if not dead:
            if here != b:
                n += 1
            out[i] = int(b == (0, 0, 0))
        steps[i] = n
    return out, steps, land


def main():
    DUMP.mkdir(exist_ok=True)
    t0 = time.time()
    R = []
    nv = 0
    for f in range(5):
        models = C.fit_models(list(env.FOLDS[f]["train"]))
        for vid in env.FOLDS[f]["val"]:
            t = env.table(vid)
            s, u, P = build(vid, models)
            np.savez(DUMP / f"{vid}.npz", s=s, u=u, P=P, fold=f)
            ok, st, land = replay_v3(t, s, u, P)
            R.append(dict(vid=vid, s=s, u=u, P=P, ok=ok, steps=st, land=land))
            nv += 1
            el = time.time() - t0
            print(f"  {vid}: exact {100 * ok.mean():5.1f}%  images {st.mean():5.2f}  jump exact {100 * (np.abs(land).sum(1) == 0).mean():5.1f}%  "
                  f"n={len(s)}   [{nv}/40 volumes, {el:.0f}s elapsed, ~{el / nv * (40 - nv):.0f}s left]", flush=True)
    ok = np.concatenate([r["ok"] for r in R]); st = np.concatenate([r["steps"] for r in R])
    L = np.concatenate([r["land"] for r in R]); u = np.concatenate([r["u"] for r in R]); s = np.concatenate([r["s"] for r in R])
    print(f"\nREPLAY of v3_clean: exact {100 * ok.mean():.1f}%  images {st.mean():.2f}  n={len(ok)}   (README: 85.2% / 17.9)")

    # ---- 1. where the optimum is relative to the landing.  e = optimum - landing = -L
    e = -L
    print("\n1. OPTIMUM RELATIVE TO THE LANDING (steps; 0 = jump was exact on that knob)")
    for ax, nm in enumerate(["focus", "stig x", "stig y"]):
        h = [(e[:, ax] == k).mean() for k in (-2, -1, 0, 1, 2)]
        print(f"   {nm:7s}: " + "  ".join(f"{k:+d}: {100 * v:4.1f}%" for k, v in zip((-2, -1, 0, 1, 2), h)) + f"   |e|>2: {100 * (np.abs(e[:, ax]) > 2).mean():.1f}%")
    noff = (e != 0).sum(1)
    print("   knobs wrong:  " + "  ".join(f"{k}: {100 * (noff == k).mean():.1f}%" for k in range(4)))
    cheb, l1 = np.abs(e).max(1), np.abs(e).sum(1)
    print("   distance (sum of steps): " + "  ".join(f"{k}: {100 * (l1 == k).mean():.1f}%" for k in range(5)) + f"  5+: {100 * (l1 >= 5).mean():.1f}%")
    print(f"   within one step on every knob: {100 * (cheb <= 1).mean():.1f}%")
    w = e != 0
    print("   wrong together (if independent, joint = product):")
    for a, b_ in ((0, 1), (0, 2), (1, 2)):
        print(f"     knobs {a},{b_}: joint {100 * (w[:, a] & w[:, b_]).mean():.1f}%  product {100 * w[:, a].mean() * w[:, b_].mean():.1f}%   "
              f"P({b_} wrong | {a} wrong) {100 * w[w[:, a], b_].mean():.1f}%  P({b_} wrong | {a} right) {100 * w[~w[:, a], b_].mean():.1f}%")

    # ---- 2. does the jump's own output say which way it is wrong?
    b = L - s
    hint = (-u) - b                                   # fractional part the rounding threw away, in (-0.5, 0.5]
    print("\n2. THE ROUNDING REMAINDER (hint) AS A POINTER.  Of the landings wrong on a knob, how often is the optimum on the hint's side?")
    for ax, nm in enumerate(["focus", "stig x", "stig y"]):
        m = e[:, ax] != 0
        print(f"   {nm:7s}: {100 * (np.sign(e[m, ax]) == np.sign(hint[m, ax])).mean():.1f}% of {m.sum()}")
    print("   P(knob wrong) by size of the remainder |hint|:")
    edges = [0, .1, .2, .3, .4, .5001]
    for ax, nm in enumerate(["focus", "stig x", "stig y"]):
        a = np.abs(hint[:, ax])
        print(f"   {nm:7s}: " + "  ".join(f"[{lo:.1f},{hi:.1f}) {100 * (e[(a >= lo) & (a < hi), ax] != 0).mean():4.1f}%" for lo, hi in zip(edges[:-1], edges[1:])))
    print("   Undershoot or overshoot?  Of the landings wrong on a knob, the optimum lies further along the jump direction:")
    for ax, nm in enumerate(["focus", "stig x", "stig y"]):
        m = (e[:, ax] != 0) & (b[:, ax] != 0)
        print(f"   {nm:7s}: {100 * (np.sign(e[m, ax]) == np.sign(b[m, ax])).mean():.1f}% of {m.sum()}")
    print("   P(knob wrong) by jump length on that knob:")
    for ax, nm in enumerate(["focus", "stig x", "stig y"]):
        a = np.abs(b[:, ax])
        print(f"   {nm:7s}: " + "  ".join(f"{k}: {100 * (e[a == k, ax] != 0).mean():4.1f}% (n={int((a == k).sum())})" for k in range(0, int(a.max()) + 1) if (a == k).sum() > 200))

    # ---- 3. what the two focus checks at the landing say about the stigmators
    print("\n3. TRANSFER: after imaging focus+1 and focus-1 at the landing, what do we know about the stigmators?")
    rows = []
    for r in R:
        t = env.table(r["vid"]); lv = t.F[:, LV]
        rl = t.rows(r["land"])
        inside = rl >= 0
        d = np.full((len(rl), 6), np.nan)
        for k in range(6):
            rn = t.rows(r["land"] + DIRS[k])
            m = inside & (rn >= 0)
            d[m, k] = lv[rn[m]] - lv[rl[m]]
        rows.append(d)
    dl = np.vstack(rows)                              # sharpness change to each of the six neighbours of the landing
    good = ~np.isnan(dl).any(1)
    zdrop = -np.maximum(dl[:, 0], dl[:, 1])           # how much sharper the landing is than its better focus neighbour
    stig_wrong = (e[:, 1] != 0) | (e[:, 2] != 0)
    qs = np.quantile(zdrop[good], [0, .1, .25, .5, .75, .9, 1])
    print("   landing sharper than BOTH focus neighbours by (log units), split at its quantiles -> P(a stigmator is wrong), P(landing exact)")
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = good & (zdrop >= lo) & (zdrop <= hi)
        print(f"     [{lo:+.3f}, {hi:+.3f}]  n={m.sum():5d}  stig wrong {100 * stig_wrong[m].mean():5.1f}%   focus wrong {100 * (e[m, 0] != 0).mean():5.1f}%   exact {100 * (l1[m] == 0).mean():5.1f}%")
    print("   and the same using the stig-x pair to predict the others:")
    xdrop = -np.maximum(dl[:, 2], dl[:, 3])
    qs = np.quantile(xdrop[good], [0, .1, .25, .5, .75, .9, 1])
    oth = (e[:, 0] != 0) | (e[:, 2] != 0)
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = good & (xdrop >= lo) & (xdrop <= hi)
        print(f"     [{lo:+.3f}, {hi:+.3f}]  n={m.sum():5d}  focus or stig y wrong {100 * oth[m].mean():5.1f}%   stig x wrong {100 * (e[m, 1] != 0).mean():5.1f}%   exact {100 * (l1[m] == 0).mean():5.1f}%")

    # ---- 4. where the images go
    print("\n4. WHERE THE FINISH SPENDS IMAGES (8 are the probes and the jump)")
    for k in range(4):
        m = l1 == k if k < 3 else l1 >= 3
        print(f"   landing {k}{'+' if k == 3 else ' '} steps away: {100 * m.mean():5.1f}% of episodes   images {st[m].mean():5.2f}   success {100 * ok[m].mean():5.1f}%   least possible with perfect knowledge: {8 + (k if k < 3 else l1[m].mean()):.1f}")
    print(f"   floor if every check were skipped (pure oracle walk): {8 + l1.mean():.2f} images.   now: {st.mean():.2f}")
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
