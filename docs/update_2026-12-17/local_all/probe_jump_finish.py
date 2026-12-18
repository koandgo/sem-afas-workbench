"""Untrained finish for the probe-and-jump search, replayed exactly on the saved molab searches (every image they took is on file).

Hand over when the formula is `sure` enough, or after `by` images if it never is.  Then, from the sharpest image so far: image the one-step neighbours one at a time, move as soon as one is
sharper, stop when all six have been beaten.  Sharpness = our usual score (log lmin), brightness left in or divided out.  Nothing learned; refused settings cost an image; limit 25, going back counts."""
import json, sys, numpy as np
DEV = [2, 6, 10, 15, 19, 22, 26, 30, 34, 38]; D = "outputs/probe_jump/molab/probe_jump"; LIMIT = 25; AX = np.eye(3, dtype=int)


def sharp(sig):
    out = {}; s = np.load("outputs/probe_jump/spectra.npz")
    for v in range(1, 41):
        off = s["off"][s["vol"] == v].astype(int); b = np.load(f"outputs/baselines/bank/vol_{v:02d}.npz"); f = np.log(b["lmin2" if sig == "raw" else "lmin2_mean"][tuple((off + off.max(0) + 2).T)] + 1e-12); out[v] = {tuple(o): float(x) for o, x in zip(off.tolist(), f)}
    return out


def replay(q, S, sure=.5, by=12, finish=True):
    """-> (right?, images, distance from best)"""
    v, st = q["vol"], np.array(q["start"]); seen, bad, last, top = {}, set(), None, None; n = 0; add = lambda a, d: tuple(int(x) for x in np.add(a, d))
    for e in q["trail"]:
        n += 1; x = tuple(e[:3])
        if e[3]: seen[x] = S[v][add(st, x)]; last = x
        else: bad.add(x)
        if len(e) > 4:
            top, p = tuple(e[4][:3]), e[4][3]
            if top in seen and p >= sure and n + (top != last) <= LIMIT: break
            if finish and n >= by: break
    if not finish:
        a = top if top in seen and p >= sure else tuple(q["answer"]); return add(st, a) == (0, 0, 0), min(n + (a != last), LIMIT), max(map(abs, add(st, a)))
    b = max(seen, key=seen.get)
    if top in seen and p >= sure and seen[top] >= seen[b]: b = top
    ref = top
    while True:
        want = sorted(((ax, sg) for ax in range(3) for sg in (1, -1)), key=lambda t: (-(ref[t[0]] - b[t[0]]) * t[1], t[0])); moved = False
        for ax, sg in want:
            x = add(b, sg * AX[ax])
            if x in bad: continue
            if x not in seen:
                if n + 1 + 1 > LIMIT: moved = None; break                                        # keep one image for going back
                n += 1; y = S[v].get(add(st, x))
                if y is None: bad.add(x); continue
                seen[x] = y; last = x
            if seen[x] > seen[b]: b = x; moved = True; break
        if not moved: break
    return add(st, b) == (0, 0, 0), n + (b != last), max(map(abs, add(st, b)))


def per(rows, keep): v = np.array([r[0] for r in rows]); r = np.array([r[1:] for r in rows], float); return np.array([r[v == k].mean(0) for k in keep]) * (100, 1, 1)


if __name__ == "__main__":
    OTH = [v for v in range(1, 41) if v not in DEV]; Q = {s: [json.loads(x) for x in open(f"{D}/{s}_a.jsonl")] for s in ("corrected", "raw")}; SH = {s: sharp(s) for s in Q}
    f = lambda m: f"{m[:,0].mean():5.1f} ± {m[:,0].std(ddof=1):4.1f}% in {m[:,1].mean():4.1f} ± {m[:,1].std(ddof=1):3.1f}"
    for s in Q:
        rows = [(q["vol"], *replay(q, SH[s], finish=False)) for q in Q[s]]; print(s, "no finish (check against molab): design", f(per(rows, DEV)), "| all 40", f(per(rows, range(1, 41))))
        for sure in (.3, .5):
            for by in (3, 6, 8, 10, 12, 14, 16):
                rows = [(q["vol"], *replay(q, SH[s], sure, by)) for q in Q[s] if q["vol"] in DEV]; print(f"   {s} sure {sure:.0%} or {by:2d} images: design", f(per(rows, DEV)))
