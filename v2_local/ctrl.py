"""v2_local: 6-probe cross + learned jump (8 images), then a local model finish that reuses every image.

    make_controller(train_vols) -> callable(ep)
"""
import os, sys, json
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 2))
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import env
import stage1 as s1
import stage2 as s2

CAP = 20            # hard cap on images per episode
THR = 0.9           # default P(at optimum) needed to stop; overridden by cache/thr_<key>.json (calibrated on training volumes)


def policy(m1, m2, thr, cap=CAP, log=None):
    def ctrl(ep):
        ctx = ep.context()[None].astype(np.float32)
        fS = np.asarray(ep.feat)[None]
        fpr = [np.asarray(ep.move_to(*p))[None] for p in s1.PROBES]
        u = s1.pred(m1, s1.x1(fS, fpr, ctx))[0]
        target = -np.rint(u).astype(int)
        hist = []                                   # stage-2 images: (pos, feat)
        k = 0
        while True:
            f = np.asarray(ep.move_to(*target))[None]
            pos = target.copy()
            hs = [(hist[-j][1], (hist[-j][0] - pos)[None].astype(np.float32)) if j <= len(hist) else (None, None) for j in range(1, s2.H + 1)]
            x = s2.rows(f, fS, (-pos)[None].astype(np.float32), fpr, hs, ctx, min(k, s2.TRAJ - 1))
            r, p = s2.predict(m2, x)
            step = np.rint(r[0]).astype(int)
            hist.append((pos, f)); k += 1
            if log is not None: log.append((ep.steps, tuple(pos), tuple(step), float(p[0])))
            if not step.any() and p[0] >= thr:
                break
            if ep.steps >= cap:
                break
            if step.any():
                target = pos - step
            else:                                   # looks right but not sure: look from one focus step away
                seen = {tuple(h[0]) for h in hist}
                up = (pos[0] + 1, pos[1], pos[2])
                target = pos + np.array([1 if up not in seen else -1, 0, 0])
        ep.stop()
    return ctrl


LV = 133            # log normalised variance (sharpness)
E = np.eye(3, dtype=int)


def policy_climb(m1, m2, cap=30, use_model=True):
    """Cross + jump, then a sharpness-verified climb: stop only when the base is sharper than all 6 of its neighbours.
    Every image of the episode (start cross included) is reused as a sharpness sample; the learned local model only
    decides which neighbour to look at first."""
    def ctrl(ep):
        ctx = ep.context()[None].astype(np.float32)
        fS = np.asarray(ep.feat)[None]
        seen = {(0, 0, 0): float(fS[0, LV])}
        fpr = []
        for p in s1.PROBES:
            f = np.asarray(ep.move_to(*p))[None]; fpr.append(f); seen[tuple(int(q) for q in p)] = float(f[0, LV])
        u = s1.pred(m1, s1.x1(fS, fpr, ctx))[0]
        base = tuple(int(q) for q in -np.rint(u).astype(int))
        hist = []

        def look(p):
            f = np.asarray(ep.move_to(*p))[None]
            seen[p] = float(f[0, LV]); hist.append((np.array(p), f))
            return f

        f = look(base)
        while True:
            # order the 6 neighbours: learned guess of where the optimum lies first
            if use_model:
                pos = np.array(base)
                hs = [(hist[-j][1], (hist[-j][0] - pos)[None].astype(np.float32)) if j <= len(hist) and j >= 2 else (None, None) for j in range(2, s2.H + 2)]
                r = s2.predict(m2, s2.rows(f, fS, (-pos)[None].astype(np.float32), fpr, hs, ctx, min(len(hist) - 1, s2.TRAJ - 1)))[0][0]
            else:
                r = np.zeros(3)
            cand = sorted([(-(-np.sign(r[a]) * sg) * abs(r[a]) - (0.01 if a == 0 else 0), a, sg) for a in range(3) for sg in (1, -1)])
            moved = False
            for _, a, sg in cand:
                p = tuple(int(q) for q in np.array(base) + sg * E[a])
                if p not in seen:
                    if ep.steps >= cap - 1:
                        break
                    fp = look(p)
                else:
                    fp = None
                if seen[p] > seen[base]:
                    if fp is None:
                        if ep.steps >= cap - 1:
                            break
                        fp = look(p)
                    base, f, moved = p, fp, True
                    break
            if not moved:
                break
        if tuple(ep.pos) != base:
            ep.move_to(*base)
        ep.stop()
    return ctrl


def make_controller(train_vols, thr=None, verbose=True):
    train_vols = sorted(train_vols)
    d1 = s1.get(train_vols, verbose)
    m2 = s2.get(train_vols, d1["oof"], "full", verbose)
    return policy_climb(d1["full"], m2, use_model=os.environ.get("V2_ORDER", "model") == "model")


if __name__ == "__main__":
    ms = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    ms = None if ms <= 0 else ms
    for thr in ([float(a) for a in sys.argv[2:]] or [None]):
        print("thr", thr, flush=True)
        s = env.evaluate(lambda tv: make_controller(tv, thr), folds=(0,), max_starts=ms)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k != "per_volume"})
        print("  ".join(f"{v[-2:]}:{100 * r['exact_success']:.0f}%/{r['mean_steps']:.1f}" for v, r in s["per_volume"].items()), flush=True)
