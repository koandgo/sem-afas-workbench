"""v2_climb: cross + learned jump, then model-guided sharpness climb with memory.

Stage 1 (7 images): start + 6 probes at +/-2 on each axis -> HGB regressors predict the start's offset -> L = predicted optimum.
Stage 2: a 'z-triplet' (centre c, c+z, c-z; step 1) is acquired so that the LAST image is the centre itself
  (c+z, c-z, c), skipping any position already in memory.  A near-optimum regressor (trained on training-volume
  positions within Chebyshev 3 of the optimum) reads the triplet and predicts the centre's offset o.
    o rounds to 0, |o| small, and the centre has the best sharpness score of everything seen near it -> STOP.
    o rounds to 0 but not confident -> check the unvisited x/y neighbours by sharpness score (full 6-neighbour check).
    o != 0 -> new centre = c - round(o), repeat (memory makes the next triplet cost 1-3 images).
  Cycles / disagreement fall back to a pure sharpness climb with memory that stops only when the best position seen
  has all 6 neighbours visited and worse.
Allowed inputs only: image features, episode-relative positions, step count, context (mag, DAC).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *

N6 = [EZ, -EZ, EX, -EX, EY, -EY]
DEFAULT = dict(conf=0.35, stop="model", score="lnv", near=3, max_centres=6, reserve=9, cycle="model", mode="model")


F0 = np.r_[0:20, 116:137]                      # centre image: radial spectrum, ellipse harmonics, scalars (no polar block)


def x_tri(fc, fp, fm, ctx):
    return np.hstack([fc[:, F0], fp[:, DIFF] - fc[:, DIFF], fm[:, DIFF] - fc[:, DIFF], ctx])


def m2_data(vols, R=3):
    Xs, Ys = [], []
    for v in vols:
        t = env.table(v)
        c = t.off[np.abs(t.off).max(1) <= R]
        Xs.append(x_tri(t.F[t.rows(c)], t.F[t.rows(c + EZ)], t.F[t.rows(c - EZ)], np.tile(t.context(), (len(c), 1))))
        Ys.append(c.astype(float))
    return np.vstack(Xs), np.vstack(Ys)


def m2_model(vols):
    def fn():
        t0 = time.time()
        X, Y = m2_data(vols)
        ms = []
        for a in range(3):
            ms.append(hgb(120, 0.12, early_stopping=False).fit(X, Y[:, a]))
            print(f"  m2 [{len(vols)} vols, {X.shape}] axis {a} done {time.time() - t0:.0f}s", flush=True)
        return ms
    return cached("m2b", vols, fn)


def score_model(vols):
    def fn():
        X = np.vstack([np.hstack([env.table(v).F, np.tile(env.table(v).context(), (len(env.table(v).F), 1))]) for v in vols])
        off = np.vstack([env.table(v).off for v in vols]).astype(float)
        near = np.abs(off).max(1) <= 4
        return hgb(150).fit(X[near], -np.sqrt((off[near] ** 2).sum(1)))
    return cached("score", vols, fn)


class Bundle:
    def __init__(self, train_vols, need_score=False):
        self.s1 = s1_model(train_vols)
        self.m2 = m2_model(train_vols)
        self.sm = score_model(train_vols) if need_score else None


def run(ep, B, P, trace=None):
    ctx = ep.context()[None].astype(np.float32)
    mem, sc = {}, {}

    def score(f):
        if P["score"] == "lnv":
            return float(f[LNV])
        s = float(B.sm.predict(np.hstack([f[None], ctx]))[0])
        return s + 3 * float(f[LNV]) if P["score"] == "learned+lnv" else s

    def note(p, f):
        mem[p] = f; sc[p] = score(f)

    def goto(p):
        p = tuple(int(c) for c in p)
        if tuple(ep.pos) != p:
            note(p, ep.move_to(*p))
        return mem[p]

    def see(p):
        p = tuple(int(c) for c in p)
        if p not in mem:
            note(p, ep.move_to(*p))
        return mem[p]

    def finish(p):
        goto(p); ep.stop(); raise env.Done

    def best_near(c, r):
        c = np.array(c)
        cand = [p for p in mem if np.abs(np.array(p) - c).max() <= r]
        return max(cand, key=lambda p: sc[p])

    def climb():
        """Pure sharpness climb with memory: stop when the best position seen has all 6 neighbours visited and worse."""
        while True:
            b = max(mem, key=lambda p: sc[p]) if P["near"] is None else best_near(home, P["near"])
            todo = [tuple(np.array(b) + d) for d in N6 if tuple(np.array(b) + d) not in mem]
            if not todo or ep.steps_remaining <= len(todo) + 1:
                finish(b)
            for q in todo:
                see(q)
                if sc[q] > sc[b]:
                    break

    note((0, 0, 0), ep.feat)
    f0 = mem[(0, 0, 0)]
    others = [see(p) for p in CROSS]
    u = pred3(B.s1, x_set(f0[None], [o[None] for o in others], ctx))[0]
    c = tuple(int(v) for v in -np.rint(u))
    home = c
    centres, zero = [], set()
    if P["mode"] == "climb_only":
        see(c)
        climb()
    while True:
        if c in zero and P["cycle"] == "model":
            finish(c)                        # the triplet model already called this centre the optimum and sent us back
        if c in centres or len(centres) >= P["max_centres"] or ep.steps_remaining <= P["reserve"]:
            home = c
            climb()
        centres.append(c)
        ca = np.array(c)
        fp, fm = see(ca + EZ), see(ca - EZ)
        fc = goto(c)
        o = pred3(B.m2, x_tri(fc[None], fp[None], fm[None], ctx))[0]
        r = np.clip(np.rint(o), -2, 2).astype(int)
        if trace is not None:
            trace.append((c, o.copy(), ep.steps))
        if r.any():
            c = tuple(int(v) for v in ca - r)
            continue
        zero.add(c)
        b = best_near(c, 1)
        if P["stop"] == "model" and np.abs(o).max() < P["conf"] and b == c:
            finish(c)
        # full 6-neighbour check by sharpness score
        for d in N6[2:]:
            see(ca + d)
        b = best_near(c, 1)
        if b == c:
            finish(c)
        c = b


def make_controller(train_vols, **params):
    P = {**DEFAULT, **params}
    B = Bundle(list(train_vols), need_score=P["score"] != "lnv")

    def ctrl(ep):
        try:
            run(ep, B, P)
        except env.Done:
            pass
        if not getattr(ep, "done", False):
            ep.stop()
    return ctrl


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    t0 = time.time()
    s = env.evaluate(make_controller, folds=(0,), max_starts=None if n <= 0 else n)
    print({k: v for k, v in s.items() if k != "per_volume"}, f"{time.time() - t0:.0f}s")
    for v, r in s["per_volume"].items():
        print(v, f"{100 * r['exact_success']:.0f}%", f"{r['mean_steps']:.2f}")
