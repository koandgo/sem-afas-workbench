"""v2_stencil controller (default mode "lvp").

Stage 1 (8 images): start + 6-probe cross (step 2) -> learned jump (HistGradientBoosting) to the predicted optimum.
Stage 2: verified local search around B (initially the landing).  B's +/-1 neighbours are imaged one at a time (order
guided by the stage-1 rounding residual).  A neighbour replaces B only if it is BOTH sharper (log normalised variance,
feature 133) AND the learned pair classifier (pair.py: image at B, neighbour-minus-B differences, step sign, context)
gives P(step went toward the optimum) > PTHR.  Stop only when all 6 neighbours of B (the full +/-1 stencil) have been
imaged and rejected; then return to B (1 image) and stop.
Other modes: "lv" = sharpness only over all visited images, "pair" = classifier only (both worse in inner CV).

    python run.py v2_stencil                       (from the repo root; see README)
    python v2_stencil/final.py                     (fold 0, all starts, failure analysis)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import CROSS, LV, env, pred3, stage1, x1

E = np.eye(3, dtype=int)
PTHR = 0.2          # chosen by inner cross-validation on training volumes (combo.py)


def climb(ep, vis, hint=None):
    """vis: dict rel pos -> sharpness of every image so far.  hint: (3,) guess of (optimum - current), any scale."""
    hint = np.zeros(3) if hint is None else np.asarray(hint, float)
    while True:
        b = max(vis, key=vis.get)
        ba = np.array(b)
        # candidate neighbours, most promising first: along the hinted direction, larger |hint| first
        cands = []
        for ax in np.argsort(-np.abs(hint - 0)):
            sg = 1 if hint[ax] >= 0 else -1
            cands += [(0, tuple(ba + sg * E[ax])), (1, tuple(ba - sg * E[ax]))]
        todo = [p for _, p in sorted(cands, key=lambda c: c[0]) if p not in vis]
        if not todo or ep.steps_remaining <= 1:
            if tuple(ep.pos) != b:
                ep.move_to(*b)
            ep.stop()
            return
        p = todo[0]
        f = ep.move_to(*p)
        vis[p] = float(f[LV])
        if vis[p] > vis[b]:
            hint = hint - (np.array(p) - ba)          # we moved one step along the hint


def climb_pair(ep, pm, imgs, b, hint, ctx, thr=0.5, need_sharper=False):
    """Learned version: B moves to an imaged +/-1 neighbour when the pair classifier says the step went toward the
    optimum on that axis.  Stop when all 6 neighbours of B have been imaged and rejected.  imgs: rel pos -> features."""
    from pair import xp
    hint = np.asarray(hint, float)
    rejected = set()
    while True:
        ba = np.array(b)
        cands = []
        for ax in np.argsort(-np.abs(hint)):
            sg = 1 if hint[ax] >= 0 else -1
            cands += [(0, ax, sg), (1, ax, -sg)]
        todo = [(ax, sg, tuple(ba + sg * E[ax])) for _, ax, sg in sorted(cands, key=lambda c: c[0])]
        todo = [q for q in todo if q[2] not in rejected]
        if not todo or ep.steps_remaining <= 1:
            if tuple(ep.pos) != b:
                ep.move_to(*b)
            ep.stop()
            return
        ax, sg, p = todo[0]
        if p not in imgs:
            imgs[p] = ep.move_to(*p)
        if need_sharper and not imgs[p][LV] > imgs[b][LV]:
            rejected.add(p)
        elif pm[ax].predict_proba(xp(imgs[b][None], imgs[p][None], [sg], ctx))[0, 1] > thr:
            rejected.add(b)
            hint = hint - (np.array(p) - ba)
            b = p
        else:
            rejected.add(p)


def make_controller(train_vols, mode="lvp", verbose=True):
    m1 = stage1(train_vols, verbose)["models"]
    if mode in ("pair", "lvp"):
        from pair import pair_models
        pm = pair_models(train_vols, verbose)

    def ctrl(ep):
        ctx = np.asarray(ep.context(), float)[None]
        imgs = {(0, 0, 0): ep.feat}
        for p in CROSS:
            imgs[tuple(p)] = ep.move_to(*p)
        u = pred3(m1, x1(imgs[(0, 0, 0)][None], [imgs[tuple(p)][None] for p in CROSS], ctx))[0]
        c = tuple(int(q) for q in -np.rint(u))
        if c not in imgs:
            imgs[c] = ep.move_to(*c)
        if mode == "pair":
            climb_pair(ep, pm, imgs, c, (-u) - np.array(c), ctx)
        elif mode == "lvp":
            climb_pair(ep, pm, imgs, c, (-u) - np.array(c), ctx, thr=PTHR, need_sharper=True)
        else:
            climb(ep, {k: float(v[LV]) for k, v in imgs.items()}, hint=(-u) - np.array(c))

    return ctrl


if __name__ == "__main__":
    ms = None if len(sys.argv) < 2 or sys.argv[1] == "all" else int(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else "lvp"
    s = env.evaluate(lambda tv: make_controller(tv, mode), folds=(0,), max_starts=ms)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k != "per_volume"})
    for v, r in s["per_volume"].items():
        print(v, f"{100 * r['exact_success']:.0f}%", f"{r['mean_steps']:.2f}", r["n"])
