"""J09 comparison-graph finish.  Instead of comparing each new neighbour only with the current best, keep a score for
EVERY image taken in the finish, built from all pairwise comparisons between images that are one step or one diagonal
apart (learned clean ranker from J06, optionally plus the sign of the sharpness difference).  The controller sits on
whichever position leads, images the leader's missing neighbours, and stops when the leader has all six."""
import numpy as np
import nlib as L
from nlib import env, E

JOB = "j09_graph"
REF = {"fin": "ring", "crit": "lv", "pair": "pp", "thr": 0.2, "need_sharper": True}
AX = {tuple(int(c) for c in sg * E[ax]): (ax, si) for ax in range(3) for si, sg in enumerate((1, -1))}
DG = {d: k for k, d in enumerate(L.DIAG2)}
CRITF = str(L.OUT / "j06_ranker" / "crit_{v}.npz")


def lg(p):
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return np.log(p / (1 - p))


def graph_finish(ep, b, hint, T, cfg):
    V, lv = ep.V, ep.V.crit["lv"]
    ppax, ppdg = T
    lam, dk, cap = cfg.get("lam", 0.0), cfg.get("diag_k", 0), cfg.get("clip", 4.0)
    vis, S = {b: ep.imgs[b]}, {b: 0.0}

    def pc(rq, d):
        if d in AX:
            return ppax[rq, AX[d][0], AX[d][1]]
        if d in DG:
            return ppdg[rq, DG[d]]
        return np.nan

    def add(p):
        r = ep.look(p)
        S[p] = 0.0
        for q, rq in vis.items():
            d = (p[0] - q[0], p[1] - q[1], p[2] - q[2])
            ls = []
            p1 = pc(rq, d)
            if not np.isnan(p1):
                ls.append(lg(p1))
            p2 = pc(r, (-d[0], -d[1], -d[2]))
            if not np.isnan(p2):
                ls.append(-lg(p2))
            if ls:
                e = float(np.clip(np.mean(ls), -cap, cap)) + lam * (1.0 if lv[r] > lv[rq] else -1.0)
                S[p] += e; S[q] -= e
        vis[p] = r

    hint = np.asarray(hint, float)
    diagdone = set()
    while True:
        lead = max(S, key=S.get)
        if S[lead] > S[b] + 1e-12:
            hint = hint - (np.array(lead) - np.array(b)); b = lead
        order = np.argsort(-np.abs(hint))
        cand = [(ax, 1 if hint[ax] >= 0 else -1) for ax in order] + [(ax, -1 if hint[ax] >= 0 else 1) for ax in order]
        todo = [tuple(int(c) for c in np.array(b) + sg * E[ax]) for ax, sg in cand]
        todo = [p for p in todo if p not in vis]
        if ep.left <= 1:
            break
        if todo:
            add(todo[0]); continue
        if dk and b not in diagdone:
            diagdone.add(b)
            dc = [tuple(int(c) for c in np.add(b, d)) for d in L.DIAG2]
            dc = [p for p in dc if p not in vis]
            dc.sort(key=lambda p: -sum(S.get(q, -9) for q in ((p[0], b[1], b[2]), (b[0], p[1], b[2]), (b[0], b[1], p[2])) if q != b))
            for p in dc[:dk]:
                if ep.left <= 1:
                    break
                add(p)
            continue
        break
    L._finalize(ep, b)


def task(t):
    v, cfgs = t
    tab = env.table(v)
    starts = tab.starts()
    z = np.load(CRITF.format(v=v))
    out = {}
    for name, sch, cfg in cfgs:
        T = (z["pp_rank"], z["pp_rankdiag"]) if sch == "cv5" else (z["pp_ranklso"], z["pp_ranklsodiag"])
        U = L.s1_load(sch, "cross2", "clean")[v]
        V = L.Vol(v)
        R = np.zeros((len(starts), 12), np.int16)
        for i, s in enumerate(starts):
            ep = L.Ep(V, s, cfg.get("budget", 50))
            land = (99, 99, 99)
            try:
                for p in L.PATTERNS["cross2"]:
                    ep.move(L.ep_start0(s, p))
                u = U[i]
                c = tuple(int(q) for q in (np.asarray(s) - np.rint(u)).astype(int))
                land = c
                ep.look(c)
                graph_finish(ep, c, (-u) - (np.array(c) - np.asarray(s)), T, cfg)
            except L.Done:
                pass
            ep.stop()
            R[i] = (L.OUTC[ep.outcome], ep.steps, *ep.abs, *land, -1, 0, int(ep.opt_imaged), 0)
        out[name] = R
    return v, out


def main():
    variants = []
    for lam in (0.0, 0.5, 1.0, 2.0, 4.0):
        for dk in (0, 1, 2):
            variants.append((f"Comparison graph, sharpness vote weight {lam}" + (f", then best {dk} diagonal(s)" if dk else ""), {"lam": lam, "diag_k": dk}))
    cfgs = [(f"g{i}|{sch}", sch, c) for i, (_, c) in enumerate(variants) for sch in ("cv5", "lso")]
    cfgs += [(f"g{i}|b25", "cv5", {**c, "budget": 25}) for i, (_, c) in enumerate(variants)]
    res = {}
    for v, d in L.pmap(task, [(v, cfgs) for v in env.ALL_VOLS], 12, "graph finish"):
        for k, R in d.items():
            res.setdefault(k, {})[v] = R
    ring = L.replay([("ref", "cv5", "cross2", "clean", "", "clean", REF, 50),
                     ("rk|cv5", "cv5", "cross2", "clean", "", "clean", {**REF, "pair": "pp_rank"}, 50),
                     ("rk|lso", "lso", "cross2", "clean", "", "clean", {**REF, "pair": "pp_ranklso"}, 50),
                     ("rk|b25", "cv5", "cross2", "clean", "", "clean", {**REF, "pair": "pp_rank"}, 25)], critf=CRITF, tag="ring comparison")
    S = {k: L.summ(v) for k, v in {**res, **ring}.items()}
    L.save_json(JOB, "summary.json", S)

    def row(lab, a, l, b):
        d = L.boot_diff({**res, **ring}[a], ring["rk|cv5"])
        return [lab, L.pct(S[a]["exact"]), L.pct(S[l]["exact"]), L.pct(S[a]["weak8"]), L.pct(S[a]["other32"]), f"{S[a]['images']:.2f}", L.pct(S[b]["exact"]),
                "reference" if a == "rk|cv5" else f"{100 * d[0]:+.1f} ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})", f"{d[3]:+.2f}"]
    body = ("This finish answers the question \"can we track every image's relative score instead of comparing only with the current best?\". After the jump, each new image is compared with every finish image one step or one diagonal away, using the learned clean ranker; "
            "each comparison adds to one image's score and subtracts from the other's. The controller treats the highest-scoring position as its best, images that position's missing neighbours, and stops when all six are imaged. "
            "\"Sharpness vote\" adds a fixed bonus to whichever image of a pair has the higher normalised variance. The reference row is the simpler rule from the grid (move to a neighbour when it is sharper AND the ranker agrees). Exploratory sweep.\n\n")
    body += L.md_table(["Finish rule", "Exact success", "Exact, days held out", "Weak 8", "Other 32", "Mean images", "Exact at 25-image budget", "Change vs the sharper-AND-ranker ring, points", "Images change"],
                       [row("Ring: sharper AND ranker agrees above 0.2 (from the grid)", "rk|cv5", "rk|lso", "rk|b25")] + [row(lab, f"g{i}|cv5", f"g{i}|lso", f"g{i}|b25") for i, (lab, _) in enumerate(variants)])
    body += "\nIf no graph row beats the ring row at similar images, pooling all pairwise comparisons adds nothing beyond comparing with the current best, and the simpler rule should be kept. Not tested: using the stage-1 probe images in the graph (they are two steps apart, outside the offsets the ranker was tabulated for).\n"
    L.write_section(JOB, 4, "Tracking every image's relative score: comparison-graph finish (J09)", body)


if __name__ == "__main__":
    main()
