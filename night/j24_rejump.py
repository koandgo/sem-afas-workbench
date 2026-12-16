"""J24 refining the jump by jumping twice.  The jump model sees only differences, so it can be applied again at the
landing: take a second cross of six probes around the landing and jump again.  Tested always, and only after a long
first jump (where the first landing is least accurate).  Everything else as in the final frontier (J22)."""
import numpy as np
import nlib as L
from nlib import env
import j16_stencil2 as J
import j16b_stencil3 as JB
import j22_final as F

JOB = "j24_rejump"
RA, SH = F.RA, F.SH
RJ = [(None, "One jump (as in J22)"), (0, "Always jump twice"), (3, "Jump twice if the first jump is 3 steps or more on any knob"), (4, "Jump twice if the first jump is 4 steps or more"), (5, "Jump twice if the first jump is 5 steps or more")]
FK = ["b", "d"]


def run_ep(V, s, U, sidx, P, cfg, sten, ms, rj):
    ep = L.Ep(V, s, ms)
    land = (99, 99, 99)
    pat = L.PATTERNS["cross2"]
    twice = 0
    try:
        u = U[sidx[tuple(int(x) for x in s)]]
        for p in pat:
            ep.move(L.ep_start0(s, p))
        c = tuple(int(q) for q in (np.asarray(s) - np.rint(u)).astype(int))
        ep.look(c)
        hint = (-u) - (np.array(c) - np.asarray(s))
        if rj is not None and np.abs(np.rint(u)).max() >= rj:
            twice = 1
            for p in pat:                                  # second cross around the landing; may leave the area, as for any blind move
                q = L.ep_start0(c, p)
                if q not in ep.imgs:
                    ep.move(q)
            if c in sidx:                                  # model output exists for every recorded position
                u2 = U[sidx[c]]
                c2 = tuple(int(q) for q in (np.asarray(c) - np.rint(u2)).astype(int))
                ep.look(c2)
                hint = (-u2) - (np.array(c2) - np.asarray(c))
                c = c2
        land = c
        b = c
        if not sten:
            L.ring(ep, b, hint, cfg)
        else:
            seen = set()
            while True:
                info = L.ring(ep, b, hint, {**cfg, "no_final": True})
                b, hint = info["b"], info["hint"]
                if b in seen or len(seen) >= 3 or ep.left <= 1:
                    break
                seen.add(b)
                r = J.stencil(ep, b, hint, P)
                if r is None or np.isnan(r).any():
                    break
                h = np.rint(r).astype(int)
                if not h.any() or ep.left <= 1:
                    break
                b2 = tuple(int(x) for x in np.array(b) - h)
                if b2 in seen:
                    break
                hint = -(r - np.rint(r))
                ep.look(b2); b = b2
            L._finalize(ep, b)
    except L.Done:
        pass
    ep.stop()
    return (L.OUTC[ep.outcome], ep.steps, *ep.abs, *land, twice, 0, 0, int(ep.opt_imaged))


def ep_task(task):
    v, cfgs, preds = task
    starts = env.table(v).starts()
    sidx = {tuple(int(x) for x in s): i for i, s in enumerate(starts)}
    zo = np.load(L.OUT / "j20_orderblind" / f"crit_{v}.npz")
    out, vc = {}, {}
    for name, sch, fk, rj, ms in cfgs:
        if sch not in vc:
            aux = L.load_aux(sch, "clean", v)
            aux["pp_rank"] = zo[f"pp_diff_ob_{sch}"].astype(float)
            vc[sch] = L.Vol(v, aux)
        U = L.s1_load(sch, "cross2", "diffonly")[v]
        _, _, cfg, sten = next(f for f in F.FINS if f[0] == fk)
        R = np.zeros((len(starts), 12), np.int16)
        for i, s in enumerate(starts):
            R[i] = run_ep(vc[sch], s, U, sidx, preds[sch], cfg, sten, ms, rj)
        out[name] = R
    return v, out


def main():
    tasks = [(sch, name, tr, va, "reg2", ax) for sch in ("cv5", "lso") for name, tr, va in L.splits(sch) for ax in range(3)]
    preds = {}
    for sch, mk, ax, out, n in L.pmap(JB.fit_task, tasks, 8, "stencil models"):
        for v, p in out.items():
            preds.setdefault(v, {}).setdefault(sch, np.full((len(p), 3), np.nan))[:, ax] = p
    cfgs = [(f"{fk}|{i}|{sch}|{ms}", sch, fk, rj, ms) for fk in FK for i, (rj, _) in enumerate(RJ) for sch in ("cv5", "lso") for ms in ((50, 25) if sch == "cv5" else (50,))]
    res = {}
    for v, d in L.pmap(ep_task, [(v, cfgs, preds[v]) for v in env.ALL_VOLS], 12, "re-jump episodes"):
        for k, R in d.items():
            res.setdefault(k, {})[v] = R
    S = {k: L.summ(v) for k, v in res.items()}
    L.save_json(JOB, "summary.json", S)
    fl = {f[0]: f[1] for f in F.FINS}
    body = ("The jump model sees only differences between images, so it can be reused at the landing: six more probes around the landing, then a second jump (7 more images). "
            "This tests whether that is a better use of images than going straight to the finish, either always or only after a long first jump. The controller knows the length of its own jump, so the rule uses nothing it should not know. "
            "A second cross taken from a landing near the edge can leave the allowed area; those episodes count as failures. Jump: difference-only; ranker: order-blind.\n\n")
    rows = []
    for fk in FK:
        for i, (rj, lab) in enumerate(RJ):
            k = f"{fk}|{i}"
            A = np.vstack(list(res[f"{k}|cv5|50"].values()))
            st = np.vstack([env.table(v).starts() for v in res[f"{k}|cv5|50"]])
            far = np.abs(st).max(1) >= 4
            dd = L.boot_diff(res[f"{k}|cv5|50"], res[f"{fk}|0|cv5|50"]) if i else None
            dl = L.boot_diff(res[f"{k}|lso|50"], res[f"{fk}|0|lso|50"]) if i else None
            g = lambda vs: (lambda s: f"{L.pct(s['exact'])} / {s['images']:.2f}")(L.summ({v: res[f'{k}|cv5|50'][v] for v in vs}))
            rows.append([fl[fk], lab, L.pct(A[:, 8].mean()), f"{L.pct(S[f'{k}|cv5|50']['exact'])} / {S[f'{k}|cv5|50']['images']:.2f}", f"{L.pct(S[f'{k}|lso|50']['exact'])} / {S[f'{k}|lso|50']['images']:.2f}", L.pct(S[f"{k}|cv5|25"]["exact"]),
                         g(RA), g(SH), L.pct((A[far, 0] == 0).mean()), L.pct(S[f"{k}|cv5|50"]["left"], 2), L.pct(S[f"{k}|cv5|50"]["per_volume"]["vol_14"], 0),
                         "reference" if not i else f"{100 * dd[0]:+.1f} ({100 * dd[1]:+.1f} to {100 * dd[2]:+.1f}) / {dd[3]:+.2f}", "reference" if not i else f"{100 * dl[0]:+.1f} ({100 * dl[1]:+.1f} to {100 * dl[2]:+.1f}) / {dl[3]:+.2f}"])
    body += L.md_table(["Finish", "Rule", "Episodes that jump twice", "Exact success / images (5 folds)", "Exact success / images (days held out)", "Exact at 25 images", "Raster-ordered 13", "Shell-ordered 27", "Starts 4 or 5 steps away", "Left the area", "vol_14",
                        "Change vs one jump, 5 folds: points (95% interval) / images", "Change vs one jump, days held out"], rows)
    body += "\nA second jump pays only if its row gains more success than the same images would buy elsewhere (the stencil second opinion buys about 3 points for about 1 image).\n"
    L.write_section(JOB, 3, "Jumping twice: a second cross and a second jump (J24)", body)


if __name__ == "__main__":
    main()
