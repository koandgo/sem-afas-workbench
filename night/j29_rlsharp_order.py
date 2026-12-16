"""J29: do the RL baseline's sharpness measures read brightness or recording order instead of focus?

Follow-up to J28. The measures (steer_lmin_s2, polar_total) are not normalised for brightness, brightness drifts with
recording time (QUIRKS.md item 3), and in vol_14 to vol_40 "recorded earlier" means "closer" (item 1). Nothing is
trained here and nothing feeds a controller: these are measurements on neighbouring pairs of recorded frames, as in J19.

For every adjacent pair of recorded frames whose first frame is within 2 steps of the optimum, a score "picks" the
frame it rates higher. The pick is right if that frame is the closer one.

  Test 1  Order.  Split pairs by whether the closer frame was recorded earlier or later. A score that reads focus is
          equally right on both; a score that rides the drift is right on one and wrong on the other.
            raster-ordered volumes: all pairs (the earlier frame is closer on one side of the optimum, further on the other)
            shell-ordered volumes:  pairs inside one shell (order says nothing about distance there)
          Reported for all knobs and for the two stigmator knobs alone (on focus, order is tied to the offset's sign).
  Test 2  Brightness.  On the same pairs: how often the score picks the brighter frame, and how often it is right
          when the closer frame is the brighter / the darker one.
  Test 3  The stop decision.  In how many volumes does the labelled optimum beat all six neighbours.

Choosing-day volumes only (SCORING.md). About 10 seconds.
Output: out/j29_rlsharp_order/section.md and summary.json.
"""
import time
import numpy as np
import nlib as L
from nlib import env, E
import j19_order as O
import j28_rlsharp as J28
import score as SC

JOB = "j29_rlsharp_order"
SCORES = [("lv", "Normalised variance (current)"), ("lmin", "Gradient energy (steer_lmin_s2)"), ("polar", "Fourier band (polar_total)"),
          ("lmin_n", "Gradient energy / mean^2"), ("polar_n", "Fourier band / mean"), ("lmin_v", "Gradient energy / variance"), ("polar_v", "Fourier band / std"), ("bright", "Mean brightness (reference, excluded)"),
          ("power", "Un-normalised power (reference, excluded)")]
NB6 = [tuple(int(c) for c in s * E[a]) for a in range(3) for s in (1, -1)]


def scores(v):
    t = env.table(v)
    return dict(J28.crits(v), lv=t.F[:, L.LV].astype(float), bright=t.F[:, 134].astype(float), power=t.F[:, 136].astype(float))


def boot(per_vol, n=2000):
    """per_vol: list of (hits_a, hits_b) bool arrays per volume. Mean(a) - mean(b), 95% interval from resampling volumes."""
    ka, na = np.array([h.sum() for h, _ in per_vol], float), np.array([len(h) for h, _ in per_vol], float)
    kb, nb = np.array([h.sum() for _, h in per_vol], float), np.array([len(h) for _, h in per_vol], float)
    idx = np.random.default_rng(0).integers(0, len(per_vol), (n, len(per_vol)))
    d = ka[idx].sum(1) / np.maximum(na[idx].sum(1), 1) - kb[idx].sum(1) / np.maximum(nb[idx].sum(1), 1)
    return ka.sum() / na.sum(), kb.sum() / nb.sum(), *np.percentile(d, [2.5, 97.5]), int(na.sum()), int(nb.sum())


def main():
    t0 = time.time()
    ch = SC.vols_of(SC.CHOOSING_DAYS)
    groups = [("Raster-ordered (vol_01 to 07), all pairs", [v for v in ch if v in SC.RASTER], False),
              ("Shell-ordered (18 volumes), pairs inside one shell", [v for v in ch if v not in SC.RASTER], True)]
    order, bright, cross, stop = {}, {}, {}, {}
    pr = L.Prog(len(ch), "j29 pairs")
    for gl, vs, shell in groups:
        for v in vs:
            t = env.table(v)
            rA, rB, ax, si, closer, conc, same = O.pairs(v)
            S = scores(v)
            use = same if shell else np.ones(len(same), bool)
            b_closer = (S["bright"][rB] > S["bright"][rA]) == closer          # the closer frame is the brighter one
            o = t.rows([(0, 0, 0)])[0]
            nb = t.rows(np.array(NB6))
            for k, _ in SCORES:
                pick_b = S[k][rB] > S[k][rA]
                hit = pick_b == closer
                for kl, km in (("all knobs", np.ones(len(ax), bool)), ("stigmator knobs", ax > 0)):
                    m = use & km
                    order.setdefault((gl, k, kl), []).append((hit[m & conc], hit[m & ~conc]))
                    bright.setdefault((gl, k, kl), []).append((hit[m & b_closer], hit[m & ~b_closer]))
                    bright.setdefault((gl, k, kl, "follows"), []).append(((pick_b == (S["bright"][rB] > S["bright"][rA]))[m], np.zeros(1, bool)))
                if shell:
                    cross.setdefault(k, []).append((hit[~same], np.zeros(1, bool)))
                stop.setdefault((shell, k), []).append(int((S[k][nb] < S[k][o]).all()))
            pr.tick(v)

    cell = lambda r: f"{L.pct(r[0])} / {L.pct(r[1])}, gap {100 * (r[0] - r[1]):+.1f} ({100 * r[2]:+.1f} to {100 * r[3]:+.1f})"
    out = {}
    body = ("Adjacent pairs of recorded frames, first frame within 2 steps of the optimum, choosing-day volumes. A score picks the frame it rates higher; "
            "the pick is right if that frame is closer to the optimum. No training. Intervals are 95%, from resampling volumes.\n\n"
            "**Test 1, recording order.** Right when the closer frame was recorded earlier / later. A score that reads focus has a gap near zero.\n\n")
    rows = []
    for gl, vs, shell in groups:
        for k, lab in SCORES:
            ra, rs = boot(order[(gl, k, "all knobs")]), boot(order[(gl, k, "stigmator knobs")])
            out[f"order|{gl}|{k}"] = {"all": ra, "stig": rs}
            rows.append([gl, lab, f"{ra[4]:,} / {ra[5]:,}", cell(ra), cell(rs)] + ([L.pct(boot(cross[k])[0])] if shell else ["n/a"]))
    body += L.md_table(["Volumes", "Score", "Pairs (earlier / later)", "All knobs: earlier / later", "Stigmator knobs only: earlier / later", "Pairs in different shells: right"], rows)
    body += "\n**Test 2, brightness.** Same pairs. How often the score picks the brighter frame, and how often it is right when the closer frame is the brighter / the darker one.\n\n"
    rows = []
    for gl, vs, shell in groups:
        for k, lab in SCORES[:7]:
            rb, fo = boot(bright[(gl, k, "all knobs")]), boot(bright[(gl, k, "all knobs", "follows")])
            out[f"bright|{gl}|{k}"] = {"split": rb, "follows": fo[0]}
            rows.append([gl, lab, L.pct(fo[0]), f"{rb[4]:,} / {rb[5]:,}", cell(rb)])
    body += L.md_table(["Volumes", "Score", "Picks the brighter frame", "Pairs (closer is brighter / darker)", "Right when closer is brighter / darker"], rows)
    body += "\n**Test 3, the stop decision.** Volumes where the labelled optimum scores higher than all six of its neighbours.\n\n"
    rows = [[lab, f"{sum(stop[(False, k)])} of {len(stop[(False, k)])}", f"{sum(stop[(True, k)])} of {len(stop[(True, k)])}"] for k, lab in SCORES]
    out["stop"] = {k: {"raster": stop[(False, k)], "shell": stop[(True, k)]} for k, _ in SCORES}
    body += L.md_table(["Score", "Raster-ordered volumes", "Shell-ordered volumes"], rows)
    L.save_json(JOB, "summary.json", out)
    L.write_section(JOB, 1, "Do the RL sharpness measures read brightness or recording order? (J29)", body)
    print("\n" + body)
    print(f"[j29] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
