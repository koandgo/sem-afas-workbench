"""J30: gradient energy made immune to brightness drift by dividing by the image's variance.

steer_lmin_s2 grows with gain^2 (J28). Dividing by mean^2 cancels gain but lets a brightness OFFSET in (the weakness of
normalised variance). Dividing by the variance cancels both: gain scales gradient energy and variance alike, an offset
changes neither. Same idea for polar_total (a magnitude, so divided by the standard deviation).

Replays "new" (j22 finish b, no stencil) with crit lmin_v and polar_v; everything else unchanged. Saved in
out/j30_lminvar/R.npz as new_lmin_v and new_polar_v under score.py's key layout. About 1 minute on 8 cores.
"""
import time
import numpy as np
import nlib as L
from nlib import env
import j22_final as F
import j28_rlsharp as J28

JOB = "j30_lminvar"
CRITS = ["lmin_v", "polar_v", "lmin_lo2", "lmin_lo4", "polar_lo4"]
CFG = next(f for f in F.FINS if f[0] == "b")[2]


def ep_task(v):
    starts = env.table(v).starts()
    zo = np.load(L.OUT / "j20_orderblind" / f"crit_{v}.npz")
    out = {}
    for sch in ("lso", "cv5"):
        aux = L.load_aux(sch, "clean", v)
        aux["pp_rank"] = zo[f"pp_diff_ob_{sch}"].astype(float)
        V = L.Vol(v, aux, J28.crits(v))
        U = L.s1_load(sch, "cross2", "diffonly")[v]
        for c in CRITS:
            for ms in (50, 25):
                out[f"new_{c}|{sch}|{ms}"] = np.array([F.run_ep(V, s, U[i], None, L.PATTERNS["cross2"], {**CFG, "crit": c}, False, ms)
                                                       for i, s in enumerate(starts)], np.int16)
    return v, out


def main():
    t0 = time.time()
    res = {}
    for v, d in L.pmap(ep_task, env.ALL_VOLS, max(1, L.ncpu() - 2), "j30 episodes"):
        for k, R in d.items():
            res.setdefault(k, {})[v] = R
    (L.OUT / JOB).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(L.OUT / JOB / "R.npz", **{f"{k}__{v}": R for k, dct in res.items() for v, R in dct.items()})
    print(f"[j30] saved, {time.time() - t0:.0f}s. Score with score.py.", flush=True)


if __name__ == "__main__":
    main()
