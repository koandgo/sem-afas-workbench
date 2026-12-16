"""Example: use the saved overnight results without retraining anything (about 10 seconds).

    python example_load_results.py            # vol_20
    python example_load_results.py vol_10

Shows the three things most people need:
  1. read saved episode results for a controller,
  2. read the jump's landing for every start (the interface between "jump" work and "final search" work),
  3. replay a controller from the saved tables and check it reproduces the saved result.
Needs the feature tables in ../tables/ (see the top-level README).
"""
import sys
import numpy as np
import nlib as L
from nlib import env
import j22_final as F

v = sys.argv[1] if len(sys.argv) > 1 else "vol_20"
starts = env.table(v).starts()                       # (n_starts, 3) offsets from the optimum: focus, stig x, stig y

# 1. Saved episodes.  Key = "<probes>|<finish>|<scheme>|<budget>__<volume>"
#    probes: cross2 (six probes) or xy2_zp (five);  finish: a..f, see FINS in j22_final.py;  scheme: cv5 or lso (days held out)
#    Columns: 0 outcome (0 success, 1 wrong stop, 2 left area, 3 out of steps), 1 steps used, 2-4 final position,
#             5-7 landing position after the jump, 11 = 1 if the optimum was imaged at any point.
R = np.load(L.OUT / "j22_final" / "R.npz")[f"cross2|b|cv5|50__{v}"]
print(f"[1/3] {v}: saved 'no stencil' controller: {100 * (R[:, 0] == 0).mean():.1f}% exact, {R[:, 1].mean():.2f} steps, "
      f"{100 * ((R[:, 0] != 0) & (R[:, 11] == 1)).mean():.1f}% imaged the optimum and still failed")

# 2. Jump output for every start: predicted offset of the start from the optimum (model never trained on this volume).
U = L.s1_load("cv5", "cross2", "diffonly")[v]         # (n_starts, 3), NaN where a probe would leave the allowed area
land, ok = L.landing(v, U)                            # landing position relative to the optimum
err = np.abs(land[ok]).max(1)
print(f"[2/3] {v}: jump lands exactly {100 * (err == 0).mean():.1f}%, within one step {100 * (err <= 1).mean():.1f}%")

# 3. Replay the same controller from the saved tables and compare with the saved episodes.
aux = L.load_aux("cv5", "clean", v)
aux["pp_rank"] = np.load(L.OUT / "j20_orderblind" / f"crit_{v}.npz")["pp_diff_ob_cv5"].astype(float)   # order-blind ranker
V = L.Vol(v, aux)
cfg = next(f for f in F.FINS if f[0] == "b")[2]
R2 = np.array([F.run_ep(V, s, U[i], None, L.PATTERNS["cross2"], cfg, False, 50) for i, s in enumerate(starts)])
print(f"[3/3] {v}: replay gives {100 * (R2[:, 0] == 0).mean():.1f}% exact, {R2[:, 1].mean():.2f} steps; "
      f"identical to saved: {bool((R2[:, :5] == R[:, :5]).all())}")
