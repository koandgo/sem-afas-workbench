"""J7 helper: per-volume change of orS_c132 against S on the choosing days (lso and r2o), and where its gains come from."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import j7_gate as J

R, B = J.load(["S", "orS_c132"])
for sp in ("lso", "r2o"):
    out = []
    for v in J.CHOOSE_VOLS:
        d = 100 * (R[sp]["orS_c132"][v][:, 0].mean() - R[sp]["S"][v][:, 0].mean())
        if abs(d) >= 0.05:
            out.append(f"{v[-2:]} {d:+.1f}")
    print(sp, "choosing-day volumes that change:", ", ".join(out))
    a = np.vstack([R[sp]["orS_c132"][v] for v in J.ALL]); s = np.vstack([R[sp]["S"][v] for v in J.ALL])
    print(sp, f"episodes won {int(((a[:,0]==1)&(s[:,0]==0)).sum())}, lost {int(((a[:,0]==0)&(s[:,0]==1)).sum())} of {len(a)}")
