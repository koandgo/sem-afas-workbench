"""Check that fc02's lockstep simulator, given v3_clean's check order, matches the verified v3_clean replay episode by episode.

    python finish/fc03_verify.py        (about 1 min; needs finish/dump from fc01)
"""
import sys
import time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "v3_clean"))
import env
from fc01_patterns import replay_v3
from fc02_skip import simulate, DUMP

t0 = time.time()
OK1, N1, OK2, N2 = [], [], [], []
for j, vid in enumerate(env.ALL_VOLS):
    t = env.table(vid); z = np.load(DUMP / f"{vid}.npz")
    a, na, _ = replay_v3(t, z["s"], z["u"], z["P"])
    b, nb = simulate(t, z["s"], z["u"], z["P"], None, 0.0, order="v3")
    OK1.append(a); N1.append(na); OK2.append(b); N2.append(nb)
    el = time.time() - t0
    print(f"  {vid}: replay {100 * a.mean():5.1f}% / {na.mean():5.2f}   simulator {100 * b.mean():5.1f}% / {nb.mean():5.2f}   "
          f"episodes that differ: {int(((a != b) | (na != nb)).sum())}   [{j + 1}/40, ~{el / (j + 1) * (39 - j):.0f}s left]", flush=True)
a, na, b, nb = map(np.concatenate, (OK1, N1, OK2, N2))
print(f"\nreplay    {100 * a.mean():.2f}% / {na.mean():.3f}\nsimulator {100 * b.mean():.2f}% / {nb.mean():.3f}\nepisodes that differ: {int(((a != b) | (na != nb)).sum())} of {len(a)}")
