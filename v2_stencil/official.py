"""Official simulator check, fold 0, 20 starts/volume (160 episodes).  est. 3-6 min"""
import time
from ctrl import make_controller, env
t0 = time.time()
r = env.evaluate_official(make_controller, fold=0, max_starts=20)
print(type(r), f"{time.time() - t0:.0f}s")
try:
    print({k: v for k, v in r.items() if k not in ("episodes", "per_volume")})
except Exception:
    print(r)
