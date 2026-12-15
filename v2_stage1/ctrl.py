"""v2_stage1 controller.  make_controller(train_vols) -> callable(ep).

Stage 1: 6-probe cross (step 2) around the start, one learned jump (HGB regressors on 'norm' compact features:
         probe-minus-start, opposite-pair differences, curvatures, features relative to the sharpest of the 7 images).
Finish : (default) sharpness climb from the landing: image the 6 neighbours of the best position seen, move to any
         sharper one, stop when all 6 are measured and none is sharper (finish.make_ctrl_climb).  No trained finish model.
         (abandoned, learned_finish=True) near-optimum offset regressors + P(exact) classifier trained on out-of-fold
         landings; it overfit the training volumes (54.8% exact on fold 0) and is kept only for reference.
All caches are keyed by a hash of the sorted training-volume list and are trained from those volumes only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib
import train_m1 as T
import train_fin as TF
import finish as Fz

THR, KMAX = 0.85, 5          # chosen on training volumes (inner split), see train_fin.py


def make_controller(train_vols, learned_finish=False, thr=None, kmax=None):
    vols = list(train_vols)
    if not T.m1_path(vols).exists():
        T.train_final(vols)
    m1 = joblib.load(T.m1_path(vols))
    assert m1["vols"] == sorted(vols), "stage-1 cache does not match the training volumes"
    if not learned_finish:                 # FINAL version: sharpness climb finish (no trained finish model)
        return Fz.make_ctrl_climb(m1["models"], T.PROBES)
    # abandoned: learned HGB finish (overfits the 32 training volumes; kept for reference)
    if not T.oof_path(vols).exists():
        T.train_oof(vols)
    fin = joblib.load(TF.fin_path(vols)) if TF.fin_path(vols).exists() else TF.train_final(vols)
    assert fin["vols"] == sorted(vols)
    return Fz.make_ctrl(m1["models"], fin, T.PROBES, thr=THR if thr is None else thr, kmax=KMAX if kmax is None else kmax)


if __name__ == "__main__":
    import time, env
    ms = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    t0 = time.time()
    s = env.evaluate(make_controller, folds=(0,), max_starts=ms or None)
    print({k: v for k, v in s.items() if k != "per_volume"}, f"[{time.time()-t0:.0f}s]", flush=True)
    print("outcomes: wrong %.3f left %.3f truncated %.3f" % (s["wrong_stop"], s["left_area"], s["truncated"]))
    for v, r in s["per_volume"].items():
        print(v, f"{100 * r['exact_success']:.1f}%", f"{r['mean_steps']:.2f}", r["n"], flush=True)
