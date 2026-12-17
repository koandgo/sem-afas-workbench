"""J2 item 3: the simple entry (v4/ctrl.py) trained on all 40 volumes, saved, loaded and run.

    python night2/j2_final.py --train              train jump + plain ranker + 6 direction models on all 40 volumes
                                                   (reads a cached file where one exists) -> night2/out/j2/final_model/
    python night2/j2_final.py --episode vol_05     load the saved model, run one episode on the feature table (random start)
    python night2/j2_final.py --official 40        load the saved model, one start per volume (seed 0) through the official
                                                   simulator and env.TableEp; IN-SAMPLE (the model has seen every volume):
                                                   it only shows that the pipeline runs and the two back ends agree
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
FINAL_DIR = HERE / "out" / "j2" / "final_model"


def v4():
    spec = importlib.util.spec_from_file_location("v4_ctrl", ROOT / "v4" / "ctrl.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def train():
    import joblib
    import env
    V4 = v4()
    t0 = time.time()
    print(f"training on all 40 volumes: 3 jump models, ranker, 6 direction models (about 15-20 min; progress below)", flush=True)
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    m = V4.fit_models(env.ALL_VOLS, verbose=True, out=FINAL_DIR)
    assert m["train_vols"] == sorted(env.ALL_VOLS)
    joblib.dump(m, V4.FINAL)
    print(f"saved {V4.FINAL} ({V4.FINAL.stat().st_size / 1e6:.0f} MB) in {time.time() - t0:.0f}s", flush=True)


def episode(vid, seed):
    import env
    V4 = v4()
    ctl = V4.load_final()
    t = env.table(vid)
    st = t.starts()
    s = st[np.random.default_rng(seed).integers(len(st))]
    ep = env.TableEp(t, s, 50)
    try:
        ctl(ep)
    except env.Done:
        pass
    ep.stop()
    print(f"{vid}, start offset {tuple(int(c) for c in s)} from the optimum: {ep.outcome}, {ep.steps} images, "
          f"stopped at offset {ep._abs} (in-sample: this model was trained on every volume)")


def official(n):
    import env
    from sem_fastgym.simulator import SEMSimulator
    V4 = v4()
    ctl = V4.load_final()
    rng = np.random.default_rng(0)
    plan = []
    for vid in env.ALL_VOLS:
        st = env.table(vid).starts()
        plan.append((vid, st[rng.integers(len(st))]))
    plan = plan[:n]
    t0 = time.time()
    rows = []
    for k, (vid, s) in enumerate(plan):
        sim = SEMSimulator(env.DATA, volume_ids=[vid], max_steps=50)
        sim.reset(volume_id=vid, start=tuple(int(c) for c in s))
        ep = env.OfficialEp(sim)
        try:
            ctl(ep)
        except env.Done:
            pass
        if not sim.done:
            sim.stop()
        o = (int(sim.outcome == "success"), int(sim.steps), *(int(c) for c in sim._pos_offset))
        tep = env.TableEp(env.table(vid), s, 50)
        try:
            ctl(tep)
        except env.Done:
            pass
        tep.stop()
        tb = (int(tep.outcome == "success"), int(tep.steps), *(int(c) for c in tep._abs))
        rows.append(o + tb)
        el = time.time() - t0
        print(f"[{k + 1}/{len(plan)}] {vid} start {tuple(int(c) for c in s)}: official {sim.outcome} {o[1]} images, table "
              f"{'same' if o == tb else 'DIFFERENT ' + str(tb)}   [{el:.0f}s elapsed, ~{el / (k + 1) * (len(plan) - k - 1):.0f}s left]", flush=True)
    R = np.array(rows)
    np.save(HERE / "out" / "j2" / "final_official.npy", R)
    print(f"\nFINAL MODEL (all 40, IN-SAMPLE), {len(R)} episodes: official {100 * R[:, 0].mean():.1f}% / {R[:, 1].mean():.2f} images; "
          f"table {100 * R[:, 5].mean():.1f}% / {R[:, 6].mean():.2f}; official == table in {int((R[:, :5] == R[:, 5:]).all(1).sum())}/{len(R)} "
          f"(success, images, final position); {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--episode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--official", type=int)
    a = ap.parse_args()
    if a.train:
        train()
    if a.episode:
        episode(a.episode, a.seed)
    if a.official:
        official(a.official)


if __name__ == "__main__":
    main()
