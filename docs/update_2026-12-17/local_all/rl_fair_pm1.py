"""The benchmark's published RL agent (3 seeds, cv5 folds: each volume played by the fold model that held it out) on the
1,794 non-edge starts under fair rules: a move past the recorded grid is refused (costs the step, no new image), 25-image
limit. Records where each run stopped, to score exact and +-1-step success.  -> outputs/h2h/rl_fair_pm1.json
With "open" it plays the released rules (simulated margin frames) on the 2,000 standard starts -> outputs/released50/rl_open_pm1.json"""
import sys, csv, json, time
sys.path[:0] = ["."]
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from baselines import bench

def one(a):
    seed, fold, mode, src = a
    import torch; torch.set_num_threads(1)
    from sem_fastgym.agent import algorithms, artifacts
    from sem_fastgym.agent.env_factory import EnvFactory
    from sem_fastgym.env import FOCUS, STIG_X, STIG_Y
    B = bench.active(); run = next(p for p in sorted(B.rl_stage_dir(f"rl_plain47_s{seed}").glob(f"*fold{fold}*")) if p.is_dir())
    L = artifacts.load_run(run); env = EnvFactory.from_loaded_run(L).make_eval_env("val"); base = env.unwrapped
    base.max_steps = 25
    if mode == "block": base.out_of_bounds = "block"
    m = algorithms.load_model(L.config.algorithm, str(L.model_path), device="cpu")
    S = [r for r in csv.DictReader(open(src)) if r["volume_id"] in base.grids]
    out = []
    for r in S:
        g = base.grids[r["volume_id"]]; s = (int(r["focus_dac"]), int(r["stig_x_dac"]), int(r["stig_y_dac"]))
        obs, info = env.reset(options=dict(grid_id=r["volume_id"], start=s)); n = 0
        while True:
            act, _ = m.predict(obs, deterministic=True); obs, _, term, trunc, info = env.step(int(np.asarray(act).reshape(-1)[0])); n += 1
            if term or trunc: break
        idx = [int(base._index[a]) for a in (FOCUS, STIG_X, STIG_Y)]; opt = [int(base._center[a]) for a in (FOCUS, STIG_X, STIG_Y)]
        out.append(dict(seed=seed, vol=r["volume_id"], order=int(r["order"]), stopped=bool(term and not info.get("left_area")),
                        exact=bool(term and not info.get("left_area") and info["distance"] == 0), distance=int(info["distance"]), images=n, final=idx, cheb=max(abs(a - b) for a, b in zip(idx, opt))))
    return out

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "block"
    src, dst = (("outputs/fixed_starts_inner.csv", "outputs/h2h/rl_fair_pm1.json") if mode == "block" else ("outputs/fixed_starts_50.csv", "outputs/released50/rl_open_pm1.json"))
    t = time.time(); R = []
    with ProcessPoolExecutor(6) as p:
        for o in p.map(one, [(s, f, mode, src) for s in range(3) for f in range(5)]): R += o; print(len(R), round(time.time() - t), "s", flush=True)
    json.dump(R, open(dst, "w"))
