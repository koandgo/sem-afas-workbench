"""J32 (PLAN step 7): the model for a real instrument, trained on all 40 volumes, and the time each step takes.

Steps:
  1 train    jump (3 regressors) and order-blind ranker on all 40 volumes -> out/j32_final_model/new_all40.joblib
             (about 5 min on 8 cores the first time; cached afterwards)
  2 sanity   run it live on the feature tables, 20 starts per volume. NOT a score: it has seen these volumes.
  3 timing   20 episodes on the official simulator (one process): time per image for feature extraction and per call
             for each model, and compute time per episode. Needs the dataset.
"""
import os
import shutil
import time

os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))
import numpy as np
import nlib as L
from nlib import env
import live

JOB = "j32_final_model"
T0 = time.time()


def say(k, msg):
    print(f"[j32 step {k}/3] {msg}  (total elapsed {time.time() - T0:.0f}s)", flush=True)


def main():
    d = L.OUT / JOB
    d.mkdir(parents=True, exist_ok=True)
    say(1, "training on all 40 volumes: 3 jump models, then the ranker")
    m = live.fit_models(env.ALL_VOLS, verbose=True)
    shutil.copyfile(live.model_file(env.ALL_VOLS), d / "new_all40.joblib")
    size = (d / "new_all40.joblib").stat().st_size / 1e6

    say(2, "sanity run on the feature tables, 20 starts per volume (not a score)")
    ctrl = live.controller(m)
    rng, ok, n, steps = np.random.default_rng(0), 0, 0, []
    pr = L.Prog(40, "sanity")
    for v in env.ALL_VOLS:
        t = env.table(v)
        st = t.starts()
        for s in st[np.sort(rng.choice(len(st), 20, replace=False))]:
            ep = env.TableEp(t, s, 50)
            try:
                ctrl(ep)
            except env.Done:
                pass
            ep.stop()
            ok += ep.outcome == "success"; n += 1; steps.append(ep.steps)
        pr.tick(v)
    print(f"sanity: {ok} of {n} episodes exact ({100 * ok / n:.1f}%), {np.mean(steps):.2f} steps on average. Trained on these volumes: not a score.", flush=True)

    say(3, "timing: 20 episodes on the official simulator, one process")
    from sem_fastgym import SEMSimulator
    import feat
    tx, tsim = [], []
    orig = feat.extract

    def timed_extract(img):
        t0 = time.perf_counter(); f = orig(img); tx.append(time.perf_counter() - t0)
        return f
    feat.extract = timed_extract
    for k in live.TIMES:
        live.TIMES[k].clear()
    vols = ["vol_03", "vol_14", "vol_22", "vol_35"]
    sim = SEMSimulator(env.DATA, volume_ids=vols, max_steps=50, open_world_margin=env.MARGIN, seed=0)
    tep, nst = [], []
    pr = L.Prog(20, "timing")
    for i in range(20):
        v = vols[i % 4]
        so = sim.start_offsets(v)
        sim.reset(volume_id=v, start=so[rng.integers(len(so))])
        mv = sim.move_to

        def timed_move(*a, _mv=mv):
            t0 = time.perf_counter(); r = _mv(*a); tsim.append(time.perf_counter() - t0)
            return r
        sim.move_to = timed_move
        t0 = time.perf_counter()
        ep = env.OfficialEp(sim)
        try:
            ctrl(ep)
        except env.Done:
            pass
        if not sim.done:
            sim.stop()
        tep.append(time.perf_counter() - t0); nst.append(sim.steps)
        del sim.move_to
        pr.tick(f"{v} {sim.steps} steps")
    feat.extract = orig
    ms = lambda x: 1000 * float(np.mean(x))
    comp = [e - 0 for e in tep]
    T = {"model_file_mb": size, "sanity_exact": ok / n, "sanity_steps": float(np.mean(steps)),
         "feature_extraction_ms_per_image": ms(tx), "jump_ms_per_call": ms(live.TIMES["jump"]), "ranker_ms_per_call": ms(live.TIMES["rank"]),
         "ranker_calls_per_episode": len(live.TIMES["rank"]) / 20, "simulator_ms_per_image": ms(tsim), "steps_per_episode": float(np.mean(nst)),
         "episode_total_ms": ms(tep), "our_compute_ms_per_episode": 1000 * float((sum(tx) + sum(live.TIMES["jump"]) + sum(live.TIMES["rank"])) / 20)}
    T["our_compute_ms_per_step"] = T["our_compute_ms_per_episode"] / T["steps_per_episode"]
    L.save_json(JOB, "summary.json", T)
    body = (f"Model trained on all 40 volumes: `out/{JOB}/new_all40.joblib` ({size:.1f} MB), used through `live.controller`. "
            f"Sanity run on the tables (20 starts per volume, volumes it was trained on, so not a score): {100 * ok / n:.1f}% exact, {np.mean(steps):.2f} steps.\n\n"
            "Time on this machine, one process, 20 episodes on the official simulator:\n\n"
            + L.md_table(["Part", "Time"], [["Feature extraction, per image", f"{T['feature_extraction_ms_per_image']:.1f} ms"], ["Jump (3 models), once per episode", f"{T['jump_ms_per_call']:.1f} ms"],
                                            ["Ranker, per call", f"{T['ranker_ms_per_call']:.1f} ms ({T['ranker_calls_per_episode']:.1f} calls per episode)"],
                                            ["Our compute per step, averaged", f"{T['our_compute_ms_per_step']:.1f} ms"], ["Our compute per episode", f"{T['our_compute_ms_per_episode']:.0f} ms"],
                                            ["Simulator serving one image (for reference)", f"{T['simulator_ms_per_image']:.1f} ms"], ["Steps per episode in this sample", f"{T['steps_per_episode']:.1f}"]]))
    L.write_section(JOB, 5, "The all-40 model and time per step (J32)", body)
    print("\n" + body)
    say(3, "done")


if __name__ == "__main__":
    main()
