"""J11 step 3: augmented models vs baseline models on perturbed images, official simulator, paired with J9's 800-episode
run (20 starts per volume, seed 0).  Baseline numbers are read from night2/out/j9/p20.npz (same controller code,
cv5 clean models, walk_limit=None).  Augmented episodes reuse J9's episode plan, perturbation code (j9_robust.perturb,
PertEp) and noise seeds ([volume index, start index, J9 condition index, 9]), so both arms see identical images.

    python night2/j11_eval.py --fold 0            one worker per held-out volume (8 processes x 1 thread)
    python night2/j11_eval.py --report            table over all folds evaluated so far -> out/j11/table.md
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
OUT = HERE / "out" / "j11"
TEST = ["ref", "noise2", "noise5", "off-10", "down2", "crop80"]
PER = 20


def worker(fold, vid, baseline=False):
    import env
    import j9_robust as J9
    import j11_train as T
    from sem_fastgym.simulator import SEMSimulator
    V4 = J9.load_ctrl_mod()
    tr = sorted(env.FOLDS[fold]["train"])
    import joblib, hashlib
    if baseline:                                            # control: J9's clean cv5 models through this harness
        ctl = V4.controller(V4.fit_models(tr, verbose=False), walk_limit=None)
    else:
        names = T.aug_list(tr)
        k = hashlib.md5(",".join(sorted(names)).encode()).hexdigest()[:10]
        m3 = joblib.load(T.CACHE / f"models_{k}.joblib")
        dirs = joblib.load(T.CACHE / f"dir_all_{k}.joblib")
        assert m3["train_vols"] == sorted(names)
        ctl = V4.controller({"jump": m3["jump"], "rank": m3["rank"], "dirs": dirs}, walk_limit=None)
    plan = [p for p in J9.plan_eps(PER) if p[0] == vid]
    sim = SEMSimulator(env.DATA, volume_ids=[vid], max_steps=50)
    rows, t0 = [], time.time()
    for n, (v, i, s) in enumerate(plan):
        for cond in (["ref"] if baseline else TEST):
            ci = J9.CONDS.index(cond)                       # J9's seed uses the index in its full condition list
            rng = np.random.default_rng([env.ALL_VOLS.index(vid), i, ci, 9])
            sim.reset(volume_id=vid, start=s)
            ep = J9.PertEp(sim, cond, rng)
            try:
                ctl(ep)
            except env.Done:
                pass
            if not sim.done:
                sim.stop()
            fo = (99, 99, 99) if sim.outcome == "left_area" else tuple(int(c) for c in sim._pos_offset)
            rows.append((cond, vid, i, int(sim.outcome == "success"), int(sim.steps), *fo))
        el = time.time() - t0
        print(f"[{vid}] start {i}: " + " ".join(f"{c}:{'ok' if r[3] else 'x'}{r[4]}" for c, r in zip(TEST, rows[-(1 if baseline else len(TEST)):]))
              + f"  [{n + 1}/{len(plan)} starts, {el:.0f}s elapsed, ~{el / (n + 1) * (len(plan) - n - 1):.0f}s left]", flush=True)
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "parts" / f"{'base' if baseline else 'aug'}_f{fold}_{vid}.npz", cond=np.array([r[0] for r in rows]), vol=np.array([r[1] for r in rows]),
             idx=np.array([r[2] for r in rows]), R=np.array([r[3:] for r in rows], int))


def boot(dv, nv, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(dv), (n, len(dv)))
    b = dv[idx].sum(1) / nv[idx].sum(1)
    return dv.sum() / nv.sum(), *np.percentile(b, [2.5, 97.5])


def report():
    import env
    import j9_robust as J9
    z = np.load(HERE / "out" / "j9" / "p20.npz")
    base = {(c, v, i): r for c, v, i, r in zip(z["cond"], z["vol"], z["idx"], z["R"])}
    C, V, I, R = [], [], [], []
    parts = sorted((OUT / "parts").glob("aug_f*.npz"))
    for f in parts:
        p = np.load(f)
        C += list(p["cond"]); V += list(p["vol"]); I += list(p["idx"]); R.append(p["R"])
    if not R:
        print("no parts yet"); return
    R = np.vstack(R)
    aug = {(c, v, i): r for c, v, i, r in zip(C, V, I, R)}
    vols = sorted(set(V))
    folds = sorted({f for f in range(5) for v in vols if v in env.FOLDS[f]["val"]})
    eps = sorted({(v, i) for v, i in zip(V, I)})
    vv = np.array([v for v, _ in eps])
    nv = np.array([(vv == v).sum() for v in vols], float)
    lines = [f"Folds done: {folds} ({len(vols)} volumes, {len(eps)} episodes per row; J9 seeds, 20 starts per volume)", "",
             "| test images | baseline exact | augmented exact | change, points (95% CI over volumes) | baseline images | augmented images | change in images |",
             "|---|---|---|---|---|---|---|"]
    B0 = np.array([base[("ref", v, i)] for v, i in eps])
    A0 = np.array([aug[("ref", v, i)] for v, i in eps])
    summary = {}
    for c in TEST:
        A = np.array([aug[(c, v, i)] for v, i in eps]); B = np.array([base[(c, v, i)] for v, i in eps])
        ds = np.array([(A[vv == v, 0] - B[vv == v, 0]).sum() for v in vols], float)
        e, lo, hi = boot(ds, nv)
        di = np.array([(A[vv == v, 1] - B[vv == v, 1]).sum() for v in vols], float)
        ei, li, hi2 = boot(di, nv, seed=1)
        lines.append(f"| {J9.LABEL[c]} | {100 * B[:, 0].mean():.1f}% | {100 * A[:, 0].mean():.1f}% | {100 * e:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f}) "
                     f"| {B[:, 1].mean():.2f} | {A[:, 1].mean():.2f} | {ei:+.2f} ({li:+.2f} to {hi2:+.2f}) |")
        summary[c] = (B[:, 0].mean(), A[:, 0].mean())
    lines += ["", "Share of each perturbed loss recovered (loss = clean baseline minus perturbed baseline, on these episodes):", ""]
    for c in TEST[1:]:
        loss = summary["ref"][0] - summary[c][0]
        rec = summary[c][1] - summary[c][0]
        lines.append(f"- {J9.LABEL[c]}: baseline loss {100 * loss:.1f} points, augmented gains {100 * rec:+.1f} points"
                     + (f" = {100 * rec / loss:.0f}% of the loss" if loss > 0.004 else " (no loss to recover)")
                     + f"; augmented vs clean baseline {100 * (summary[c][1] - summary['ref'][0]):+.1f} points")
    lines += ["", "Per volume, change in exact (augmented - baseline, points), clean | noise 2% | noise 5% | offset -10% | 2x down-up | crop:"]
    for v in vols:
        m = vv == v
        cells = []
        for c in TEST:
            A = np.array([aug[(c, vo, i)][0] for vo, i in eps if vo == v]); B = np.array([base[(c, vo, i)][0] for vo, i in eps if vo == v])
            cells.append(f"{100 * (A.mean() - B.mean()):+.0f}")
        lines.append(f"- {v}: " + " | ".join(cells))
    txt = "\n".join(lines)
    print(txt, flush=True)
    (OUT / "table.md").write_text(txt + "\n")
    np.savez_compressed(OUT / "aug_episodes.npz", cond=np.array(C), vol=np.array(V), idx=np.array(I), R=R,
                        cols=np.array(["success", "steps", "f0", "f1", "f2"]))


def check_baseline(fold):
    import env
    z = np.load(HERE / "out" / "j9" / "p20.npz")
    base = {(v, i): r for c, v, i, r in zip(z["cond"], z["vol"], z["idx"], z["R"]) if c == "ref"}
    same = n = 0
    for f in sorted((OUT / "parts").glob(f"base_f{fold}_*.npz")):
        p = np.load(f)
        for v, i, r in zip(p["vol"], p["idx"], p["R"]):
            n += 1; same += int(np.array_equal(r, base[(v, i)]))
    print(f"control fold {fold}: clean models through j11 harness == J9 p20 (success, images, final position) in {same}/{n} episodes", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--worker")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--baseline", action="store_true", help="control: clean models, unperturbed only")
    a = ap.parse_args()
    if a.report:
        return report()
    if a.worker:
        return worker(a.fold, a.worker, a.baseline)
    import env
    vols = sorted(env.FOLDS[a.fold]["val"])
    print(f"fold {a.fold}: {len(vols)} volumes x {PER} starts x {len(TEST)} conditions = {len(vols) * PER * len(TEST)} official episodes, "
          f"{len(vols)} workers; estimate ~{PER * len(TEST) * 2.5 / 60:.0f} min", flush=True)
    t0 = time.time()
    envv = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    procs = [subprocess.Popen([sys.executable, "-u", __file__, "--fold", str(a.fold), "--worker", v] + (["--baseline"] if a.baseline else []), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, env=envv) for v in vols]

    def pump(p):
        for line in p.stdout:
            print(line.rstrip(), flush=True)
    ts = [threading.Thread(target=pump, args=(p,)) for p in procs]
    [x.start() for x in ts]; [x.join() for x in ts]
    if any(p.wait() for p in procs):
        raise SystemExit("a worker failed")
    if a.baseline:
        return check_baseline(a.fold)
    report()
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
