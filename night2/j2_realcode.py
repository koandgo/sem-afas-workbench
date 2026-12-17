"""J2 item 2: the simple entry (v4/ctrl.py) as real code, against the replay, and both forms on the official simulator.

    python night2/j2_realcode.py --table                5 cv5 folds as parallel processes: v4/ctrl.py through env.TableEp on
                                                         every start of all 40 volumes, compared episode by episode with
                                                         J1's controller B (night2/out/j1/cv5.npz)
    python night2/j2_realcode.py --table --fold 0       one fold (worker)
    python night2/j2_realcode.py --official             200 episodes (5 starts per volume, seed 0), forms a (v4/ctrl.py) and
                                                         d (v4_reorder/ctrl.py as committed), each through the official
                                                         SEM-FASTGym simulator AND env.TableEp, plus the replay arrays
                                                         (night2/out/j2/cv5.npz): outcome, image count and final position
    python night2/j2_realcode.py --official --n 10      smoke test on the first 10 episodes

cv5 models only (each volume scored by the fold that holds it out).  Form d reads v4_reorder/cache (read only; the run
stops if a fold's model file is missing rather than letting v4_reorder train into its own folder).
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
OUT = HERE / "out" / "j2"


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fold_of(vid):
    import env
    return next(f for f in range(5) if vid in env.FOLDS[f]["val"])


def run_ep(ctl, ep):
    import env
    try:
        ctl(ep)
    except env.Done:
        pass
    ep.stop()


# ------------------------------------------------------------------------------------------------ table, all starts
def table_worker(fold):
    import env
    V4 = load_mod("v4_ctrl", ROOT / "v4" / "ctrl.py")
    t0 = time.time()
    tr, va = sorted(env.FOLDS[fold]["train"]), sorted(env.FOLDS[fold]["val"])
    ctl = V4.make_controller(tr, verbose=True)
    ref = np.load(HERE / "out" / "j1" / "cv5.npz")
    total = sum(len(env.table(v).starts()) for v in va)
    done, res, nsame = 0, {}, 0
    for vid in va:
        t = env.table(vid)
        rows = []
        for s in t.starts():
            ep = env.TableEp(t, s, 50)
            run_ep(ctl, ep)
            fin = (99, 99, 99) if ep.outcome == "left_area" else ep._abs
            rows.append((int(ep.outcome == "success"), ep.steps, *fin))
        a = np.array(rows, np.int16)
        res[vid] = a
        r = ref[f"B|50|{vid}"][:, :5]
        same = (a == r).all(1)
        nsame += int(same.sum())
        done += len(a)
        el = time.time() - t0
        print(f"[fold {fold}] {vid}: real code {100 * a[:, 0].mean():5.1f}% / {a[:, 1].mean():5.2f}; J1 B {100 * r[:, 0].mean():5.1f}% / "
              f"{r[:, 1].mean():5.2f}; {int(same.sum())}/{len(a)} episodes identical (success, images, final position); "
              f"[{done}/{total} episodes, {el:.0f}s elapsed, ~{el / done * (total - done):.0f}s left]", flush=True)
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "parts" / f"real_fold{fold}.npz", **res)
    print(f"[fold {fold}] done: {nsame}/{total} identical to J1 B; {time.time() - t0:.0f}s", flush=True)


def table_all(threads=2):
    t0 = time.time()
    print(f"5 folds in parallel, {threads} threads each; every start of the 8 held-out volumes per fold. Estimate 10-15 min.", flush=True)
    envv = dict(os.environ, OMP_NUM_THREADS=str(threads))
    procs = [subprocess.Popen([sys.executable, "-u", __file__, "--table", "--fold", str(f)], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, env=envv) for f in range(5)]

    def pump(p):
        for line in p.stdout:
            print(line.rstrip(), flush=True)
    ts = [threading.Thread(target=pump, args=(p,)) for p in procs]
    [x.start() for x in ts]; [x.join() for x in ts]
    if any(p.wait() for p in procs):
        raise SystemExit("a fold failed")
    table_report()
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def table_report():
    import env
    ref = np.load(HERE / "out" / "j1" / "cv5.npz")
    R = {}
    for f in range(5):
        z = np.load(OUT / "parts" / f"real_fold{f}.npz")
        R.update({k: z[k] for k in z.files})
    A = np.vstack([R[v] for v in env.ALL_VOLS]); B = np.vstack([ref[f"B|50|{v}"][:, :5] for v in env.ALL_VOLS])
    same = (A == B).all(1)
    np.savez_compressed(OUT / "real_table_cv5.npz", **R)
    print(f"REAL CODE (v4/ctrl.py, env.TableEp, cv5, all 40 volumes): {100 * A[:, 0].mean():.2f}% / {A[:, 1].mean():.3f} images, n={len(A)}; "
          f"J1 B: {100 * B[:, 0].mean():.2f}% / {B[:, 1].mean():.3f}; identical episodes (success, images, final position): {same.sum()}/{len(A)}", flush=True)


# ------------------------------------------------------------------------------------------------ official, 200 episodes
def official(nmax=None):
    import env
    import joblib
    from sem_fastgym.simulator import SEMSimulator
    V4 = load_mod("v4_ctrl", ROOT / "v4" / "ctrl.py")
    V4R = load_mod("v4_reorder_ctrl_d", ROOT / "v4_reorder" / "ctrl.py")          # form d exactly as committed
    rep = np.load(OUT / "cv5.npz")
    rng = np.random.default_rng(0)
    plan = []
    for vid in env.ALL_VOLS:
        st = env.table(vid).starts()
        for i in np.sort(rng.choice(len(st), 5, replace=False)):
            plan.append((vid, int(i), st[i]))
    plan = plan[:nmax] if nmax else plan
    print(f"{len(plan)} episodes x 2 forms, official simulator + table + replay. Estimate ~{len(plan) * 2 * 1.5 / 60:.0f} min "
          f"(about 1.5 s per official episode), plus model loading.", flush=True)
    t0 = time.time()
    ctls = {}
    for f in sorted({fold_of(v) for v, _, _ in plan}):
        tr = sorted(env.FOLDS[f]["train"])
        fd = V4R.CACHE / f"models_{V4.key(tr)}.joblib"
        if not fd.exists():
            raise SystemExit(f"{fd} missing: form d would train into v4_reorder/cache; stopping")
        ctls[f] = {"a": V4.make_controller(tr, verbose=False), "d": V4R.make_controller(tr, verbose=False)}
        print(f"  fold {f} models loaded ({time.time() - t0:.0f}s)", flush=True)
    rows, sims = [], {}
    for k, (vid, i, s) in enumerate(plan):
        f = fold_of(vid)
        if vid not in sims:
            sims = {vid: SEMSimulator(env.DATA, volume_ids=[vid], max_steps=50)}
        sim = sims[vid]
        line = []
        for form in ("a", "d"):
            ctl = ctls[f][form]
            sim.reset(volume_id=vid, start=tuple(int(c) for c in s))
            ep = env.OfficialEp(sim)
            try:
                ctl(ep)
            except env.Done:
                pass
            if not sim.done:
                sim.stop()
            fo = (99, 99, 99) if sim.outcome == "left_area" else tuple(int(c) for c in sim._pos_offset)
            o = (int(sim.outcome == "success"), int(sim.steps), *fo)
            tep = env.TableEp(env.table(vid), s, 50)
            run_ep(ctl, tep)
            ft = (99, 99, 99) if tep.outcome == "left_area" else tuple(int(c) for c in tep._abs)
            tb = (int(tep.outcome == "success"), int(tep.steps), *ft)
            rp = tuple(int(x) for x in rep[f"{form}|50|{vid}"][i, :5])
            rows.append((form, vid, i, *o, *tb, *rp))
            line.append(f"{form}: official {'ok' if o[0] else 'miss'} {o[1]} img, table {'same' if o == tb else 'DIFF'}, replay {'same' if tb == rp else 'DIFF'}")
        el = time.time() - t0
        print(f"[{k + 1}/{len(plan)}] {vid} start {tuple(int(c) for c in s)}: " + "; ".join(line)
              + f"   [{el:.0f}s elapsed, ~{el / (k + 1) * (len(plan) - k - 1):.0f}s left]", flush=True)
    R = np.array([r[3:] for r in rows], int); form = np.array([r[0] for r in rows])
    tag = "official" if not nmax else f"official_smoke{nmax}"
    np.savez_compressed(OUT / f"{tag}.npz", R=R, form=form, vol=np.array([r[1] for r in rows]), idx=np.array([r[2] for r in rows]),
                        cols=np.array("official ok,steps,f0,f1,f2 | table same 5 | replay same 5".split(" | ")))
    print("\nSUMMARY (official simulator vs env.TableEp vs replay; success, images, final position)")
    for fm in ("a", "d"):
        m = form == fm
        o, tb, rp = R[m, 0:5], R[m, 5:10], R[m, 10:15]
        print(f"  form {fm}: n={m.sum()}  official {100 * o[:, 0].mean():.1f}% / {o[:, 1].mean():.2f}   table {100 * tb[:, 0].mean():.1f}% / {tb[:, 1].mean():.2f}"
              f"   replay {100 * rp[:, 0].mean():.1f}% / {rp[:, 1].mean():.2f}   official==table {int((o == tb).all(1).sum())}/{m.sum()}   "
              f"table==replay {int((tb == rp).all(1).sum())}/{m.sum()}", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--n", type=int)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.table and a.report:
        return table_report()
    if a.table:
        return table_worker(a.fold) if a.fold is not None else table_all(a.threads)
    if a.official:
        return official(a.n)


if __name__ == "__main__":
    main()
