"""J6a: v4/ctrl.py with the walk limit (default R = 3) as real code, against the replay, and on the official simulator.

    python night2/j6a_realcode.py --table                 10 processes (5 cv5 folds x walk_limit None / 3), 1 thread each:
                                                           v4/ctrl.py through env.TableEp on every start of all 40 volumes.
                                                           None is compared with J1's B (night2/out/j1/cv5.npz), 3 with J4's
                                                           ref_R3 (night2/out/j4/cv5.npz), episode by episode
    python night2/j6a_realcode.py --table --fold 0 --wl 3 one worker
    python night2/j6a_realcode.py --table --report        totals and identical-episode counts from the saved parts
    python night2/j6a_realcode.py --official [--n 5]      the 200 episodes J2 used (5 starts per volume, seed 0), walk_limit 3:
                                                           official simulator vs env.TableEp vs J4's replay

cv5 models only (each volume scored by the fold that holds it out).  Compared columns: success, images, final position.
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
OUT = HERE / "out" / "j6"
REF = {"None": (HERE / "out" / "j1" / "cv5.npz", "B"), "3": (HERE / "out" / "j4" / "cv5.npz", "ref_R3"),
       "fast3": (HERE / "out" / "j6" / "inputs" / "p3_cv5.npz", "C_R3"), "fastNone": (HERE / "out" / "j6" / "inputs" / "p3_cv5.npz", "C")}
FAST = os.environ.get("J6_FAST") == "1"           # --fast: v4/ctrl_fast.py (policy C) against P3's C episodes


def rkey(wl):
    return ("fast" + wl) if FAST else wl


def make_ctl(tr, wl):
    if FAST:
        return load_mod("v4_ctrl_fast", ROOT / "v4" / "ctrl_fast.py").make_controller(tr, verbose=True, walk_limit=wl)
    return load_mod("v4_ctrl", ROOT / "v4" / "ctrl.py").make_controller(tr, verbose=True, walk_limit=wl)


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def wl_val(s):
    return None if s == "None" else int(s)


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


def table_worker(fold, wl):
    import env
    t0 = time.time()
    tr, va = sorted(env.FOLDS[fold]["train"]), sorted(env.FOLDS[fold]["val"])
    ctl = make_ctl(tr, wl_val(wl))
    f, kk = REF[rkey(wl)]
    ref = np.load(f)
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
        r = ref[f"{kk}|50|{vid}"][:, :5]
        same = (a == r).all(1)
        nsame += int(same.sum()); done += len(a)
        el = time.time() - t0
        print(f"[fold {fold} wl {wl}] {vid}: real {100 * a[:, 0].mean():5.1f}% / {a[:, 1].mean():5.2f}; replay {kk} "
              f"{100 * r[:, 0].mean():5.1f}% / {r[:, 1].mean():5.2f}; {int(same.sum())}/{len(a)} identical "
              f"[{done}/{total}, {el:.0f}s elapsed, ~{el / done * (total - done):.0f}s left]", flush=True)
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "parts" / f"real_wl{wl}{'_fast' if FAST else ''}_fold{fold}.npz", **res)
    print(f"[fold {fold} wl {wl}] done: {nsame}/{total} identical; {time.time() - t0:.0f}s", flush=True)


def table_all():
    t0 = time.time()
    print("10 workers (5 folds x walk_limit None/3), 1 thread each. Estimate 12-18 min (J2: ~10 min per form at 2 threads).", flush=True)
    envv = dict(os.environ, OMP_NUM_THREADS="1")
    procs = [subprocess.Popen([sys.executable, "-u", __file__, "--table", "--fold", str(f), "--wl", wl] + (["--fast"] if FAST else []), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, env=envv) for wl in (("3",) if FAST else ("3", "None")) for f in range(5)]

    def pump(p):
        for line in p.stdout:
            print(f"{line.rstrip()}   ({time.time() - t0:.0f}s total)", flush=True)
    ts = [threading.Thread(target=pump, args=(p,)) for p in procs]
    [x.start() for x in ts]; [x.join() for x in ts]
    if any(p.wait() for p in procs):
        raise SystemExit("a worker failed")
    table_report()
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def table_report():
    import env
    for wl in ("None", "3"):
        f, kk = REF[rkey(wl)]
        if FAST and wl == "None":
            continue
        ref = np.load(f)
        R = {}
        for fo in range(5):
            p = OUT / "parts" / f"real_wl{wl}{'_fast' if FAST else ''}_fold{fo}.npz"
            if p.exists():
                z = np.load(p); R.update({k: z[k] for k in z.files})
        if len(R) < 40:
            print(f"walk_limit {wl}: only {len(R)} volumes so far"); continue
        A = np.vstack([R[v] for v in env.ALL_VOLS]); B = np.vstack([ref[f"{kk}|50|{v}"][:, :5] for v in env.ALL_VOLS])
        same = (A == B).all(1)
        np.savez_compressed(OUT / f"real_table_cv5_wl{wl}{'_fast' if FAST else ''}.npz", **R)
        print(f"REAL CODE {'FAST (v4/ctrl_fast.py) ' if FAST else ''}walk_limit={wl} (v4/ctrl.py, env.TableEp, cv5, all 40): {100 * A[:, 0].mean():.2f}% / {A[:, 1].mean():.3f} images, "
              f"n={len(A)}; replay {kk}: {100 * B[:, 0].mean():.2f}% / {B[:, 1].mean():.3f}; identical episodes: {same.sum()}/{len(A)}", flush=True)
        if not same.all():
            vs = [v for v in env.ALL_VOLS if not (R[v] == ref[f"{kk}|50|{v}"][:, :5]).all(1).all()]
            print(f"   differing volumes: {vs}", flush=True)


def official(nmax=None, wl=3):
    import env
    from sem_fastgym.simulator import SEMSimulator
    rep = np.load(REF[rkey(str(wl))][0]); kk = REF[rkey(str(wl))][1]
    rng = np.random.default_rng(0)
    plan = []
    for vid in env.ALL_VOLS:                       # identical draw to night2/j2_realcode.py --official
        st = env.table(vid).starts()
        for i in np.sort(rng.choice(len(st), 5, replace=False)):
            plan.append((vid, int(i), st[i]))
    plan = plan[:nmax] if nmax else plan
    print(f"{len(plan)} episodes, walk_limit {wl}, official + table + replay. Estimate ~{len(plan) * 1.5 / 60:.0f} min + model loading.", flush=True)
    t0 = time.time()
    ctls = {}
    for f in sorted({fold_of(v) for v, _, _ in plan}):
        ctls[f] = make_ctl(sorted(env.FOLDS[f]["train"]), wl)
        print(f"  fold {f} models loaded ({time.time() - t0:.0f}s)", flush=True)
    rows, sims = [], {}
    for k, (vid, i, s) in enumerate(plan):
        ctl = ctls[fold_of(vid)]
        if vid not in sims:
            sims = {vid: SEMSimulator(env.DATA, volume_ids=[vid], max_steps=50)}
        sim = sims[vid]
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
        rp = tuple(int(x) for x in rep[f"{kk}|50|{vid}"][i, :5])
        rows.append((vid, i, *o, *tb, *rp))
        el = time.time() - t0
        print(f"[{k + 1}/{len(plan)}] {vid} start {tuple(int(c) for c in s)}: official {'ok' if o[0] else 'miss'} {o[1]} img, "
              f"table {'same' if o == tb else 'DIFF'}, replay {'same' if tb == rp else 'DIFF'}   "
              f"[{el:.0f}s elapsed, ~{el / (k + 1) * (len(plan) - k - 1):.0f}s left]", flush=True)
    R = np.array([r[2:] for r in rows], int)
    tag = ("official_fast_wl3" if FAST else "official_wl3") + (f"_smoke{nmax}" if nmax else "")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{tag}.npz", R=R, vol=np.array([r[0] for r in rows]), idx=np.array([r[1] for r in rows]),
                        cols=np.array(["official ok,steps,f0,f1,f2", "table same 5", "replay same 5"]))
    o, tb, rp = R[:, 0:5], R[:, 5:10], R[:, 10:15]
    print(f"\nSUMMARY walk_limit {wl}: n={len(R)}  official {100 * o[:, 0].mean():.1f}% / {o[:, 1].mean():.2f}   table "
          f"{100 * tb[:, 0].mean():.1f}% / {tb[:, 1].mean():.2f}   replay {100 * rp[:, 0].mean():.1f}% / {rp[:, 1].mean():.2f}   "
          f"official==table {int((o == tb).all(1).sum())}/{len(R)}   table==replay {int((tb == rp).all(1).sum())}/{len(R)}", flush=True)
    j2 = HERE / "out" / "j2" / "official.npz"
    if j2.exists() and not nmax and not FAST:
        z = np.load(j2); a = z["R"][z["form"] == "a"][:, :5]
        print(f"  vs J2 form a (no walk limit) on the same 200: {int((a != o).any(1).sum())} episodes differ; "
              f"J2 a {100 * a[:, 0].mean():.1f}% / {a[:, 1].mean():.2f}", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--wl", default="3")
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--n", type=int)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--fast", action="store_true", help="v4/ctrl_fast.py (policy C) against P3's C_R3 episodes")
    a = ap.parse_args()
    if a.fast:
        os.environ["J6_FAST"] = "1"; globals()["FAST"] = True
    if a.table and a.report:
        return table_report()
    if a.table:
        return table_worker(a.fold, a.wl) if a.fold is not None else table_all()
    if a.official:
        return official(a.n)


if __name__ == "__main__":
    main()
