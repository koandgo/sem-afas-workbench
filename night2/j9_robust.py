"""J9: robustness of the real controller (v4/ctrl.py, walk_limit=None = the form J2 checked) to image changes a different
microscope session could bring.  Official SEM-FASTGym simulator, cv5 fold models (every episode out of sample), J2's
200 episodes (5 starts per volume, seed 0).  Only the images the controller sees are changed; models are untouched.

    python night2/j9_robust.py                    7 workers in parallel (volumes split across them), then the report
    python night2/j9_robust.py --n 2              smoke test: 2 volumes x 1 worker
    python night2/j9_robust.py --report           table from saved parts
    python night2/j9_robust.py --per 20 --conds ref,noise5,gain0.7     800-episode rerun of chosen conditions

The controller code is night2/j9_v4ctrl_snapshot.py, a byte copy of v4/ctrl.py taken at 04:15 (another chat was editing
v4/ctrl.py); walk_limit=None reproduces the J2 form exactly.  Direction models copied from Jess finish/cache into
night2/out/j9/cache (read only).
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
OUT = HERE / "out" / "j9"

RANGE = 255.0
CONDS = ["ref", "gain0.7", "gain1.3", "off-10", "off+10", "gamma0.8", "gamma1.25", "noise2", "noise5", "down2", "crop80"]
LABEL = {"ref": "unperturbed", "gain0.7": "gain x0.7", "gain1.3": "gain x1.3", "off-10": "offset -10%", "off+10": "offset +10%",
         "gamma0.8": "gamma 0.8", "gamma1.25": "gamma 1.25", "noise2": "noise sd 2%", "noise5": "noise sd 5%",
         "down2": "2x down + up", "crop80": "centre 80% crop + resize"}


def perturb(img, cond, rng):
    if cond == "ref":
        return img
    from skimage.transform import resize
    a = np.asarray(img, np.float32)
    h, w = a.shape
    if cond.startswith("gain"):
        a = a * float(cond[4:])
    elif cond.startswith("off"):
        a = a + float(cond[3:]) / 100 * RANGE
    elif cond.startswith("gamma"):
        a = RANGE * (np.clip(a, 0, RANGE) / RANGE) ** float(cond[5:])
    elif cond.startswith("noise"):
        a = a + rng.normal(0, float(cond[5:]) / 100 * RANGE, a.shape).astype(np.float32)
    elif cond == "down2":
        a = a[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2).mean((1, 3))     # 2x2 block mean
        a = resize(a, (h, w), order=1, mode="edge", anti_aliasing=False, preserve_range=True)
    elif cond == "crop80":
        ch, cw = int(round(0.8 * h)), int(round(0.8 * w))
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        a = resize(a[y0:y0 + ch, x0:x0 + cw], (h, w), order=1, mode="edge", anti_aliasing=False, preserve_range=True)
    else:
        raise ValueError(cond)
    return np.clip(np.rint(a), 0, RANGE).astype(np.uint8)        # back to the simulator's uint8 micrograph


class PertEp:
    """env.OfficialEp with every served image transformed before feature extraction."""

    def __init__(self, sim, cond, rng):
        from feat import extract
        self._sim, self._x, self._c, self._r = sim, extract, cond, rng
        self.max_steps = sim.max_steps
        self.mag, self.dac = sim.get_mag(), np.array(sim._dac_steps, float)
        self.feat = extract(perturb(sim.image, cond, rng))

    pos = property(lambda self: self._sim.rel_pos)
    steps = property(lambda self: self._sim.steps)
    steps_remaining = property(lambda self: self._sim.steps_remaining)
    done = property(lambda self: self._sim.done)

    def move_to(self, rz, rx, ry):
        import env
        if self._sim.done:
            raise env.Done
        img, done, _ = self._sim.move_to(rz, rx, ry)
        if done:
            raise env.Done
        self.feat = self._x(perturb(img, self._c, self._r))
        return self.feat

    def stop(self):
        self._sim.stop()


def plan_eps(per):
    import env
    rng = np.random.default_rng(0)
    plan = []
    for vid in env.ALL_VOLS:
        st = env.table(vid).starts()
        for i in np.sort(rng.choice(len(st), per, replace=False)):
            plan.append((vid, int(i), tuple(int(c) for c in st[i])))
    return plan


def load_ctrl_mod():
    for k in range(5):
        try:
            spec = importlib.util.spec_from_file_location("j9_v4ctrl", HERE / "j9_v4ctrl_snapshot.py")
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            m.LOOK["dir_all"].append(OUT / "cache")
            return m
        except Exception as e:                                   # pragma: no cover
            print(f"controller import failed ({e!r}); retry {k + 1}/5", flush=True)
            time.sleep(5)
    raise SystemExit("cannot import controller")


def worker(wid, nw, per, conds, nvol, tag):
    import env
    from sem_fastgym.simulator import SEMSimulator
    V4 = load_ctrl_mod()
    plan = plan_eps(per)
    vols = env.ALL_VOLS[wid::nw][: nvol or None]
    plan = [p for p in plan if p[0] in vols]
    t0 = time.time()
    ctls = {}
    rows = []
    total = len(plan) * len(conds)
    done = 0
    sim, simv = None, None
    for vid, i, s in plan:
        f = next(ff for ff in range(5) if vid in env.FOLDS[ff]["val"])
        if f not in ctls:
            tr = sorted(env.FOLDS[f]["train"])
            ctls[f] = V4.controller(V4.fit_models(tr, verbose=False), walk_limit=None)
        if simv != vid:
            sim, simv = SEMSimulator(env.DATA, volume_ids=[vid], max_steps=50), vid
        for ci, cond in enumerate(conds):
            rng = np.random.default_rng([env.ALL_VOLS.index(vid), i, ci, 9])
            sim.reset(volume_id=vid, start=s)
            ep = PertEp(sim, cond, rng)
            try:
                ctls[f](ep)
            except env.Done:
                pass
            if not sim.done:
                sim.stop()
            fo = (99, 99, 99) if sim.outcome == "left_area" else tuple(int(c) for c in sim._pos_offset)
            rows.append((cond, vid, i, int(sim.outcome == "success"), int(sim.steps), *fo))
            done += 1
        el = time.time() - t0
        print(f"[w{wid}] {vid} start {i}: " + " ".join(f"{c}:{'ok' if r[3] else 'x'}{r[4]}" for c, r in zip(conds, rows[-len(conds):]))
              + f"  [{done}/{total} episodes, {el:.0f}s elapsed, ~{el / done * (total - done):.0f}s left]", flush=True)
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "parts" / f"{tag}_w{wid}.npz", cond=np.array([r[0] for r in rows]), vol=np.array([r[1] for r in rows]),
             idx=np.array([r[2] for r in rows]), R=np.array([r[3:] for r in rows], int))
    print(f"[w{wid}] done {time.time() - t0:.0f}s", flush=True)


def load_parts(tag):
    C, V, I, R = [], [], [], []
    for f in sorted((OUT / "parts").glob(f"{tag}_w*.npz")):
        z = np.load(f)
        C += list(z["cond"]); V += list(z["vol"]); I += list(z["idx"]); R.append(z["R"])
    return np.array(C), np.array(V), np.array(I), np.vstack(R)


def boot(dv, nv, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(dv), (n, len(dv)))
    b = dv[idx].sum(1) / nv[idx].sum(1)
    return dv.sum() / nv.sum(), *np.percentile(b, [2.5, 97.5])


def report(tag):
    C, V, I, R = load_parts(tag)
    conds = [c for c in CONDS if c in set(C)]
    key = lambda m: {(v, i): r for v, i, r in zip(V[m], I[m], R[m])}
    ref = key(C == "ref")
    eps = sorted(ref)
    vols = sorted({v for v, _ in eps})
    lines = [f"| perturbation | exact | mean images | within 1 step | change in exact vs unperturbed (points, 95% CI) | change in images |",
             "|---|---|---|---|---|---|"]
    extra = []
    for c in conds:
        d = key(C == c)
        A = np.array([d[e] for e in eps]); B = np.array([ref[e] for e in eps])
        w1 = (np.abs(A[:, 2:5]).max(1) <= 1).mean()
        row = f"| {LABEL[c]} | {100 * A[:, 0].mean():.1f}% | {A[:, 1].mean():.2f} | {100 * w1:.1f}% |"
        if c == "ref":
            row += " (reference) | |"
        else:
            vv = np.array([v for v, _ in eps])
            nv = np.array([(vv == v).sum() for v in vols], float)
            ds = np.array([(A[vv == v, 0] - B[vv == v, 0]).sum() for v in vols], float)
            di = np.array([(A[vv == v, 1] - B[vv == v, 1]).sum() for v in vols], float)
            e, lo, hi = boot(ds, nv); ei, li, hi2 = boot(di, nv, seed=1)
            pv = sorted(((A[vv == v, 0].mean() - B[vv == v, 0].mean(), v) for v in vols))
            row += f" {100 * e:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f}) | {ei:+.2f} ({li:+.2f} to {hi2:+.2f}) |"
            extra.append(f"{LABEL[c]}: episodes changed {int((A[:, 0] != B[:, 0]).sum())} (lost {int(((B[:, 0] == 1) & (A[:, 0] == 0)).sum())}, "
                         f"gained {int(((B[:, 0] == 0) & (A[:, 0] == 1)).sum())}); volumes losing: "
                         + (", ".join(f"{v} {100 * x:+.0f}" for x, v in pv if x < 0) or "none"))
        lines.append(row)
    txt = f"n = {len(eps)} episodes ({len(vols)} volumes) per row\n\n" + "\n".join(lines) + "\n\n" + "\n".join(f"- {x}" for x in extra)
    print(txt, flush=True)
    (OUT / f"table_{tag}.md").write_text(txt + "\n")
    np.savez_compressed(OUT / f"{tag}.npz", cond=C, vol=V, idx=I, R=R, cols=np.array(["success", "steps", "f0", "f1", "f2"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int)
    ap.add_argument("--nw", type=int, default=7)
    ap.add_argument("--per", type=int, default=5)
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--n", type=int, default=0, help="smoke: volumes per worker")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    conds = a.conds.split(",")
    tag = f"p{a.per}" + ("" if a.conds == ",".join(CONDS) else "_" + "_".join(conds)) + (f"_smoke{a.n}" if a.n else "")
    if a.report:
        return report(tag)
    if a.worker is not None:
        return worker(a.worker, a.nw, a.per, conds, a.n, tag)
    nw = 1 if a.n else a.nw
    n_ep = 40 * a.per * len(conds) if not a.n else a.n * a.per * len(conds)
    print(f"{n_ep} official episodes ({len(conds)} conditions), {nw} workers x 1 thread. "
          f"Estimate ~{n_ep * 2.0 / nw / 60:.0f} min at ~2 s per episode per worker, plus model loading.", flush=True)
    t0 = time.time()
    envv = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    args = ["--nw", str(nw), "--per", str(a.per), "--conds", a.conds, "--n", str(a.n)]
    procs = [subprocess.Popen([sys.executable, "-u", __file__, "--worker", str(w), *args], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, env=envv) for w in range(nw)]

    def pump(p):
        for line in p.stdout:
            print(line.rstrip(), flush=True)
    ts = [threading.Thread(target=pump, args=(p,)) for p in procs]
    [x.start() for x in ts]; [x.join() for x in ts]
    if any(p.wait() for p in procs):
        raise SystemExit("a worker failed")
    report(tag)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
