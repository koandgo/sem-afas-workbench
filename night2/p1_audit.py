"""P1: image audit of the finish.  Where does every image of an episode go, and is any image spent that the step-counting
rules do not require?

    python night2/p1_audit.py                 5 folds as 5 parallel processes, 1 thread each (about 10-15 min here)
    python night2/p1_audit.py --fold 0        one fold (worker)
    python night2/p1_audit.py --report        tables from the saved results (seconds)
    python night2/p1_audit.py --official 12   official-simulator count check on N episodes (v3_clean, fold 0)

Inputs (copied from Jess, read only): night2/out/p1/dump/<vol>.npz (= finish/dump, fc01: starts s, jump prediction u,
ranker probability P per table row x direction) and night2/out/p1/cache/dir_all_<key>.joblib (= finish/cache, fc02's
direction models, cv5).  v3_clean's own cached models are used for the real-code runs.

Four evaluators, all cv5, every start of all 40 volumes:
  real_v3     v3_clean/ctrl.py through env.TableEp (move log recorded by a subclass of TableEp)
  real_ro     v4_reorder/ctrl.py's episode code with PHI disabled, v3_clean's ranker and fc02's dir_all models
              (= the reorder replay as real code)
  rep_v3      copy of finish/fc02_skip.simulate(order="v3") with an image ledger
  rep_ro      copy of finish/fc02_skip.simulate(order="model", tau=0) with an image ledger (reference 87.2% / 16.55)
The ledger tags every image: start, probe, landing, accepted check, rejected check, left-area check, final return; and
every comparison made from a stored image (free).  The charged positions are compared move by move with the real code.
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "v3_clean")); sys.path.insert(0, str(ROOT / "finish"))
OUT = HERE / "out" / "p1"
DUMP, CACHE = OUT / "dump", OUT / "cache"
E = np.eye(3, dtype=int)
DIRS = np.array([sg * E[ax] for ax in range(3) for sg in (1, -1)])
LV, ND = 133, 134
DAYS = [(1, 7, "03-29"), (8, 13, "04-03"), (14, 15, "08-24"), (16, 17, "08-27"), (18, 24, "10-08"), (25, 31, "10-29"), (32, 40, "10-31")]
CHOOSING = ("03-29", "08-24", "10-08", "10-31")
CATS = ["start", "probe", "landing", "acc", "rej", "left", "ret"]


def say(msg, t0):
    print(f"{msg}  ({time.time() - t0:.0f}s)", flush=True)


def key(vols):
    import hashlib
    return hashlib.md5(",".join(sorted(vols)).encode()).hexdigest()[:10]


# ------------------------------------------------------------------------------------------------ instrumented replay
def simulate_ledger(t, s, u, P, models, order, tau=0.0, pthr=0.2, max_steps=50, return_each=False):
    """finish/fc02_skip.simulate (order "v3" or "model", no xform/zfirst/init/phi) with an image ledger.
    return_each=True: hypothetical controller that moves back to B after every rejected check (to price that habit).
    Returns dict of per-episode arrays and the list of charged positions per episode."""
    import ctrl as C
    from fc02_skip import keep
    lv, F = t.F[:, LV], t.F
    n_ep = len(s)
    b = [tuple(s[i] - np.rint(u[i]).astype(int)) for i in range(n_ep)]
    land = [q for q in b]
    pre = [{tuple(s[i])} | {tuple(s[i] + p) for p in C.CROSS} for i in range(n_ep)]     # start + probes
    seen = [set(q) for q in pre]
    moves = [[tuple(s[i] + p) for p in C.CROSS] for i in range(n_ep)]
    n = np.full(n_ep, 7)
    cnt = {c: np.zeros(n_ep, int) for c in CATS}
    cnt["start"][:] = 1; cnt["probe"][:] = 6
    free_acc, free_rej, skip_old = np.zeros(n_ep, int), np.zeros(n_ep, int), np.zeros(n_ep, int)
    paid_seen = np.zeros(n_ep, int)                 # charged check at a position imaged earlier (should stay 0)
    land_free = np.zeros(n_ep, int)
    rej_at_final = np.zeros(n_ep, int)              # charged rejected checks made while B was the final B
    path = [[q] for q in b]
    here = list(b)
    hint = [(-u[i]) - (np.array(b[i]) - s[i]) for i in range(n_ep)]
    rej = [set() for _ in range(n_ep)]
    rej_by = [dict() for _ in range(n_ep)]          # rejected position -> B it was rejected against
    first = np.ones(n_ep, bool)
    dead = np.zeros(n_ep, bool)
    act = []
    for i in range(n_ep):
        if b[i] not in seen[i]:
            n[i] += 1; seen[i].add(b[i]); here[i] = b[i]; cnt["landing"][i] = 1; moves[i].append(b[i])
        else:
            land_free[i] = 1
            here[i] = tuple(s[i] + C.CROSS[-1])     # (fc02 sets here = b; only matters if no check is ever charged)
        if t.in_area([b[i]])[0]:
            act.append(i)
        else:
            dead[i] = True
    row = lambda p: t.rows([p])[0]

    def charge(i, p):
        if p in seen[i]:
            paid_seen[i] += 1
        if return_each and here[i] != b[i]:
            n[i] += 1; cnt["ret"][i] += 1; moves[i].append(b[i]); here[i] = b[i]     # habit: go back to B first
        n[i] += 1; seen[i].add(p); here[i] = p; moves[i].append(p)

    def test(i, d, p, paid):
        rb, rp = row(b[i]), row(p)
        if lv[rp] > lv[rb] and P[rb, d] > pthr:
            rej[i].add(b[i]); rej_by[i][b[i]] = p; hint[i] = hint[i] - DIRS[d]; b[i] = p; path[i].append(p)
            if paid:
                cnt["acc"][i] += 1
            else:
                free_acc[i] += 1
        else:
            rej[i].add(p); rej_by[i][p] = b[i]
            if paid:
                cnt["rej"][i] += 1
            else:
                free_rej[i] += 1

    while act:
        X = np.full((len(act), 6, ND), np.nan, np.float32)
        cand = []
        for k, i in enumerate(act):
            fb = F[row(b[i]), :ND]
            c = []
            for d in range(6):
                p = tuple(np.array(b[i]) + DIRS[d])
                if p in seen[i] and t.in_area([p])[0]:
                    X[k, d] = F[row(p), :ND] - fb
                if p not in rej[i]:
                    c.append((d, p))
            cand.append(c)
        need = [k for k, i in enumerate(act) if cand[k] and not first[i] and not any(p in seen[i] for _, p in cand[k])]
        Q = np.zeros((len(act), 6))
        if order == "model" and need:
            xx = X[need].reshape(len(need), 6 * ND)
            for d in range(6):
                Q[need, d] = models[d].predict_proba(xx[:, keep(d)])[:, 1]
        nxt = []
        for k, i in enumerate(act):
            c = cand[k]
            if not c or max_steps - n[i] <= 1:
                continue
            if order == "v3":
                h = hint[i]
                pref = [2 * ax + (0 if h[ax] >= 0 else 1) for ax in np.argsort(-np.abs(h))]
                cd = dict(c)
                d = next(q for q in pref + [q ^ 1 for q in pref] if q in cd)
                p = cd[d]
                paid = p not in seen[i]
            else:
                free = [(d, p) for d, p in c if p in seen[i]]
                if free:
                    d, p = free[0]; paid = False
                elif first[i]:
                    h = hint[i]
                    d, p = max(c, key=lambda q: abs(h[q[0] // 2]) + (10 if (h[q[0] // 2] >= 0) == (q[0] % 2 == 0) else 0))
                    first[i] = False; paid = True
                else:
                    d, p = max(c, key=lambda q: Q[k, q[0]])
                    if Q[k, d] < tau:
                        continue
                    paid = True
            if paid:
                if return_each and max_steps - n[i] <= 2 and here[i] != b[i]:
                    continue                         # habit needs two images for the next check
                charge(i, p)
                if not t.in_area([p])[0]:
                    cnt["left"][i] += 1; dead[i] = True; continue
            test(i, d, p, paid); nxt.append(i)
        act = nxt
    ok = np.zeros(n_ep, int); fin = np.full((n_ep, 3), 99, int)
    for i in range(n_ep):
        if dead[i]:
            continue
        if here[i] != b[i]:
            n[i] += 1; cnt["ret"][i] += 1; moves[i].append(b[i])
        ok[i] = int(b[i] == (0, 0, 0)); fin[i] = b[i]
        rej_at_final[i] = sum(1 for q, bb in rej_by[i].items() if bb == b[i] and q not in pre[i] and q != land[i])
    # floors (same landing): walk = one image per step on a shortest path from the landing; path = the controller's own
    # accepted moves only; confirm = path + every neighbour of the final B not imaged as start/probe/path, + 1 return
    l1 = np.array([np.abs(np.array(q)).sum() for q in land])
    walk = 7 + (1 - land_free) + l1
    pathf = 7 + (1 - land_free) + cnt["acc"]
    conf = pathf.copy()
    for i in range(n_ep):
        if dead[i]:
            continue
        known = pre[i] | set(path[i])
        m = sum(1 for d in range(6) if tuple(np.array(b[i]) + DIRS[d]) not in known)
        conf[i] += m + (1 if m else 0)
    out = dict(ok=ok, n=n, fin=fin, l1=l1, land_free=land_free, free_acc=free_acc, free_rej=free_rej, paid_seen=paid_seen,
               rej_at_final=rej_at_final, walk=walk, pathf=pathf, conf=conf, dead=dead.astype(int))
    out.update({f"c_{c}": v for c, v in cnt.items()})
    return out, moves


# ------------------------------------------------------------------------------------------------ real code with a move log
def log_ep_class():
    import env

    class LogEp(env.TableEp):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.log = []

        def move_to(self, rz, rx, ry):
            self.log.append((self._start[0] + int(rz), self._start[1] + int(rx), self._start[2] + int(ry)))
            return super().move_to(rz, rx, ry)
    return LogEp


def run_real(ctrl, t, starts, LogEp):
    import env
    ok, n, mv = np.zeros(len(starts), int), np.zeros(len(starts), int), []
    for j, s in enumerate(starts):
        ep = LogEp(t, s, 50)
        try:
            ctrl(ep)
        except env.Done:
            pass
        ep.stop()
        ok[j], n[j] = int(ep.outcome == "success"), ep.steps
        mv.append(ep.log)
    return ok, n, mv


def worker(fold, skip_real=False):
    import joblib
    import env
    import ctrl as C
    t0 = time.time()
    va, tr = list(env.FOLDS[fold]["val"]), list(env.FOLDS[fold]["train"])
    dirs = joblib.load(CACHE / f"dir_all_{key(tr)}.joblib")
    m3 = C.fit_models(tr, verbose=False)
    ctrl_v3 = C.controller(m3)
    import importlib.util
    spec = importlib.util.spec_from_file_location("v4r", ROOT / "v4_reorder" / "ctrl.py")
    V4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(V4)
    V4.PHI = 2.0                                     # confident override off: reorder only
    ctrl_ro = V4.controller({"jump": m3["jump"], "rank": m3["rank"], "dirs": dirs})
    LogEp = log_ep_class()
    res = {}
    tot_ep = sum(len(env.table(v).starts()) for v in va); done = 0
    for j, vid in enumerate(va):
        t = env.table(vid)
        z = np.load(DUMP / f"{vid}.npz")
        s, u, P = z["s"], z["u"], z["P"]
        assert int(z["fold"]) == fold and (s == t.starts()).all()
        mv = {}
        for tag, order, re in (("rep_v3", "v3", False), ("rep_ro", "model", False), ("rep_ro_ret", "model", True)):
            o, mv[tag] = simulate_ledger(t, s, u, P, dirs, order, return_each=re)
            for k_, v_ in o.items():
                res[f"{vid}|{tag}|{k_}"] = v_
        msg = f"rep_ro {100 * res[f'{vid}|rep_ro|ok'].mean():5.1f}% / {res[f'{vid}|rep_ro|n'].mean():5.2f}"
        if not skip_real:
            for tag, ctl, ref in (("real_v3", ctrl_v3, "rep_v3"), ("real_ro", ctrl_ro, "rep_ro")):
                ok, n, mvr = run_real(ctl, t, s, LogEp)
                res[f"{vid}|{tag}|ok"], res[f"{vid}|{tag}|n"] = ok, n
                res[f"{vid}|{tag}|same_moves"] = np.array([list(map(tuple, a)) == list(map(tuple, b_)) for a, b_ in zip(mvr, mv[ref])], int)
            msg += (f"; real_ro {100 * res[f'{vid}|real_ro|ok'].mean():5.1f}% / {res[f'{vid}|real_ro|n'].mean():5.2f}"
                    f", moves identical to replay: v3 {100 * res[f'{vid}|real_v3|same_moves'].mean():.1f}%  ro {100 * res[f'{vid}|real_ro|same_moves'].mean():.1f}%")
        done += len(s)
        el = time.time() - t0
        say(f"[fold {fold}] volume {j + 1}/{len(va)} {vid} (n={len(s)}): {msg}; ~{el / done * (tot_ep - done):.0f}s left", t0)
    np.savez(OUT / f"p1_fold{fold}.npz", **res)


# ------------------------------------------------------------------------------------------------ report
def load():
    R = {}
    for f in range(5):
        z = np.load(OUT / f"p1_fold{f}.npz")
        for k in z.files:
            vid, tag, what = k.split("|")
            R.setdefault(tag, {}).setdefault(vid, {})[what] = z[k]
    return R


def cat(V, what, vols=None):
    return np.concatenate([V[v][what] for v in (vols or sorted(V))])


def summary(V, vols=None):
    ok, n, fin = cat(V, "ok", vols), cat(V, "n", vols), cat(V, "fin", vols)
    ch = np.abs(fin).max(1)
    d = dict(exact=100 * ok.mean(), mean=n.mean(), p90=np.percentile(n, 90), w1=100 * (ch <= 1).mean(), w2=100 * (ch <= 2).mean())
    for B in (10, 12, 15, 20, 25):
        d[f"b{B}"] = 100 * (ok & (n <= B)).mean()
    return d


def boot(Va, Vb, what="ok", nb=2000, seed=0):
    vols = sorted(Va)
    na = np.array([len(Va[v]["ok"]) for v in vols], float)
    da = np.array([Va[v][what].sum() - Vb[v][what].sum() for v in vols], float)
    idx = np.random.default_rng(seed).integers(0, len(vols), (nb, len(vols)))
    bs = da[idx].sum(1) / na[idx].sum(1)
    return da.sum() / na.sum(), *np.percentile(bs, [2.5, 97.5])


def report():
    R = load()
    vols = sorted(R["rep_ro"])
    raster = [v for v in vols if int(v[-2:]) <= 13]; outward = [v for v in vols if int(v[-2:]) >= 14]
    choose = [v for v in vols if any(a <= int(v[-2:]) <= b and nm in CHOOSING for a, b, nm in DAYS)]
    L = []
    pr = lambda x="": (print(x), L.append(x))
    pr("## Headline (cv5, all 40 volumes, 25,346 starts)\n")
    pr("| Evaluator | exact | mean images | p90 | within 1 | within 2 | <=10 | <=12 | <=15 | <=20 | <=25 |")
    pr("|---|---|---|---|---|---|---|---|---|---|---|")
    for tag in ("real_v3", "rep_v3", "real_ro", "rep_ro"):
        if tag not in R:
            continue
        if "fin" not in R[tag][vols[0]]:
            for v in vols:
                R[tag][v]["fin"] = R["rep_" + tag[5:]][v]["fin"]          # final positions from the replay (moves identical)
        d = summary(R[tag])
        pr(f"| {tag} | {d['exact']:.2f}% | {d['mean']:.3f} | {d['p90']:.0f} | {d['w1']:.1f}% | {d['w2']:.1f}% | "
           + " | ".join(f"{d[f'b{B}']:.1f}%" for B in (10, 12, 15, 20, 25)) + " |")
    pr("\nBudget columns: success with at most that many images, read off the 50-image run (truncation, a lower bound of a rerun).")
    for tag in ("real_v3", "real_ro"):
        if tag in R:
            ref = "rep_" + tag[5:]
            sm = cat(R[tag], "same_moves").mean()
            dn = np.abs(cat(R[tag], "n") - cat(R[ref], "n")).sum(); do = np.abs(cat(R[tag], "ok") - cat(R[ref], "ok")).sum()
            pr(f"- {tag} vs {ref}: charged positions identical move by move in {100 * sm:.2f}% of episodes; "
               f"episodes with different image count {int((cat(R[tag], 'n') != cat(R[ref], 'n')).sum())}, different outcome {int(do)}")
    pr("\n## Images by purpose (mean per episode; share of episodes with at least one)\n")
    pr("| Part | " + " | ".join(t_ for t_ in ("rep_v3", "rep_ro")) + " |")
    pr("|---|---|---|")
    for c in CATS:
        row = []
        for tag in ("rep_v3", "rep_ro"):
            x = cat(R[tag], f"c_{c}")
            row.append(f"{x.mean():.3f} ({100 * (x > 0).mean():.1f}%)")
        pr(f"| {c} | " + " | ".join(row) + " |")
    for tag in ("rep_v3", "rep_ro"):
        V = R[tag]
        tot = sum(cat(V, f"c_{c}") for c in CATS)
        assert (tot == cat(V, "n")).all(), "ledger does not add up"
    pr("| total | " + " | ".join(f"{cat(R[t_], 'n').mean():.3f}" for t_ in ("rep_v3", "rep_ro")) + " |")
    pr("\nLedger adds up to the image count in every episode (checked).")
    pr("\n## By landing distance (rep_ro; L1 steps from landing to optimum)\n")
    pr("| Landing | share | images | acc | rej | ret | exact | floor walk | floor path | floor confirm |")
    pr("|---|---|---|---|---|---|---|---|---|---|")
    V = R["rep_ro"]; l1 = cat(V, "l1")
    for nm, m in (("exact", l1 == 0), ("1 off", l1 == 1), ("2 off", l1 == 2), ("3+ off", l1 >= 3), ("all", l1 >= 0)):
        pr(f"| {nm} | {100 * m.mean():.1f}% | {cat(V, 'n')[m].mean():.2f} | {cat(V, 'c_acc')[m].mean():.2f} | {cat(V, 'c_rej')[m].mean():.2f} | "
           f"{cat(V, 'c_ret')[m].mean():.2f} | {100 * cat(V, 'ok')[m].mean():.1f}% | {cat(V, 'walk')[m].mean():.2f} | {cat(V, 'pathf')[m].mean():.2f} | {cat(V, 'conf')[m].mean():.2f} |")
    pr("\n## Free comparisons and repeats\n")
    for tag in ("rep_v3", "rep_ro"):
        V = R[tag]
        fa, fr, ps, lf = cat(V, "free_acc"), cat(V, "free_rej"), cat(V, "paid_seen"), cat(V, "land_free")
        pr(f"- {tag}: landing on an already imaged position {100 * lf.mean():.2f}% of episodes (not charged); "
           f"neighbour compared from a stored image (start or probe): {(fa + fr).mean():.3f} per episode, in {100 * ((fa + fr) > 0).mean():.1f}% of episodes "
           f"({fa.sum()} led to a move); charged images at an already imaged position other than the final return: {ps.sum()}")
    V, W = R["rep_ro"], R["rep_ro_ret"]
    pr(f"\n- Hypothetical 'return to B after every rejected check': {cat(W, 'n').mean():.2f} images, {100 * cat(W, 'ok').mean():.2f}% exact "
       f"(+{cat(W, 'n').mean() - cat(V, 'n').mean():.2f} images vs rep_ro).")
    pr(f"- Final return charged in {100 * (cat(V, 'c_ret') > 0).mean():.1f}% of episodes (rep_ro); it is required: stop() scores the position the microscope is at.")
    pr("\n## Splits (rep_ro)\n")
    for nm, vs in (("raster vol_01-13", raster), ("outward vol_14-40", outward), ("choosing days", choose)):
        d = summary(R["rep_ro"], vs); e = summary(R["rep_v3"], vs)
        pr(f"- {nm}: reorder {d['exact']:.1f}% / {d['mean']:.2f} (p90 {d['p90']:.0f}); v3 {e['exact']:.1f}% / {e['mean']:.2f}")
    (OUT / "report_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------ official simulator
def official(nep):
    import env
    import ctrl as C
    from sem_fastgym.simulator import SEMSimulator
    t0 = time.time()
    tr = list(env.FOLDS[0]["train"]); va = list(env.FOLDS[0]["val"])
    import joblib, importlib.util
    m3 = C.fit_models(tr, verbose=False)
    spec = importlib.util.spec_from_file_location("v4r", ROOT / "v4_reorder" / "ctrl.py")
    V4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(V4)
    V4.PHI = 2.0
    ctls = {"v3_clean": C.controller(m3),
            "reorder": V4.controller({"jump": m3["jump"], "rank": m3["rank"], "dirs": joblib.load(CACHE / f"dir_all_{key(tr)}.joblib")})}
    LogEp = log_ep_class()
    rng = np.random.default_rng(0)
    plan = []
    for k in range(nep):
        v = va[k % len(va)]
        st = env.table(v).starts()
        plan.append((v, st[rng.integers(len(st))]))
    agree, tot = 0, 0
    for k, (v, s) in enumerate(plan):
      for name, ctl in ctls.items():
        sim = SEMSimulator(env.DATA, volume_ids=[v], max_steps=50)
        sim.reset(volume_id=v, start=tuple(int(c) for c in s))
        ep = env.OfficialEp(sim)
        try:
            ctl(ep)
        except env.Done:
            pass
        if not sim.done:
            sim.stop()
        tep = LogEp(env.table(v), s, 50)
        try:
            ctl(tep)
        except env.Done:
            pass
        tep.stop()
        same = sim.steps == tep.steps and sim.outcome == tep.outcome
        agree += same; tot += 1
        el = time.time() - t0
        say(f"[official {k + 1}/{nep}] {name} {v} start {tuple(int(c) for c in s)}: official {sim.outcome} {sim.steps} images; "
            f"table {tep.outcome} {tep.steps}; {'same' if same else 'DIFFERENT'}; ~{el / (k + 1) * (nep - k - 1):.0f}s left", t0)
    say(f"official simulator vs table: {agree}/{tot} episodes with the same outcome and image count", t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--official", type=int)
    a = ap.parse_args()
    if a.report:
        return report()
    if a.official:
        return official(a.official)
    if a.fold is not None:
        return worker(a.fold, a.skip_real)
    t0 = time.time()
    print("5 folds in parallel, 1 thread each; replays then real code per volume. Estimate 10-15 min.", flush=True)
    envv = dict(os.environ, OMP_NUM_THREADS="1")
    procs = [subprocess.Popen([sys.executable, "-u", __file__, "--fold", str(f)] + (["--skip-real"] if a.skip_real else []),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=envv) for f in range(5)]

    def pump(p):
        for line in p.stdout:
            print(line.rstrip(), flush=True)
    ts = [threading.Thread(target=pump, args=(p,)) for p in procs]
    [x.start() for x in ts]; [x.join() for x in ts]
    if any(p.wait() for p in procs):
        raise SystemExit("a fold failed")
    report()
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
