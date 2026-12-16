"""J31 (PLAN step 7, core): the "new" controller (no stencil) run live, on the table evaluator and on the official simulator.

    python -u j31_official.py                       both hold-outs, table check on every start, official on every start
    python -u j31_official.py --official-starts 20  official simulator on 20 starts per volume only (quick check)
    python -u j31_official.py --schemes cv5         5 folds only

Steps (each prints progress with the time left):
  1 models      train or load the jump and the ranker for every split (5 folds, 7 held-out days)
  2 table       live controller on the feature tables, every start: must equal the saved replay (j22_final finish b)
                episode for episode
  3 official    live controller on sem_fastgym.evaluate_controller with real images, one process per volume:
                must equal step 2 episode for episode
Output: out/j31_official/R.npz (score.py layout: live_table|<scheme>|50 and official|<scheme>|50), summary.json, section.md.
"""
import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")          # one-row model calls: threads only add overhead
import numpy as np
import nlib as L
from nlib import env
import live

JOB = "j31_official"
T0 = time.time()
OUTN = {"success": 0, "wrong_stop": 1, "left_area": 2, "truncated": 3}


def say(k, msg):
    print(f"[j31 step {k}/3] {msg}  (total elapsed {time.time() - T0:.0f}s)", flush=True)


def fit_task(tr):
    t0 = time.time()
    cached = live.model_file(tr).exists()
    live.fit_models(tr)
    return cached, time.time() - t0


def table_task(task):
    sch, v, tr = task
    ctrl = live.make_controller(tr)
    t = env.table(v)
    R = np.zeros((len(t.starts()), 12), np.int16)
    for i, s in enumerate(t.starts()):
        ep = env.TableEp(t, s, 50)
        try:
            ctrl(ep)
        except env.Done:
            pass
        ep.stop()
        R[i, :5] = (OUTN[ep.outcome], ep.steps, *ep._abs)
    return sch, v, R, None


def official_task(task):
    sch, v, tr, nstarts = task
    from sem_fastgym import evaluate_controller
    ctrl = live.make_controller(tr)
    t0 = time.time()

    def run(sim):
        ep = env.OfficialEp(sim)
        try:
            ctrl(ep)
        except env.Done:
            return
        if not sim.done:
            sim.stop()

    r = evaluate_controller(run, env.DATA, volumes=[v], max_steps=50, max_starts_per_volume=nstarts, seed=0)
    eps = r["episodes"]
    R = np.array([(OUTN[e["outcome"]], e["steps"], *e["final_offset"], *e["start_offset"], 0, 0, 0, 0) for e in eps], np.int16)
    tm = {k: (float(np.mean(x)), float(np.max(x)), len(x)) for k, x in live.TIMES.items() if x}
    return sch, v, R, {"seconds": time.time() - t0, "times": tm}


def compare(A, B):
    """Episodes that differ in outcome, steps or final position."""
    return int((A[:, :5] != B[:, :5]).any(1).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schemes", nargs="+", default=["cv5", "lso"])
    ap.add_argument("--official-starts", default="all")
    ap.add_argument("--workers", type=int, default=max(1, L.ncpu() - 2))
    a = ap.parse_args()
    nst = None if a.official_starts == "all" else int(a.official_starts)
    (L.OUT / JOB).mkdir(parents=True, exist_ok=True)
    tr_of = {sch: {v: tr for _, tr, va in L.splits(sch) for v in va} for sch in a.schemes}
    sets = sorted({tuple(tr) for sch in a.schemes for tr in tr_of[sch].values()})

    say(1, f"models for {len(sets)} training sets (about 2 min each when not cached, {min(a.workers, 6)} at a time)")
    for cached, sec in L.pmap(fit_task, [list(s) for s in sets], min(a.workers, 6), "models"):
        pass

    say(2, f"live controller on the feature tables: every start, {len(a.schemes)} hold-outs x 40 volumes")
    res = {}
    big = lambda v: -len(env.table(v).off)
    for sch, v, R, _ in L.pmap(table_task, sorted([(sch, v, tr_of[sch][v]) for sch in a.schemes for v in env.ALL_VOLS], key=lambda t: big(t[1])), a.workers, "table"):
        res.setdefault(f"live_table|{sch}|50", {})[v] = R
    z = np.load(L.OUT / "j22_final" / "R.npz")
    summ = {}
    for sch in a.schemes:
        nd = {v: compare(res[f"live_table|{sch}|50"][v], z[f"cross2|b|{sch}|50__{v}"]) for v in env.ALL_VOLS}
        S = L.summ(res[f"live_table|{sch}|50"])
        summ[f"table|{sch}"] = {"exact": S["exact"], "steps": S["images"], "episodes": S["n"], "differ_from_replay": int(sum(nd.values())), "differ_by_volume": {v: n for v, n in nd.items() if n}}
        print(f"CHECK live table vs replay, {sch}: {L.pct(S['exact'], 2)} at {S['images']:.3f} steps; "
              + ("IDENTICAL episode for episode" if not sum(nd.values()) else f"{sum(nd.values())} of {S['n']} episodes differ: {summ[f'table|{sch}']['differ_by_volume']}"), flush=True)
    L.save_json(JOB, "summary.json", summ)

    n_ep = sum(len(env.table(v).starts()) if nst is None else min(nst, len(env.table(v).starts())) for v in env.ALL_VOLS) * len(a.schemes)
    say(3, f"official simulator: {n_ep:,} episodes on {a.workers} workers; at 0.7 s per episode about {n_ep * 0.7 / a.workers / 60:.0f} min")
    tasks = sorted([(sch, v, tr_of[sch][v], nst) for sch in a.schemes for v in env.ALL_VOLS], key=lambda t: big(t[1]))
    info = {}
    for sch, v, R, inf in L.pmap(official_task, tasks, a.workers, "official"):
        res.setdefault(f"official|{sch}|50", {})[v] = R
        info[f"{sch}|{v}"] = inf
    np.savez_compressed(L.OUT / JOB / "R.npz", **{f"{k}__{v}": R for k, dct in res.items() for v, R in dct.items()})
    rows = []
    for sch in a.schemes:
        nd, n = {}, 0
        for v in env.ALL_VOLS:
            O, T = res[f"official|{sch}|50"][v], res[f"live_table|{sch}|50"][v]
            st = env.table(v).starts()
            idx = {tuple(int(c) for c in s): i for i, s in enumerate(st)}
            Tm = T[[idx[tuple(int(c) for c in o[5:8])] for o in O]]            # same starts, official order
            nd[v] = compare(O, Tm); n += len(O)
        A = np.vstack(list(res[f"official|{sch}|50"].values()))
        ex, stp = float((A[:, 0] == 0).mean()), float(A[:, 1].mean())
        summ[f"official|{sch}"] = {"exact": ex, "steps": stp, "episodes": n, "left_area": float((A[:, 0] == 2).mean()), "truncated": float((A[:, 0] == 3).mean()),
                                   "differ_from_table": int(sum(nd.values())), "differ_by_volume": {v: k for v, k in nd.items() if k}}
        print(f"CHECK official vs live table, {sch}: {L.pct(ex, 2)} at {stp:.3f} steps over {n:,} episodes; "
              + ("IDENTICAL episode for episode" if not sum(nd.values()) else f"{sum(nd.values())} episodes differ: {summ[f'official|{sch}']['differ_by_volume']}"), flush=True)
        rows.append([dict(cv5="5 folds", lso="Days held out")[sch], f"{n:,}", L.pct(ex, 2), f"{stp:.3f}", L.pct(summ[f"table|{sch}"]["exact"], 2), f"{summ[f'table|{sch}']['steps']:.3f}",
                     summ[f"table|{sch}"]["differ_from_replay"], sum(nd.values())])
    sec = [i["seconds"] for i in info.values()]
    tj = [i["times"]["jump"][0] for i in info.values() if "jump" in i["times"]]
    trk = [i["times"]["rank"][0] for i in info.values() if "rank" in i["times"]]
    summ["timing"] = {"official_seconds_per_episode": float(sum(sec) / (n_ep or 1)), "jump_call_ms": 1000 * float(np.mean(tj)), "ranker_call_ms": 1000 * float(np.mean(trk))}
    L.save_json(JOB, "summary.json", summ)
    body = ("The \"new\" controller without the stencil, run as live code (`live.py`): models are called on the images of the episode, nothing is looked up. "
            f"Official simulator: `sem_fastgym.evaluate_controller`, {'every start' if nst is None else f'{nst} starts per volume'}, 50-step budget, all 40 volumes.\n\n"
            + L.md_table(["Held out", "Episodes", "Official simulator: exact success", "Mean steps", "Live on tables (every start): exact success", "Mean steps",
                          "Table episodes that differ from the replay", "Official episodes that differ from the table run"], rows)
            + f"\nTime: {summ['timing']['official_seconds_per_episode']:.2f} s per episode on the official simulator (one core); jump call {summ['timing']['jump_call_ms']:.1f} ms, ranker call {summ['timing']['ranker_call_ms']:.1f} ms.\n")
    L.write_section(JOB, 5, "The new controller live, on the official simulator (J31)", body)
    print("\n" + body)
    say(3, "done")


if __name__ == "__main__":
    main()
