"""Top-5 methods rerun on the 2,206 EDGE starts of fixed_starts_100.csv (the ones fixed_starts_inner.csv leaves out), so they can
be scored on all 4,000 starts as well as on edge starts alone.  Every method, setting and rule is unchanged from its non-edge run;
only the start list differs.  The searches are still never told where the edges are.
    .venv/Scripts/python.exe local/edge_runs.py bayes        calibrated Bayesian search, both brightness versions -> outputs/edge/bayes_{raw,corrected}.json
    .venv/Scripts/python.exe local/edge_runs.py ms           trained search (GPU), out and in -> outputs/model_search/runs/edge_{out,in}.jsonl
    probe-jump: .venv/Scripts/python.exe local/probe_jump.py outputs/edge/fixed_starts_edge.csv outputs/edge/pj_{raw,corrected}.jsonl
                --signal {raw,corrected} --set stop=.9 --set parts=8192 --set batch=96   (the molab settings)"""
import csv, json, os, sys, time
sys.path[:0] = [".", "local"]
EDGE = "outputs/edge/fixed_starts_edge.csv"


def bayes():
    os.environ["GP_GAP"], os.environ["GP_SCALE"] = "0.05", "0.5"
    import combined as C, combined_score as CS
    from concurrent.futures import ProcessPoolExecutor
    import h2h_ours
    CS.ARMS = [("bayes", "")]; t0 = time.time()
    for sig in ("raw", "corrected"):
        e = C.env("fastgym", sig); S = []
        for r in csv.DictReader(open(EDGE, encoding="utf-8")):
            v = int(r["volume_id"][-2:]); h = max(o[0] for o in e["D"][v][0]); S.append((v, tuple(int(r[k]) - h for k in ("iz", "ix", "iy"))))
        with ProcessPoolExecutor(3) as p: R = list(p.map(h2h_ours.one, [("fastgym", sig, x) for x in S], chunksize=8))
        rows = CS.recount([dict(sample=x[0], start=list(x[1]), bayes=r) for x, r in zip(S, R)], sig)
        json.dump(rows, open(f"outputs/edge/bayes_{sig}.json", "w"))
        print(sig, len(rows), f"{100*sum(r['bayes']['right'] for r in rows)/len(rows):.1f}% (pooled) [{time.time()-t0:.0f}s]", flush=True)


def ms():
    import ms_search as m
    def starts(split, n):
        D = {v: [] for v in m.S.VS}
        for r in csv.DictReader(open(EDGE, encoding="utf-8")):
            D[r["volume_id"]].append((int(r["order"]), (int(r["iz"]), int(r["ix"]), int(r["iy"]))))
        return D
    m.starts = starts
    K = dict(split="all", starts=999, images=6, temper=1., ridge=.3)                  # the frozen finalists, as in ms_final.py
    m.run("edge_out", **K); m.run("edge_in", **K, kind="in")


if __name__ == "__main__":
    dict(bayes=bayes, ms=ms)[sys.argv[1]]()
