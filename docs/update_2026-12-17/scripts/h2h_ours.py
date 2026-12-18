"""Our Bayesian search for the head-to-head: calibrated settings (stop below 5%, half step), fixed before MoS2 arrived and
used unchanged on every data set; all 1,794 non-edge FASTGym starts, both brightness versions; per-start results.
    .venv/Scripts/python.exe local/h2h_ours.py   -> outputs/h2h/ours_fastgym_{raw,corrected}.json"""
import json, os, sys, time
os.environ["GP_GAP"], os.environ["GP_SCALE"] = "0.05", "0.5"
sys.path.insert(0, "local")
from concurrent.futures import ProcessPoolExecutor


def one(a):
    import combined as C; kind, sig, start = a; return C.Play(kind, sig, start).finish()


if __name__ == "__main__":
    import combined as C, combined_score as CS
    CS.ARMS = [("bayes", "")]; t0 = time.time()
    for sig in ("raw", "corrected"):
        S = C.starts("fastgym", sig, 0)
        with ProcessPoolExecutor(3) as p: R = list(p.map(one, [("fastgym", sig, x) for x in S], chunksize=8))
        rows = CS.recount([dict(sample=x[0], start=list(x[1]), bayes=r) for x, r in zip(S, R)], sig)
        json.dump(rows, open(f"outputs/h2h/ours_fastgym_{sig}.json", "w"))
        print(sig, len(rows), f"{100*sum(r['bayes']['right'] for r in rows)/len(rows):.1f}% (pooled) [{time.time()-t0:.0f}s]", flush=True)
