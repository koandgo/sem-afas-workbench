"""Their v3_clean controller (unmodified, from local/sem-afas-review) on the standard starts, the same 5 folds as their headline run.

    python local/run_v3_on_starts.py [starts.csv] [out.csv]

For each fold the models are trained on that fold's 32 training volumes, then every start of the 8 held-out volumes is run on the
feature tables with a 50-image budget (their evaluator semantics; the return move is charged). Offsets are relative to the best setting."""
import csv, os, sys, time
from pathlib import Path
REPO = Path("local/v3_run").resolve()
sys.path[:0] = [str(REPO), str(REPO / "v3_clean")]
os.environ.setdefault("OMP_NUM_THREADS", "8")
import numpy as np, env
from ctrl import make_controller
src = sys.argv[1] if len(sys.argv) > 1 else "outputs/fixed_starts_50.csv"
dst = sys.argv[2] if len(sys.argv) > 2 else "outputs/starts50/v3_clean_episodes.csv"
starts = {}
for r in csv.DictReader(open(src, encoding="utf-8")):
    starts.setdefault(r["volume_id"], []).append((int(r["order"]), (int(r["off_z"]), int(r["off_x"]), int(r["off_y"]))))
t0 = time.time(); rows = []
for f in range(5):
    ctrl = make_controller(list(env.FOLDS[f]["train"]))
    print(f"fold {f}: models ready [{time.time()-t0:.0f}s]", flush=True)
    for vid in env.FOLDS[f]["val"]:
        t = env.table(vid)
        for order, s in starts[vid]:
            assert t.recorded[t.rows([s])[0]], (vid, s)
            ep = env.TableEp(t, s, 50)
            try: ctrl(ep)
            except env.Done: pass
            ep.stop()
            rows.append(dict(volume_id=vid, order=order, outcome=ep.outcome, steps=ep.steps, final_z=ep._abs[0], final_x=ep._abs[1], final_y=ep._abs[2]))
    ok = [r["outcome"] == "success" for r in rows]; print(f"fold {f} done: {len(rows)} episodes so far, exact {100*np.mean(ok):.1f}% [{time.time()-t0:.0f}s]", flush=True)
Path(dst).parent.mkdir(parents=True, exist_ok=True)
with open(dst, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("written", dst)
