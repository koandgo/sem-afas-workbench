#!/bin/bash
# Finishes every stage except DeepFocus, detached from the notebook. Safe to rerun.
R=/tmp/fastgym/SEM-FASTGym-95d5048c8623050ba747a8a16940952c23c87350
L=/tmp/fastgym/logs; PY=/tmp/fastgym/venv/bin/python
cd $R || exit 1
unset PYTHONSAFEPATH
export PYTHONPATH=$R OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
say() { echo "$(date +%H:%M) $*" >> $L/rest.log; }
run() { n=$1; shift; say "start $n"; if "$@" > $L/$n.log 2>&1; then say "done $n"; else say "FAILED $n"; fi; }
score() { # method workers
  for c in 50 25; do
    d=outputs/baselines/methods; [ $c = 25 ] && d=outputs/baselines/methods_b25
    [ $(ls $d/$1/*/budget_curve.json 2>/dev/null | wc -l) = 5 ] && continue
    run $1-$c $PY scripts/run_baselines.py --main-budget $c --workers $2 --no-plot --methods $1
  done; }
save() { $PY - <<'P'
import zipfile
from pathlib import Path
out, z0 = Path("outputs"), Path("/marimo/fastgym_results_all.zip")
tmp = z0.with_suffix(".partial")
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
    for root in ("runs/cv5_plain47_64_64_32", "baselines", "feature_tables"):
        for p in (out / root).rglob("*"):
            s = str(p).lower()
            if p.is_file() and "frames_open" not in s and "partial" not in s and (
                "checkpoint" not in s or "deepfocus" in s):
                z.write(p, p)
    for p in Path("/tmp/fastgym/logs").glob("*.log"):
        z.write(p, f"molab-logs/{p.name}")
tmp.replace(z0)
P
}
say "start all"
( run rl-cv-rest $PY scripts/run_cv5.py --seeds 0 1 2 --workers 5 --skip-existing
  run rl-cap25 $PY -m baselines.rl_reeval --budget 25 --workers 5 ) & a=$!
( for m in stop_at_start hill_climb coordinate_sweep random_sampling nelder_mead quadratic_line_search ong1997; do score $m 6; done ) & b=$!
( score mapfost 6; score gpr_exploit 6; score beacon 6 ) & c=$!
( while sleep 600; do save; done ) & s=$!
wait $a $b $c
for c in 50 25; do run comparison-$c $PY scripts/plot_baselines.py --budget $c; done
kill $s; save; say "all finished"
