#!/bin/bash
# Sets up a fresh molab machine and trains only DeepFocus (5 folds), detached. Safe to rerun.
# Needs in /marimo: deepfocus_fast.py and fastgym_tables.zip; deepfocus_checkpoints.zip is optional.
# Progress is copied to /marimo/deepfocus_progress.zip every 5 minutes. DOWNLOAD it before the machine
# stops: molab did not keep zip files written by programs across a restart.
C=95d5048c8623050ba747a8a16940952c23c87350
W=/tmp/fastgym; R=$W/SEM-FASTGym-$C; L=$W/logs; PY=$W/venv/bin/python; S=/marimo/deepfocus_save
D=outputs/baselines/tables_deepfocus_open
mkdir -p $L $S
exec 9>$W/lock; flock -n 9 || { echo "already running"; exit 1; }
say() { echo "$(date +%H:%M) $*" >> $L/night.log; cp $L/night.log $S/; }
die() { say "FAILED $*"; exit 1; }
step() { n=$1; shift; say "start $n"; "$@" > $L/$n.log 2>&1 9>&- || die $n; say "done $n"; }
unset PYTHONSAFEPATH; export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
say "start"
nvidia-smi -L >> $L/night.log 2>&1 || die "no GPU attached"
if [ ! -d $R ]; then
  step code python3 -c "import urllib.request,zipfile; urllib.request.urlretrieve('https://github.com/zzy-kevin/SEM-FASTGym/archive/$C.zip','$W/code.zip'); zipfile.ZipFile('$W/code.zip').extractall('$W')"
fi
cd $R || die "no repo"
export PYTHONPATH=$R
if [ ! -f $W/env.ok ]; then
  step env uv venv --clear --python 3.12 $W/venv
  step packages uv pip install --python $PY numpy==2.5.5 scipy==1.18.1 opencv-python-headless==5.1.0.95 matplotlib==3.11.2 gymnasium==1.4.0 stable-baselines3==2.9.2 scikit-learn==1.10.0
  step torch uv pip install --python $PY torch==2.8.0
  touch $W/env.ok
fi
cp /marimo/deepfocus_fast.py . || die "deepfocus_fast.py is missing"
mkdir -p $D; cp -rn $S/pair $D/ 2>/dev/null
cat > $W/restore.py <<'P'
import sys, zipfile
from pathlib import Path
part, src = sys.argv[1], Path(sys.argv[2])
if src.is_file():
    with zipfile.ZipFile(src) as z:
        for n in z.namelist():
            if n.startswith(f"outputs/baselines/{part}/") and not Path(n).exists():
                z.extract(n)
print(part, len(list(Path("outputs/baselines", part).rglob("*.*"))), "files", flush=True)
if part == "tables_open":
    assert len(list(Path("outputs/baselines/tables_open").glob("vol_*.npz"))) == 40
P
step tables $PY $W/restore.py tables_open /marimo/fastgym_tables.zip
if [ ! -f $W/dataset.ok ]; then step dataset $PY scripts/download_dataset.py; touch $W/dataset.ok; fi
step frames $PY -m baselines.frames_open --workers $(nproc)
save() { for f in 0 1 2 3 4; do d=$D/pair/fold$f; t=$S/pair/fold$f; mkdir -p $t
  for p in $d/*; do b=$(basename $p); case $b in *.partial) continue;; esac
    [ $p -nt $t/$b ] && cp $p $t/.tmp && mv $t/.tmp $t/$b; done; cp $L/df$f.log $t/ 2>/dev/null; done
  (cd $S && python3 -c "import shutil,os; shutil.make_archive('/tmp/dfz','zip','.')" && cp /tmp/dfz.zip /marimo/.df.tmp && mv /marimo/.df.tmp /marimo/deepfocus_progress.zip); }
# Optional upload from the laptop. Without it training starts from step 0.
step checkpoints $PY $W/restore.py tables_deepfocus_open /marimo/deepfocus_checkpoints.zip
say "start training, $(ls $D/pair/*/checkpoint.pt 2>/dev/null | wc -l) of 5 folds resumed"
pids=""
for f in 0 1 2 3 4; do
  [ -f $D/pair/fold$f/train_info.json ] && continue
  $PY deepfocus_fast.py --folds $f > $L/df$f.log 2>&1 9>&- & pids="$pids $!"
  sleep 20
done
( while sleep 300; do save; done ) 9>&- & s=$!
bad=0; for p in $pids; do wait $p || bad=1; done
kill $s; save
[ $bad = 0 ] && say "all finished" || say "FAILED a fold, see df*.log"
