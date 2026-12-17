#!/bin/bash
# RL agent retrained on recorded images only (moves past the range are refused), then again with brightness divided out.
W=/tmp/fastgym; R=$(ls -d $W/SEM-FASTGym-*/ | head -1); R=${R%/}; PY=$W/venv/bin/python; L=$W/rl.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
say() { echo "$(date +%H:%M) $*" >> $L; }
pack() { $PY - $1 $2 <<'P'
import sys,zipfile,os
from pathlib import Path
r,o=Path(sys.argv[1]),sys.argv[2]; t='/tmp/'+o+'.part'
with zipfile.ZipFile(t,'w',zipfile.ZIP_DEFLATED) as z:
    for d in ('outputs/runs/cv5_plain47_64_64_32','outputs/baselines/rl_b25'):
        for p in (r/d).rglob('*'):
            if p.is_file() and 'checkpoint' not in str(p.relative_to(r)).lower(): z.write(p,o.replace('.zip','')+'/'+str(p.relative_to(r)))
import shutil; shutil.copy(t,'/marimo/.'+o); os.replace('/marimo/.'+o,'/marimo/'+o)
P
}
go() { D=$1; N=$2; cd $D; export PYTHONPATH=$D
  say "$N blends"; for f in 0 1 2 3 4; do $PY scripts/precompute_interpolation_tables.py --folds $f > $W/$N.blend$f.log 2>&1 & done; wait $(jobs -p | grep -v "^$SV$")
  $PY -c "
import json; c=json.load(open('configs/cv5_plain47_64_64_32.json')); c.update(out_of_bounds='block',oob_tables_path=None,area_margin=None); json.dump(c,open('configs/cv5_block.json','w'),indent=1)"
  $PY scripts/run_cv5.py --base-config configs/cv5_block.json --seeds 0 --folds 0 --smoke --workers 1 > $W/$N.smoke.log 2>&1 || { say "$N smoke test FAILED"; return 1; }
  say "$N training 15 models"
  ( while sleep 600; do pack $D $N.zip; done ) & SV=$!
  $PY scripts/run_cv5.py --base-config configs/cv5_block.json --seeds 0 1 2 --workers 15 --skip-existing > $W/$N.train.log 2>&1 || say "$N training reported an error"
  say "$N testing at 25 images"; $PY -m baselines.rl_reeval --budget 25 --workers 15 > $W/$N.cap25.log 2>&1 || say "$N cap 25 FAILED"
  kill $SV; pack $D $N.zip; say "$N finished"; }
say start; cd $R; export PYTHONPATH=$R
$PY scripts/build_feature_tables.py --workers 18 > $W/features.log 2>&1 || { say "features FAILED"; exit 1; }
go $R rl_real_block
while [ $(ls $W/nbank/vol_*.npz | wc -l) -lt 40 ]; do sleep 20; done
Q=$W/rl_bright; mkdir -p $Q/outputs/feature_tables/lmin_ptot; cp -r $R/baselines $R/scripts $R/sem_fastgym $R/configs $Q/; ln -sfn $R/data $Q/data
cd $R; $PY - $R $Q $W/bank <<'P'
import sys,numpy as np,shutil
from pathlib import Path
from sem_fastgym.interpolation import local_adjacent_scale
r,q,b=map(Path,sys.argv[1:]); s=Path('outputs/feature_tables/lmin_ptot')
shutil.copy(r/s/'manifest.json',q/s/'manifest.json')
for p in sorted((r/s).glob('vol_*.npz')):
    d=dict(np.load(p,allow_pickle=True)); z=np.load(b/p.name); i=(slice(2,-2),)*3; m2=(z['lmin2']/z['lmin2_mean'])[i]
    assert np.allclose(d['features'][...,0],z['lmin2'][i],rtol=1e-3),p.name
    assert [str(n) for n in d['feature_names']][0].lower().find('lmin')>=0, d['feature_names']
    d['features']=(d['features']/np.stack([m2/1e4,np.sqrt(m2)/100],-1)).astype(np.float32)  # energy goes with brightness squared, amplitude with brightness
    if 'local_scale' in d: d['local_scale']=local_adjacent_scale(d['features']).astype(np.float32)
    np.savez(q/s/p.name,**d)
P
[ $? = 0 ] && go $Q rl_real_bright || say "brightness tables FAILED"
say "all done"
