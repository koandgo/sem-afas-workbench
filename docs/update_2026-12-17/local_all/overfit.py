"""Is the learned prior overfitted? Same starts, but with less or less-related prior data. No settings change."""
import sys,json,csv,time,zlib; sys.path[:0]=[".","scripts","local"]
import numpy as np
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from baselines import guided_search as G, landscape_bo as L, bench
M={r['volume_id']:r for r in csv.DictReader(open('data/sem_fastgym_v1/volumes.csv'))}
day=lambda v:M[v]['acquired_date']; step=lambda v:(M[v]['step_dz_dac'],M[v]['step_dsx_dac'])
def maps(v,mode):
    tr=list(next(f for f in bench.active().plan()['folds'] if v in f['val'])['train'])
    if mode=='no same day': return [u for u in tr if day(u)!=day(v)]
    if mode=='no same step': return [u for u in tr if step(u)!=step(v)]
    if mode=='same day only': return [u for u in tr if day(u)==day(v)]
    if mode.startswith('only'):
        _,n,s=mode.split(); return list(np.random.default_rng(zlib.crc32(f'{v}{s}'.encode())).choice(tr,int(n),replace=False))
    return tr
def job(a):
    v,ats,mode=a; tr=maps(v,mode)
    def lib(fold,m,scales,flips,swap,only=None):
        return np.stack([L._landscape(u,m)[::s[0],::s[1],::s[2]]*k for u in tr for s in (product((1,-1),repeat=3) if flips else ((1,1,1),)) for k in scales])
    reach=np.array([min(G.center(u))+int(G.table(u)['margin']) for u in tr]); out=np.array([(reach<m).mean() for m in range(2*L.FAR+2)])
    cache={}; L._library=lambda *k: cache.setdefault(k,lib(*k)); L._outside=lambda f: out
    R=[L.Run(v,at,25,{}) for at in ats]; return v,[(bool(r.ok),r.steps,r.outcome) for r in R],len(tr)
if __name__=="__main__":
    S=json.load(open('outputs/claude_agents/sets.json')); test={v for v,_ in S['test']}; by={}
    for v,at in S['tune']+S['test']: by.setdefault(v,[]).append(tuple(at))
    RL=G.rl_results(25); rl={v:np.mean([np.mean([q[0] for q in RL[v,at]]) for at in ats]) for v,ats in by.items()}; res={'RL':rl}
    print('RL agent',round(100*np.mean(list(rl.values())),1),flush=True)
    with ProcessPoolExecutor(7) as pool:
        for mode in sys.argv[1:]:
            t=time.time(); R=list(pool.map(job,[(v,ats,mode) for v,ats in by.items()])); ok={v:np.mean([q[0] for q in r]) for v,r,_ in R}; res[mode]=ok
            d=np.array([ok[v]-rl[v] for v in ok]); b=d[np.random.default_rng(0).integers(len(d),size=(5000,len(d)))].mean(1)
            print(f"{mode:16s} maps {min(n for *_,n in R)}-{max(n for *_,n in R)} | right {100*np.mean(list(ok.values())):.1f}% (held-out half {100*np.mean([ok[v] for v in ok if v in test]):.1f}%) in {np.mean([q[1] for _,r,_ in R for q in r]):.1f} images | vs RL {100*d.mean():+.1f} ({100*np.percentile(b,2.5):+.0f} to {100*np.percentile(b,97.5):+.0f}) | left area {100*np.mean([q[2]=='left_area' for _,r,_ in R for q in r]):.1f}%  ({time.time()-t:.0f}s)",flush=True)
    json.dump(res,open('outputs/claude_agents/overfit.json','w'),indent=1,default=float)
