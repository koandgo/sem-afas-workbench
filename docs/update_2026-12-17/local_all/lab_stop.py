"""Try stopping rules on the tuning samples only. Usage: lab_stop.py name='{"rivals":2}' ..."""
import sys,json,time,pickle; sys.path[:0]=[".","scripts","local"]
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from baselines import guided_search as G, landscape_bo as L
N=18; WEAK=('vol_19','vol_32','vol_21','vol_24')
def one(a):
    (v,at),q=a; r=L.Run(v,at,25,q); return v,r.ok,r.steps,r.outcome
if __name__=="__main__":
    S=[(v,tuple(a)) for v,a in G.stratified_sets(N)['tune']]; out=json.load(open('outputs/claude_agents/lab_stop.json')) if __import__('os').path.exists('outputs/claude_agents/lab_stop.json') else {}
    with ProcessPoolExecutor(7) as pool:
        for a in sys.argv[1:]:
            name,q=a.split('=',1); q={k:tuple(x) if isinstance(x,list) else x for k,x in json.loads(q).items()}; t=time.time(); R=list(pool.map(one,[(s,q) for s in S],chunksize=4))
            ok=lambda vs:100*np.mean([r[1] for r in R if r[0] in vs]); al={r[0] for r in R}; out[name]=dict(q=q,ok=ok(al),images=float(np.mean([r[2] for r in R])),weak=ok(WEAK),rows=[(r[0],bool(r[1]),r[2],r[3]) for r in R])
            print(f"{name:26s} {ok(al):.1f}% in {out[name]['images']:.1f} | weak four {ok(WEAK):.0f}% in {np.mean([r[2] for r in R if r[0] in WEAK]):.1f} | other 16 {ok(al-set(WEAK)):.1f}% in {np.mean([r[2] for r in R if r[0] not in WEAK]):.1f} | left area {100*np.mean([r[3]=='left_area' for r in R]):.1f}%  ({time.time()-t:.0f}s)",flush=True)
            json.dump(out,open('outputs/claude_agents/lab_stop.json','w'),default=list)
