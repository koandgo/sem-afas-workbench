"""Do the classical searches also win once they get the RL agent's sharpness signal? Same starts; params picked on the tuning half."""
import sys; sys.path[:0]=[".","scripts","local"]
import json,numpy as np
from concurrent.futures import ProcessPoolExecutor
from baselines import guided_search as G
from baselines.methods import METHODS
from baselines.episode import run_episode
def one(a):
    name,par,v,at,cap=a; r=run_episode(METHODS[name]['fn'],par,v,G.table(v),at,cap,np.random.default_rng(1)); return r.outcome=='success',r.frames
if __name__=="__main__":
    S=json.load(open('outputs/claude_agents/sets.json')); res={}
    with ProcessPoolExecutor(2) as pool:
        for name in ('hill_climb','quadratic_line_search','nelder_mead'):
            g=METHODS[name]['grid']; g=list(g({})) if callable(g) else list(g); seen=[]
            for p in g:
                q={**p,'measure':'lmin'}
                if q not in seen: seen.append(q)
            for cap in (25,50):
                f=lambda half,q:np.array(list(pool.map(one,[(name,q,v,tuple(at),cap) for v,at in S[half]],chunksize=20)),float).mean(0)
                T=[f('tune',q) for q in seen]; b=int(np.argmax([t[0] for t in T])); t=f('test',seen[b]); res[f'{name} cap{cap}']=dict(params=seen[b],tune=T[b].tolist(),test=t.tolist()); print(f"{name:24s} cap {cap}: tune {100*T[b][0]:.1f}%, test {100*t[0]:.1f}% in {t[1]:.1f} images",seen[b],flush=True)
    json.dump(res,open('outputs/claude_agents/control.json','w'))
