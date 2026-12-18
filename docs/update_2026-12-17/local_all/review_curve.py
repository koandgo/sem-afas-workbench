"""Stop thresholds replayed on recorded reviewed searches (the path up to a lower threshold is the same)."""
import sys,json,glob; sys.path[:0]=[".","scripts","local"]
import numpy as np
from baselines import claude_search as CS
def curve(R,w=.5,ts=(.4,.5,.6,.7,.75,.8)):
    out=[]
    for t in ts:
        x=[]
        for r in R:
            h=next(((q==r['c'],n) for n,q,p,a,b in r['reviews'] if b>=t),None); x.append(h or (r['outcome']=='success',r['steps']))
        x=np.array(x,float); out.append(f"{t}:{100*x[:,0].mean():.1f}%@{x[:,1].mean():.1f}")
    return ' '.join(out)
if __name__=="__main__":
    for p in sorted(glob.glob('outputs/claude_agents/run_*review*.json')):
        d=json.load(open(p)); R=d['runs']; n=[len(r['reviews']) for r in R]; print(f"{d['half']} {d['spec']:32s} n={len(R)} reviews per search {np.mean(n):.1f} |",curve(R))
