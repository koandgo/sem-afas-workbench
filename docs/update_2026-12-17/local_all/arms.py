"""Scores named search configurations on the 640 fixed starts, by sample group; keeps every path. arms.py NAME=JSON ..."""
import sys; sys.path[:0]=[".","scripts","local"]
from tunelib import *
import time
OUT=Path('outputs/claude_agents/arms.jsonl'); NUM=np.array([int(v[4:]) for v in VS])
GROUPS={'all':NUM>0,'1-13':NUM<=13,'14-40':NUM>=14,'no 14,16,17':~np.isin(NUM,(14,16,17))}
def groups(t): return ' | '.join(f"{g} {100*t[m,0].mean():.1f}/{t[m,1].mean():.1f}" for g,m in GROUPS.items())
def score(name,q,S=None,save=True,batch=12):
    S=S or [(v,s) for v in VS for s in ST[v]]; t0=time.time(); R=F.play(S,q,batch=batch); by={}
    for (v,s),r in zip(S,R):
        hi=2*G.center(v)+1; out=sum(any(a<0 or a>=h for a,h in zip(p[0],hi)) for p in r[4]); by.setdefault(v,[]).append((r[0],r[1],out>0,out/max(len(r[4]),1)))
    t=np.array([np.mean(np.array(by[v],float),0) for v in VS]); lo,hi=ci(t[:,0]-RLS)
    print(f"{name:34s} {groups(t)} | vs RL {100*(t[:,0]-RLS).mean():+.1f} ({100*lo:+.0f} to {100*hi:+.0f}) | asked outside {100*t[:,2].mean():.0f}% of searches, {100*t[:,3].mean():.1f}% of images | {time.time()-t0:.0f}s",flush=True)
    if save:
        with OUT.open('a') as f: f.write(json.dumps(dict(name=name,cfg=q,table=t.tolist(),right=[int(r[0]) for r in R],images=[r[1] for r in R]))+'\n')
    return t
if __name__=='__main__':
    print(f"{'RL as published (25 images)':34s} {groups(np.stack([RLS,RLN],1))}",flush=True)
    for a in sys.argv[1:]: n,q=a.split('=',1); score(n,json.loads(q))
