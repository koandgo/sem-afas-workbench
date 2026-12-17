import sys,time; sys.path[:0]=[".","scripts","local"]
import json,numpy as np
from baselines import landscape_bo as L
S=json.load(open('outputs/claude_agents/sets.json'))['tune']
for v,at in S[3:6]:
    t=time.time(); r=L.Run(v,tuple(at),50,dict(images=24,stop=1.1,noise=(.2,))); print(v,r.outcome,r.steps,round(time.time()-t,1),'s',[(n,tuple(int(a-b) for a,b in zip(q,r.c)),round(p,2)) for n,q,_,p in r.trace][::3])
